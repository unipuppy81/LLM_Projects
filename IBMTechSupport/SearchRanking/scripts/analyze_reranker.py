"""고정 후보 CrossEncoder 비교 결과의 질문별 순위 변화를 분석한다."""
import argparse
import json
import math
import random
import statistics
from pathlib import Path

from evaluate_reranker import (ROOT, OUTPUT, load_candidates, read_json,
                               require, sha256, score_ranking, filename_key)

METRICS = ('Hit@5', 'MRR@10', 'NDCG@5')
SEED = 42


def paired_stats(deltas, repeats=10000):
    """질문 단위 대응 차이와 탐색적 bootstrap 95% 구간."""
    require(bool(deltas), 'No paired observations')
    rng = random.Random(SEED)
    n = len(deltas)
    means = sorted(statistics.mean(rng.choices(deltas, k=n)) for _ in range(repeats))
    def quantile(p):
        x = p * (len(means) - 1)
        lo, hi = math.floor(x), math.ceil(x)
        return means[lo] + (means[hi] - means[lo]) * (x - lo)
    return {'questions': n, 'improved': sum(d > 1e-12 for d in deltas),
            'unchanged': sum(abs(d) <= 1e-12 for d in deltas),
            'degraded': sum(d < -1e-12 for d in deltas),
            'mean_delta': statistics.mean(deltas),
            'bootstrap_95_ci': [quantile(.025), quantile(.975)]}


def first_rank(ranked, relevant):
    return next((i for i, cid in enumerate(ranked, 1) if cid in relevant), None)


def analyze(result, questions, repeats):
    by_id = {q['id']: q for q in questions}
    rows = result['per_question']
    require(len(rows) == len(by_id) and {r['id'] for r in rows} == by_id.keys(),
            'Comparison question IDs mismatch')
    details = []
    for row in rows:
        q = by_id[row['id']]
        candidates = {c['chunk_id']: c for c in q['candidates']}
        ids = row['candidate_ids']
        require(ids == list(candidates), 'Candidate order mismatch: ' + q['id'])
        require(set(row['relevant_chunk_ids']) == q['chunks'] and
                set(row['relevant_filenames']) == q['docs'], 'Relevance mismatch: ' + q['id'])
        rankings, scores, recalculated = {}, {}, {}
        for name in ('base', 'tuned'):
            model = row['models'][name]
            ranked, logits = model['ranked_ids'], model['candidate_logits']
            require(len(logits) == len(ids) and all(math.isfinite(x) for x in logits),
                    'Invalid logits: ' + q['id'])
            require(ranked == sorted(ids, key=dict(zip(ids, logits)).__getitem__, reverse=True),
                    'Logit/rank mismatch: ' + q['id'])
            calculated = score_ranking(q, ranked)
            require(calculated.keys() == model['metrics'].keys() and all(
                calculated[s].keys() == model['metrics'][s].keys() and all(
                    math.isclose(v, model['metrics'][s][k], abs_tol=1e-12)
                    for k, v in calculated[s].items()) for s in calculated), 'Metrics mismatch: ' + q['id'])
            rankings[name], scores[name], recalculated[name] = ranked, dict(zip(ids, logits)), calculated
        doc_ids = {cid for cid, c in candidates.items() if filename_key(c['filename']) in q['docs']}
        scopes = {}
        for scope, relevant in (('document', doc_ids), ('evidence', q['chunks'])):
            if scope not in recalculated['base']:
                continue
            base = recalculated['base'][scope]
            tuned = recalculated['tuned'][scope]
            scopes[scope] = {'base_first_rank': first_rank(rankings['base'], relevant),
                             'tuned_first_rank': first_rank(rankings['tuned'], relevant),
                             'candidate_hit': bool(set(ids) & relevant),
                             'delta': {k: tuned[k] - base[k] for k in METRICS}}
        details.append({'id': q['id'], 'status': q['status'], 'scopes': scopes,
                        'repeat_rank_changed': {n: bool(row['models'][n].get('repeat_rank_changed')) for n in rankings},
                        'rank_changed': rankings['base'] != rankings['tuned'],
                        'query': q['question'], 'candidates': [
                            {'chunk_id': cid, 'filename': candidates[cid]['filename'],
                             'reference_document': cid in doc_ids, 'known_evidence': cid in q['chunks'],
                             'text': candidates[cid]['text'],
                             'base_rank': rankings['base'].index(cid) + 1,
                             'tuned_rank': rankings['tuned'].index(cid) + 1,
                             'base_logit': scores['base'][cid], 'tuned_logit': scores['tuned'][cid]}
                            for cid in ids]})
    summary = {}
    for scope in ('document', 'evidence'):
        selected = [d for d in details if scope in d['scopes']]
        if not selected:
            continue
        summary[scope] = {k: paired_stats([d['scopes'][scope]['delta'][k] for d in selected], repeats)
                          for k in METRICS}
        summary[scope]['candidate_miss'] = sum(not d['scopes'][scope]['candidate_hit'] for d in selected)
        summary[scope]['worst_mrr_ids'] = [d['id'] for d in sorted(selected, key=lambda d: d['scopes'][scope]['delta']['MRR@10'])
                                          if d['scopes'][scope]['delta']['MRR@10'] < -1e-12][:10]
    return summary, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=OUTPUT)
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'reranker_error_analysis.json')
    parser.add_argument('--bootstrap', type=int, default=10000)
    args = parser.parse_args()
    require(args.bootstrap >= 100, 'At least 100 bootstrap draws required')
    require(not args.output.exists(), 'Output already exists: ' + str(args.output))
    result = read_json(args.input)
    require(result['config']['limit'] is None, 'Full comparison required')
    questions, hashes = load_candidates(None)
    require(result['assets'] == hashes, 'Comparison input hashes mismatch')
    summary, details = analyze(result, questions, args.bootstrap)
    print('[Paired Ranking Error Analysis]')
    for scope, values in summary.items():
        print(f'\n{scope} | Candidate Miss: {values["candidate_miss"]}')
        for k in METRICS:
            s = values[k]
            lo, hi = s['bootstrap_95_ci']
            print(f'{k:8} | Improved: {s["improved"]:2} | Unchanged: {s["unchanged"]:2} | Degraded: {s["degraded"]:2} | Delta: {s["mean_delta"]:+.4f} | CI95: [{lo:+.4f}, {hi:+.4f}]')
        print('Worst MRR IDs:', ', '.join(values['worst_mrr_ids']) or 'None')
    print('\nChanged Rankings:', sum(d['rank_changed'] for d in details), '/', len(details))
    print('Repeat Rank Changes:', {n: sum(d['repeat_rank_changed'][n] for d in details) for n in ('base', 'tuned')})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump({'comparison_sha256': sha256(args.input), 'bootstrap_draws': args.bootstrap,
                   'seed': SEED, 'summary': summary, 'per_question': details,
                   'notes': ['Unlabeled candidates are not verified negatives.',
                             'Bootstrap intervals are exploratory and assume independent questions.']},
                  file, ensure_ascii=False, indent=2, allow_nan=False)
    print('Results:', args.output)
    print('Error Analysis: OK')


if __name__ == '__main__':
    main()
