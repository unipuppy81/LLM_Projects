"""5-7 Feature Importance/Ablation 및 5-8 대응 오류 분석."""
import argparse
import json
import math
from pathlib import Path

from build_ranking_dataset import require, sha256
from build_ranking_features import FEATURE_NAMES
from evaluate_reranker import load_candidates, read_json, rank_scores, score_ranking, summarize
from train_lambdamart import load_features, make_matrix, verify_setup, PARAMS, NUM_BOOST_ROUND

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
MODEL = ROOT / 'models' / 'lambdamart' / 'lambdamart.txt'
METRICS = ('Hit@5', 'MRR@10', 'NDCG@5')
BLOCKS = {
    'bm25': ('bm25_score', 'bm25_rank'),
    'dense': ('dense_score', 'dense_rank'),
    'rrf': ('rrf_score', 'hybrid_rank'),
    'crossencoder': ('crossencoder_logit',),
    'technical': ('product_match', 'version_match', 'error_code_match'),
}


def feature_importance(model, names):
    """트리 분할 횟수와 누적 gain을 반환한다."""
    splits = model.feature_importance(importance_type='split')
    gains = model.feature_importance(importance_type='gain')
    total = float(gains.sum())
    return {name: {'split': int(s), 'gain': float(g),
                   'gain_pct': 100 * float(g) / total if total else 0.0}
            for name, s, g in zip(names, splits, gains)}


def cached_matrix(question, row):
    """5-6 저장 Feature를 원래 후보 순서대로 읽는다."""
    import numpy as np
    ids = [c['chunk_id'] for c in question['candidates']]
    require(row['candidate_ids'] == ids, f'Candidate mismatch: {question["id"]}')
    require(set(row['relevant_filenames']) == question['docs'] and
            set(row['relevant_chunk_ids']) == question['chunks'], 'Relevance mismatch')
    features = row['features']
    require(len(features) == len(ids), 'Feature row mismatch')
    require(all(set(f) == set(FEATURE_NAMES) for f in features), 'Feature name mismatch')
    X = np.array([[np.nan if f[k] is None else f[k] for k in FEATURE_NAMES]
                  for f in features], dtype=np.float64)
    require(not np.isinf(X).any(), 'Infinite feature')
    require(np.isfinite(X[:, FEATURE_NAMES.index('crossencoder_logit')]).all(), 'Invalid CE logit')
    require(np.allclose(X[:, FEATURE_NAMES.index('crossencoder_logit')],
                        row['models']['crossencoder']['candidate_logits'], rtol=0, atol=0), 'CE logit mismatch')
    require(np.array_equal(X[:, FEATURE_NAMES.index('hybrid_rank')], np.arange(1, len(ids)+1)), 'Hybrid rank mismatch')
    return X


def evaluate(model, indices, questions, matrices):
    """같은 10개 후보에 점수를 부여하고 기존 평가 코드를 재사용한다."""
    import numpy as np
    details = []
    for q, X in zip(questions, matrices):
        scores = model.predict(X[:, indices], num_threads=PARAMS['num_threads'])
        require(scores.shape == (len(q['candidates']),) and np.isfinite(scores).all(), 'Invalid prediction')
        ranked = rank_scores(q['candidates'], scores.tolist())
        details.append({'id': q['id'], 'models': {'model': {
            'ranked_ids': ranked, 'candidate_scores': scores.tolist(),
            'metrics': score_ranking(q, ranked)}}})
    return summarize(details, 'model'), details


def fit_ablation(X, y, sizes, names, indices):
    """제거된 특징 없이 같은 데이터, group, 학습 설정으로 새 모델을 학습한다."""
    import lightgbm as lgb
    dataset = lgb.Dataset(X[:, indices], label=y, group=sizes,
                          feature_name=list(names), params=PARAMS, free_raw_data=False)
    return lgb.train(PARAMS, dataset, num_boost_round=NUM_BOOST_ROUND)


def delta(summary, reference):
    return {scope: {k: summary[scope]['metrics'][k] - reference[scope]['metrics'][k]
                    for k in METRICS} for scope in ('document', 'evidence') if scope in reference}


def analyze_errors(questions, comparison, ablation, repeats=10000):
    """기존 평가 및 ablation 결과에서 대응 순위 차이를 분석한다."""
    from analyze_reranker import paired_stats, first_rank
    from evaluate_reranker import filename_key
    ce_free = ablation['ablations']['drop_crossencoder_logit']
    require(ce_free['removed'] == ['crossencoder_logit'] and
            ce_free['kept'] == [k for k in FEATURE_NAMES if k != 'crossencoder_logit'],
            'CE-free feature configuration mismatch')
    cached = {r['id']: r for r in comparison['per_question']}
    reduced = {r['id']: r for r in ce_free['per_question']}
    expected = {q['id'] for q in questions}
    require(len(cached) == len(reduced) == len(expected) == len(questions) and
            len(cached) == len(comparison['per_question']) and
            len(reduced) == len(ce_free['per_question']) and
            set(cached) == set(reduced) == expected, 'Question ID mismatch')
    pairs = {'full_vs_crossencoder': ('crossencoder', 'lambdamart'),
             'no_ce_vs_full': ('lambdamart', 'no_ce'),
             'no_ce_vs_crossencoder': ('crossencoder', 'no_ce')}
    details = []
    for q in questions:
        row = cached[q['id']]
        candidates = q['candidates']
        ids = [c['chunk_id'] for c in candidates]
        require(row['candidate_ids'] == ids and
                set(row['relevant_chunk_ids']) == q['chunks'] and
                set(row['relevant_filenames']) == q['docs'], 'Candidate/relevance mismatch')
        models = {k: row['models'][k] for k in ('crossencoder', 'lambdamart')}
        models['no_ce'] = reduced[q['id']]['models']['model']
        ranks, metrics, scores = {}, {}, {}
        for name, model in models.items():
            values = model['candidate_logits' if name == 'crossencoder' else 'candidate_scores']
            ranks[name] = rank_scores(candidates, values)
            require(ranks[name] == model['ranked_ids'], 'Score/rank mismatch: ' + q['id'])
            metrics[name] = score_ranking(q, ranks[name])
            require(metrics[name] == model['metrics'], 'Metric mismatch: ' + q['id'])
            scores[name] = dict(zip(ids, values))
        doc_ids = {c['chunk_id'] for c in candidates if filename_key(c['filename']) in q['docs']}
        scopes = {}
        for scope, relevant in (('document', doc_ids), ('evidence', q['chunks'])):
            if scope not in metrics['crossencoder']:
                continue
            scopes[scope] = {
                'candidate_hit': bool(set(ids) & relevant),
                'first_ranks': {n: first_rank(r, relevant) for n, r in ranks.items()},
                'deltas': {name: {k: metrics[b][scope][k] - metrics[a][scope][k]
                                  for k in METRICS} for name, (a, b) in pairs.items()}}
        details.append({'id': q['id'], 'query': q['question'], 'status': q['status'],
                        'scopes': scopes,
                        'rank_changed': {name: ranks[a] != ranks[b] for name, (a, b) in pairs.items()},
                        'candidates': [{'chunk_id': c['chunk_id'], 'filename': c['filename'],
                                        'text': c['text'], 'reference_document': c['chunk_id'] in doc_ids,
                                        'known_evidence': c['chunk_id'] in q['chunks'],
                                        'ranks': {n:r.index(c['chunk_id'])+1 for n,r in ranks.items()},
                                        'scores': {n:v[c['chunk_id']] for n,v in scores.items()}}
                                       for c in candidates]})
    summary = {}
    for name in pairs:
        summary[name] = {'changed_rankings': sum(d['rank_changed'][name] for d in details)}
        for scope in ('document', 'evidence'):
            selected = [d for d in details if scope in d['scopes']]
            if not selected:
                continue
            def change(d, k):
                return d['scopes'][scope]['deltas'][name][k]
            stats = {k: paired_stats([change(d, k) for d in selected], repeats) for k in METRICS}
            stats['candidate_miss'] = sum(not d['scopes'][scope]['candidate_hit'] for d in selected)
            stats['worst_mrr_ids'] = [d['id'] for d in sorted(selected, key=lambda d: change(d, 'MRR@10'))
                                      if change(d, 'MRR@10') < -1e-12][:10]
            stats['best_mrr_ids'] = [d['id'] for d in sorted(selected, key=lambda d: -change(d, 'MRR@10'))
                                     if change(d, 'MRR@10') > 1e-12][:10]
            summary[name][scope] = stats
    return summary, details


def error_analysis(repeats):
    """기존 JSON만 사용하며 모델 추론/재학습을 반복하지 않는다."""
    from analyze_reranker import SEED
    require(repeats >= 100, 'At least 100 bootstrap draws required')
    comparison_path = RESULTS / 'lambdamart_comparison.json'
    analysis_path = RESULTS / 'lambdamart_feature_analysis.json'
    training_path = RESULTS / 'lambdamart_training.json'
    output = RESULTS / 'lambdamart_error_analysis.json'
    require(not output.exists(), f'Output already exists: {output}')
    comparison, ablation = read_json(comparison_path), read_json(analysis_path)
    require(comparison['config']['limit'] is None, 'Full comparison required')
    require(ablation['comparison_sha256'] == sha256(comparison_path) and
            ablation['training_sha256'] == comparison['training_sha256'] == sha256(training_path) and
            ablation['model_sha256'] == comparison['model_sha256'], 'Source hash mismatch')
    require(ablation['feature_names'] == comparison['feature_names'] == list(FEATURE_NAMES),
            'Feature names mismatch')
    questions, hashes = load_candidates(None)
    require(comparison['assets'] == hashes, 'Validation asset mismatch')
    summary, details = analyze_errors(questions, comparison, ablation, repeats)
    print('[LambdaMART Paired Ranking Error Analysis]')
    for name, report in summary.items():
        print(f'\n{name} | Changed Rankings: {report["changed_rankings"]}/{len(details)}')
        for scope in ('document', 'evidence'):
            if scope not in report:
                continue
            values = report[scope]
            print(f'{scope} | Candidate Miss: {values["candidate_miss"]}')
            for k in METRICS:
                v = values[k]
                lo, hi = v['bootstrap_95_ci']
                print(f'{k:8} | Improved: {v["improved"]:2} | Unchanged: {v["unchanged"]:2} | Degraded: {v["degraded"]:2} | Delta: {v["mean_delta"]:+.6f} | CI95: [{lo:+.6f}, {hi:+.6f}]')
            print('Worst MRR IDs:', ', '.join(values['worst_mrr_ids']) or 'None')
            print('Best MRR IDs:', ', '.join(values['best_mrr_ids']) or 'None')
    with output.open('x', encoding='utf-8') as f:
        json.dump({'comparison_sha256': sha256(comparison_path),
                   'feature_analysis_sha256': sha256(analysis_path),
                   'seed': SEED, 'bootstrap_draws': repeats,
                   'summary': summary, 'per_question': details,
                   'notes': ['Exploratory development comparison; no independent test.',
                             'No-CE was selected after inspecting 14 ablations; intervals are not selection-adjusted.',
                             'Bootstrap assumes independent questions; unlabeled candidates are not verified negatives.',
                             'No-CE latency not measured; saved ablation predictions only.']},
                  f, ensure_ascii=False, indent=2, allow_nan=False)
    print('Results:', output)
    print('Error Analysis: OK')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('features', 'errors'), default='features')
    parser.add_argument('--bootstrap', type=int, default=10000)
    args = parser.parse_args()
    if args.mode == 'errors':
        return error_analysis(args.bootstrap)
    import numpy as np
    import lightgbm as lgb
    output = RESULTS / 'lambdamart_feature_analysis.json'
    require(not output.exists(), f'Output already exists: {output}')
    training_path = RESULTS / 'lambdamart_training.json'
    comparison_path = RESULTS / 'lambdamart_comparison.json'
    training = read_json(training_path)
    comparison = read_json(comparison_path)
    rows, audit = load_features()
    X, y, sizes, qids = make_matrix(rows, audit)
    require(verify_setup(audit, y, sizes, qids, lgb.__version__) == training['setup_sha256'], 'Setup mismatch')
    require(training['params'] == PARAMS and training['requested_rounds'] == NUM_BOOST_ROUND, 'Training settings changed')
    require(training['feature_names'] == list(FEATURE_NAMES) and training['group_query_ids'] == qids and
            training['group_sizes'] == sizes and training['feature_sha256'] == audit['output_sha256'], 'Training input mismatch')
    require(comparison['lightgbm_version'] == training['lightgbm_version'] == lgb.__version__, 'LightGBM version mismatch')
    require(sha256(MODEL) == training['model_sha256'] == comparison['model_sha256'], 'Model hash mismatch')
    require(sha256(training_path) == comparison['training_sha256'] and
            sha256(RESULTS/'ranking_feature_audit.json') == comparison['feature_audit_sha256'], 'Comparison input mismatch')
    require(comparison['feature_names'] == list(FEATURE_NAMES) and comparison['config']['limit'] is None, 'Full comparison required')
    questions, hashes = load_candidates(None)
    require(comparison['assets'] == hashes, 'Validation asset mismatch')
    cached = {r['id']: r for r in comparison['per_question']}
    require(len(cached) == len(comparison['per_question']) == len(questions) and
            set(cached) == {q['id'] for q in questions}, 'Validation ID mismatch')
    require(not set(qids).intersection(cached), 'Train/validation overlap')
    matrices = [cached_matrix(q, cached[q['id']]) for q in questions]
    full = lgb.Booster(model_file=str(MODEL))
    require(full.feature_name() == list(FEATURE_NAMES) and full.num_trees() == training['actual_trees'], 'Full model mismatch')
    indices = list(range(len(FEATURE_NAMES)))
    full_summary, full_details = evaluate(full, indices, questions, matrices)
    for d in full_details:
        now = d['models']['model']
        old = cached[d['id']]['models']['lambdamart']
        require(now['ranked_ids'] == old['ranked_ids'] and np.allclose(now['candidate_scores'], old['candidate_scores'], rtol=0, atol=1e-10), f'Full model prediction mismatch: {d["id"]}')
        require(now['metrics'] == old['metrics'], 'Full metric mismatch')
    print(f'Full Model Exact Rank Match: {len(questions)}/{len(questions)}')
    importance = feature_importance(full, FEATURE_NAMES)
    print('\n[Feature Importance]')
    for name, v in sorted(importance.items(), key=lambda kv: -kv[1]['gain']):
        print(f'{name:22} Split: {v["split"]:3} | Gain: {v["gain"]:10.6f} | Gain%: {v["gain_pct"]:6.2f}')
    # 단일 특징 10개 및 중복되지 않는 특징군 4개를 제거한다.
    experiments = {'drop_' + k: (k,) for k in FEATURE_NAMES}
    experiments.update({'drop_group_' + k: v for k,v in BLOCKS.items() if len(v) > 1})
    print('\n[Ablation: retrain; delta = ablated - full]')
    print(f'{"Experiment":30} {"Doc MRR":>9} {"Doc NDCG":>9} {"Evd MRR":>9} {"Evd NDCG":>9}')
    results = {}
    for name, removed in experiments.items():
        kept = [k for k in FEATURE_NAMES if k not in removed]
        idx = [FEATURE_NAMES.index(k) for k in kept]
        model = fit_ablation(X, y, sizes, kept, idx)
        summary, details = evaluate(model, idx, questions, matrices)
        change = delta(summary, full_summary)
        print(f'{name:30} {change["document"]["MRR@10"]:+9.4f} {change["document"]["NDCG@5"]:+9.4f} {change["evidence"]["MRR@10"]:+9.4f} {change["evidence"]["NDCG@5"]:+9.4f}', flush=True)
        results[name] = {'removed': list(removed), 'kept': kept, 'actual_trees': model.num_trees(),
                         'importance': feature_importance(model, kept), 'summary': summary,
                         'delta_vs_full': change, 'per_question': details}
    report = {'scope': 'exploratory development evaluation; fixed candidates; ablation retrained on identical labeled groups; no hyperparameter selection',
              'comparison_sha256': sha256(comparison_path), 'training_sha256': sha256(training_path),
              'model_sha256': sha256(MODEL), 'lightgbm_version': lgb.__version__,
              'params': PARAMS, 'requested_rounds': NUM_BOOST_ROUND, 'feature_names': list(FEATURE_NAMES),
              'train_rows': len(y), 'train_groups': len(sizes), 'validation_questions': len(questions),
              'full_summary': full_summary, 'full_importance': importance,
              'ablations': results}
    with output.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print('Ablation Experiments:', len(results))
    print('Results:', output)
    print('Feature Analysis: OK')


if __name__ == '__main__':
    main()
