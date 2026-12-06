"""고정 Hybrid 후보에서 기존/학습 CrossEncoder의 재정렬 성능을 비교한다."""

import argparse
import hashlib
import json
import math
import statistics
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'results' / 'baseline.json'
CORPUS = ROOT / 'datasets' / 'corpus_chunks.jsonl'
EVIDENCE = ROOT / 'datasets' / 'clean' / 'val_evidence.jsonl'
VAL = ROOT.parent / 'data' / 'processed' / 'val_106.json'
TRAIN_PAIRS = ROOT / 'datasets' / 'clean' / 'train_reranker_pairs.jsonl'
TRAIN_RESULT = ROOT / 'results' / 'reranker_training.json'
MODELS = {'base': ROOT.parent / 'models' / 'ms-marco-MiniLM-L6-v2',
          'tuned': ROOT / 'models' / 'reranker_bce'}
OUTPUT = ROOT / 'results' / 'reranker_comparison.json'
MAX_LENGTH = 512
BATCH_SIZE = 8
CANDIDATE_K = 10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with path.open(encoding='utf-8') as file:
        return json.load(file)


def read_jsonl(path):
    with path.open(encoding='utf-8') as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def filename_key(value):
    return value.replace('\\', '/').rsplit('/', 1)[-1].casefold()


def text_key(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def load_candidates(limit):
    """기준선의 Hybrid Top 10과 원본 코퍼스의 청크를 대조한다."""
    baseline = read_json(BASELINE)
    training = read_json(TRAIN_RESULT)
    hashes = {p.name: sha256(p) for p in
              (BASELINE, CORPUS, EVIDENCE, VAL, TRAIN_PAIRS, TRAIN_RESULT)}
    require(hashes[CORPUS.name] == baseline['corpus_sha256'], 'Corpus hash mismatch')
    require(hashes[VAL.name] == baseline['dataset_sha256'], 'Validation hash mismatch')
    for p in (EVIDENCE, TRAIN_PAIRS):
        require(hashes[p.name] == training['dataset_hashes'][p.name], f'Training asset changed: {p.name}')
    require(baseline['limit'] is None, 'Full baseline required')
    config = baseline['config']['reranker']
    require(config['candidate_k'] == CANDIDATE_K and config['max_length'] == MAX_LENGTH
            and config['batch_size'] == BATCH_SIZE, 'Baseline configuration mismatch')
    require(training['config']['max_length'] == MAX_LENGTH, 'Training max length mismatch')
    evidence = {}
    for row in read_jsonl(EVIDENCE):
        qid = row['query_id']
        require(qid not in evidence, f'Duplicate validation ID: {qid}')
        evidence[qid] = row
    train_rows = list(read_jsonl(TRAIN_PAIRS))
    train_ids = {r['query_id'] for r in train_rows}
    train_questions = {text_key(r['query']) for r in train_rows}
    require(not train_ids.intersection(evidence), 'Train/validation ID overlap')
    require(not train_questions.intersection(text_key(r['question']) for r in evidence.values()),
            'Train/validation question overlap')
    rows = baseline['per_question']
    ids = [r['id'] for r in rows]
    require(len(ids) == len(set(ids)) == baseline['questions_evaluated'], 'Invalid baseline IDs')
    require(set(ids) == {qid for qid, r in evidence.items() if not r['is_impossible']},
            'Baseline/answerable evidence IDs differ')
    if limit is not None:
        rows = rows[:limit]
    wanted = {c['chunk_id'] for r in rows for c in r['rankings']['hybrid'][:CANDIDATE_K]}
    chunks = {}
    for chunk in read_jsonl(CORPUS):
        cid = chunk['chunk_id']
        if cid in wanted:
            require(cid not in chunks, f'Duplicate corpus chunk: {cid}')
            chunks[cid] = chunk
    require(chunks.keys() == wanted, 'Missing baseline candidate chunks')
    questions = []
    for row in rows:
        qid = row['id']
        ev = evidence[qid]
        hits = row['rankings']['hybrid'][:CANDIDATE_K]
        candidate_ids = [c['chunk_id'] for c in hits]
        require(len(candidate_ids) == CANDIDATE_K and len(set(candidate_ids)) == CANDIDATE_K,
                f'Invalid candidate set: {qid}')
        candidates = [chunks[cid] for cid in candidate_ids]
        require(all(filename_key(c['filename']) == filename_key(h['filename'])
                    for c, h in zip(candidates, hits)), f'Candidate filename mismatch: {qid}')
        relevant_docs = {filename_key(f) for f in row['relevant_filenames']}
        require(relevant_docs == {filename_key(f) for f in ev['reference_filenames']}
                and relevant_docs, f'Reference mismatch: {qid}')
        groups = [set(g['chunk_ids']) for g in ev['evidence_groups']]
        relevant_chunks = set().union(*groups) if groups else set()
        require(relevant_chunks == set(ev['positive_chunk_ids']) | set(ev['multi_chunk_ids']),
                f'Evidence groups mismatch: {qid}')
        old = [c['chunk_id'] for c in row['rankings']['reranker'][:CANDIDATE_K]]
        require(len(old) == CANDIDATE_K and set(old) == set(candidate_ids), f'Baseline rerank mismatch: {qid}')
        questions.append({'id': qid, 'question': ev['question'], 'status': ev['status'],
                          'candidates': candidates, 'docs': relevant_docs, 'chunks': relevant_chunks,
                          'groups': groups, 'old_rank': old})
    return questions, hashes


def metrics(ranked, relevant, groups=None):
    """전체 알려진 정답 기준 IDCG. 중복 문서는 최초 등장만 관련으로 처리한다."""
    require(bool(relevant), 'Empty relevance set')
    seen = set()
    labels = []
    for item in ranked:
        labels.append(int(item in relevant and item not in seen))
        seen.add(item)
    result = {}
    for k in (1, 5, 10):
        top = labels[:k]
        dcg = sum(v / math.log2(i + 2) for i, v in enumerate(top))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
        result[f'Hit@{k}'] = float(any(top))
        result[f'Recall@{k}'] = sum(top) / len(relevant)
        result[f'MRR@{k}'] = next((1 / (i + 1) for i, v in enumerate(top) if v), 0.0)
        result[f'NDCG@{k}'] = dcg / idcg
        if groups is not None:
            result[f'CompleteGroupHit@{k}'] = float(any(g <= set(ranked[:k]) for g in groups))
    return result


def score_ranking(question, ranked):
    by_id = {c['chunk_id']: c for c in question['candidates']}
    require(len(ranked) == len(by_id) and set(ranked) == by_id.keys(), 'Ranked candidates changed')
    result = {'document': metrics([filename_key(by_id[c]['filename']) for c in ranked], question['docs'])}
    if question['chunks']:
        result['evidence'] = metrics(ranked, question['chunks'], question['groups'])
    return result


def percentile(values, p):
    values = sorted(values)
    pos = (len(values) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarize(details, name):
    result = {}
    for scope in ('document', 'evidence'):
        rows = [r['models'][name]['metrics'][scope] for r in details if scope in r['models'][name]['metrics']]
        if rows:
            result[scope] = {'questions': len(rows), 'metrics': {
                k: statistics.mean(r[k] for r in rows) for k in rows[0]}}
    latency = [v for r in details for v in r['models'][name].get('latency_ms', [])]
    if latency:
        result['latency_ms'] = {'p50': percentile(latency, .5), 'p95': percentile(latency, .95),
                                'samples': len(latency)}
    return result


def rank_scores(candidates, scores):
    require(len(candidates) == len(scores) and all(math.isfinite(s) for s in scores), 'Invalid scores')
    # 동점은 원래 Hybrid 순서를 유지한다.
    return [candidates[i]['chunk_id'] for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i))]


def sync(torch, device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def predict(torch, tokenizer, model, question, device):
    sync(torch, device)
    start = time.perf_counter()
    scores = []
    candidates = question['candidates']
    with torch.inference_mode():
        for i in range(0, len(candidates), BATCH_SIZE):
            batch = candidates[i:i + BATCH_SIZE]
            inputs = tokenizer([question['question']] * len(batch), [c['text'] for c in batch],
                               padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors='pt')
            logits = model(**{k: v.to(device) for k, v in inputs.items()}).logits.squeeze(-1)
            require(logits.shape == (len(batch),), 'Unexpected logit shape')
            scores.extend(logits.float().cpu().tolist())
    ranked = rank_scores(candidates, scores)
    sync(torch, device)
    return ranked, scores, (time.perf_counter() - start) * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--device', choices=('auto', 'mps', 'cuda', 'cpu'), default='auto')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    require(args.limit is None or args.limit > 0, 'Invalid limit')
    require(args.repeats > 0, 'Invalid repeats')
    output = args.output or (OUTPUT if args.limit is None else OUTPUT.with_name('reranker_comparison_smoke.json'))
    require(not output.exists(), f'Output already exists: {output}')
    questions, hashes = load_candidates(args.limit)
    print('[Fixed Candidate Validation]', flush=True)
    print('Document Questions:', len(questions))
    print('Evidence Questions:', sum(bool(q['chunks']) for q in questions))
    print('Candidate K:', CANDIDATE_K)
    print('Corpus / Validation / Train Overlap: OK', flush=True)
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    selected = args.device if args.device != 'auto' else (
        'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(selected)
    models = {}
    model_hashes = {}
    for name, path in MODELS.items():
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device).eval()
        require(model.config.num_labels == 1, f'Invalid model: {name}')
        models[name] = (tokenizer, model)
        model_hashes[name] = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob('*')) if p.is_file()}
    # 동일 토크나이저 입력을 확인한다. 모델별 가중치 외 조건은 유지한다.
    for q in questions:
        texts = [c['text'] for c in q['candidates']]
        inputs = [t([q['question']] * len(texts), texts, padding=False, truncation=True,
                    max_length=MAX_LENGTH) for t, _ in models.values()]
        require(inputs[0] == inputs[1], f'Tokenizer input mismatch: {q["id"]}')
    print('Device:', device, '| Batch Size:', BATCH_SIZE, '| Repeats:', args.repeats, flush=True)
    for tokenizer, model in models.values():
        for q in questions[:3]:
            predict(torch, tokenizer, model, q, device)
    details = []
    for i, q in enumerate(questions):
        initial = [c['chunk_id'] for c in q['candidates']]
        row = {'id': q['id'], 'status': q['status'], 'candidate_ids': initial,
               'relevant_filenames': sorted(q['docs']), 'relevant_chunk_ids': sorted(q['chunks']),
               'saved_baseline_rank': q['old_rank'], 'models': {'hybrid': {
                   'ranked_ids': initial, 'metrics': score_ranking(q, initial)}}}
        for repeat in range(args.repeats):
            order = ('base', 'tuned') if (i + repeat) % 2 == 0 else ('tuned', 'base')
            for name in order:
                ranked, scores, ms = predict(torch, *models[name], q, device)
                if repeat == 0:
                    row['models'][name] = {'ranked_ids': ranked, 'candidate_logits': scores,
                                          'metrics': score_ranking(q, ranked), 'latency_ms': []}
                row['models'][name]['latency_ms'].append(ms)
                if ranked != row['models'][name]['ranked_ids']:
                    row['models'][name]['repeat_rank_changed'] = True
        details.append(row)
        if (i + 1) % 10 == 0 or i + 1 == len(questions):
            print(f'Questions: {i + 1}/{len(questions)}', flush=True)
    summary = {name: summarize(details, name) for name in ('hybrid', 'base', 'tuned')}
    print('\n[Ranking Comparison]')
    for scope in ('document', 'evidence'):
        if scope not in summary['base']:
            continue
        print(f'{scope} ({summary["base"][scope]["questions"]} questions)')
        print(f'{"Model":<10} {"Hit@5":>8} {"MRR@10":>8} {"NDCG@5":>8} {"Hit@10":>8}')
        for name, result in summary.items():
            m = result[scope]['metrics']
            print(f'{name:<10} {m["Hit@5"]:8.4f} {m["MRR@10"]:8.4f} {m["NDCG@5"]:8.4f} {m["Hit@10"]:8.4f}')
    print('\n[Reranking Latency: ms]')
    for name in ('base', 'tuned'):
        latency = summary[name]['latency_ms']
        print(f'{name}: p50={latency["p50"]:.2f} | p95={latency["p95"]:.2f}')
    parity = sum(r['saved_baseline_rank'] == r['models']['base']['ranked_ids'] for r in details)
    print(f'Saved Baseline Exact Rank Match: {parity}/{len(details)}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump({'scope': 'fixed baseline hybrid top10; development evaluation', 'assets': hashes,
                   'model_hashes': model_hashes, 'device': str(device), 'torch_version': str(torch.__version__),
                   'config': {'candidate_k': CANDIDATE_K, 'batch_size': BATCH_SIZE, 'max_length': MAX_LENGTH,
                              'repeats': args.repeats, 'limit': args.limit, 'warmup_questions': min(3, len(questions))},
                   'latency_scope': 'tokenization + model forward + CPU scores + sorting; synchronized; pooled repetitions',
                   'saved_baseline_exact_rank_match': parity, 'summary': summary, 'per_question': details},
                  file, ensure_ascii=False, indent=2, allow_nan=False)
    print('Results:', output)
    print('Reranker Comparison: OK')


if __name__ == '__main__':
    main()
