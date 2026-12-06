"""5-1: 기존 Mining 결과로 고정 Hybrid 후보 및 관련성 레이블을 구성한다.

미검토 청크는 null로 유지한다. 실제 학습용 그룹은 1과 0을 모두 가진
질문에서 검증된 행만 선택한다. 전체 후보는 별도 보존한다.
"""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets'
CLEAN = DATA / 'clean'
RESULTS = ROOT / 'results'
HELD_OUT = {'TRAIN_Q049', 'DEV_Q243'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def index(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        require(key not in result, f'Duplicate key: {key}')
        result[key] = row
    return result


def filename_key(value):
    return value.replace('\\', '/').rsplit('/', 1)[-1].casefold()


def text_key(value):
    import unicodedata
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def hybrid_top10(candidates):
    """기존 Weighted RRF 및 파일명 단위 중복 제한을 재현한다."""
    index(candidates, 'chunk_id')
    index(candidates, 'row_id')
    scored = []
    seen_ranks = {'bm25': set(), 'dense': set()}
    for row in candidates:
        score = 0.0
        for channel, weight in (('bm25', 0.5), ('dense', 1.0)):
            rank, raw = row[f'{channel}_rank'], row[f'{channel}_score']
            if rank is None:
                require(raw is None, 'Score without rank')
                continue
            require(type(rank) is int and 1 <= rank <= 50 and raw is not None
                    and math.isfinite(raw), 'Invalid rank/score')
            require(rank not in seen_ranks[channel], 'Duplicate channel rank')
            seen_ranks[channel].add(rank)
            require(channel != 'bm25' or raw > 0, 'Invalid BM25 score')
            score += weight / (10 + rank)
        require(score > 0, 'No retrieval channel')
        scored.append({**row, 'rrf_score': score})
    ranked, seen = [], set()
    for row in sorted(scored, key=lambda r: (-r['rrf_score'], r['row_id'])):
        key = filename_key(row['filename'])
        if key in seen:
            continue
        seen.add(key)
        ranked.append({**row, 'hybrid_rank': len(ranked) + 1})
        if len(ranked) == 10:
            break
    return ranked


def load_selected_chunks(path, wanted, expected_hash):
    """전체 코퍼스를 메모리에 적재하지 않고 필요한 청크만 읽는다."""
    digest = hashlib.sha256()
    found = {}
    row_id = 0
    with path.open('rb') as f:
        for line in f:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            cid = row['chunk_id']
            if cid in wanted:
                require(cid not in found, f'Duplicate corpus chunk: {cid}')
                found[cid] = {**row, 'row_id': row_id}
            row_id += 1
    require(digest.hexdigest() == expected_hash, 'Corpus SHA256 mismatch')
    require(found.keys() == wanted, 'Missing corpus chunks')
    return found


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    paths = {name: CLEAN / (name + '.jsonl') for name in (
        'train_hard_candidates', 'train_hard_semantic_reviewed',
        'train_evidence', 'val_evidence', 'train_positive_pairs')}
    baseline_path = RESULTS / 'baseline.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    config = baseline['config']
    hybrid = config['hybrid']
    require(all(hybrid[k] == v for k, v in dict(candidate_k=50, rrf_k=10,
            bm25_weight=0.5, dense_weight=1.0, max_chunks_per_document=1).items())
            and config['reranker']['candidate_k'] == 10, 'Baseline config changed')
    train = index(read_jsonl(paths['train_evidence']), 'query_id')
    val = index(read_jsonl(paths['val_evidence']), 'query_id')
    positives = index(read_jsonl(paths['train_positive_pairs']), 'query_id', 'chunk_id')
    reviewed = index(read_jsonl(paths['train_hard_semantic_reviewed']), 'query_id', 'chunk_id')
    mined = index(read_jsonl(paths['train_hard_candidates']), 'query_id')
    require(not train.keys() & val.keys(), 'Train/validation ID overlap')
    expected = {(q['query_id'], cid) for q in train.values() for cid in q['positive_chunk_ids']}
    require(expected == positives.keys(), 'Positive evidence mapping mismatch')
    require(set(mined) == {(qid,) for qid, _ in expected if qid != 'TRAIN_Q049'},
            'Mining query coverage mismatch')
    val_questions = {text_key(q['question']) for q in val.values()}
    val_docs = {d for q in val.values() for d in q['reference_document_ids']}
    val_files = {filename_key(f) for q in val.values() for f in q['reference_filenames']}
    val_chunks = {c for q in val.values() for field in ('positive_chunk_ids', 'multi_chunk_ids', 'partial_chunk_ids') for c in q[field]}
    ranked = {}
    skipped = Counter()
    for key, record in mined.items():
        qid = key[0]
        if qid in HELD_OUT:
            skipped['held_out_query'] += 1
            continue
        q = train[key]
        require(record['anchor'] == q['question'] and set(record['positive_chunk_ids']) == set(q['positive_chunk_ids']), f'Query mismatch: {qid}')
        require(q['status'] == 'single' and not q['is_impossible'], f'Ineligible query: {qid}')
        if text_key(q['question']) in val_questions or set(q['reference_document_ids']) & val_docs or {filename_key(f) for f in q['reference_filenames']} & val_files:
            skipped['validation_overlap_query'] += 1
            continue
        ranked[qid] = hybrid_top10(record['candidates'])
    wanted = {r['chunk_id'] for rows in ranked.values() for r in rows}
    corpus = load_selected_chunks(DATA / 'corpus_chunks.jsonl', wanted, baseline['corpus_sha256'])
    all_rows, training_rows, review_queue = [], [], []
    counts, groups = Counter(), Counter()
    for qid, candidates in ranked.items():
        q = train[qid,]
        known = set(q['positive_chunk_ids'])
        ref_docs = set(q['reference_document_ids'])
        ref_files = {filename_key(f) for f in q['reference_filenames']}
        rows = []
        for c in candidates:
            cid = c['chunk_id']
            source = corpus[cid]
            require(all(c[k] == source[k] for k in ('row_id', 'document_id', 'filename')), f'Corpus metadata mismatch: {cid}')
            text = source['text']
            require(isinstance(text, str) and text.strip(), f'Empty text: {cid}')
            key = (qid, cid)
            review = reviewed.get(key)
            status = review['negative_review_status'] if review else 'unreviewed'
            label = None
            if c['document_id'] in val_docs or filename_key(c['filename']) in val_files or cid in val_chunks:
                reason = 'validation_reference_excluded'
            elif cid in known:
                p = positives[key]
                require(p['positive'] == text and p['anchor'] == q['question'] and p['answer'] == q['answer'], f'Positive source mismatch: {key}')
                label, reason = 1, 'verified_positive'
            elif status == 'approved':
                require(review['anchor'] == q['question'] and review['answer'] == q['answer'] and review['text'] == text and review['negative_review_note'].strip() and all(review[k] == c[k] for k in ('row_id', 'document_id', 'filename')), f'Approved negative source mismatch: {key}')
                require(c['document_id'] not in ref_docs and filename_key(c['filename']) not in ref_files and text_key(q['answer']) not in text_key(text), f'Unsafe negative: {key}')
                label, reason = 0, 'approved_negative'
            else:
                reason = 'not_verified'
            rows.append({'query_id': qid, 'query': q['question'], **c, 'document': text,
                         'label': label, 'label_source': reason, 'review_status': status})
            counts[reason] += 1
        all_rows.extend(rows)
        labels = {r['label'] for r in rows}
        groups['total'] += 1
        groups['positive_hit'] += int(1 in labels)
        groups['negative_hit'] += int(0 in labels)
        if 1 in labels and 0 in labels:
            groups['trainable'] += 1
            training_rows.extend(r for r in rows if r['label'] is not None)
        elif 1 in labels:
            groups['positive_without_negative'] += 1
        # 검토는 실제 검색 후보에서만 수행하며 과거 판정은 자동 변경하지 않는다.
        if 1 in labels:
            for r in rows:
                if r['label_source'] == 'not_verified' and r['review_status'] in ('pending', 'unreviewed'):
                    review_queue.append({**r, 'answer_for_review': q['answer'], 'needs_negative': 0 not in labels})
    review_queue.sort(key=lambda r: (not r['needs_negative'], r['hybrid_rank'], r['query_id']))
    outputs = {'candidates': CLEAN / 'train_ranking_candidates.jsonl',
               'labeled': CLEAN / 'train_ranking_labeled.jsonl',
               'review_queue': CLEAN / 'train_ranking_review_queue.jsonl'}
    for key, rows in [('candidates', all_rows), ('labeled', training_rows), ('review_queue', review_queue)]:
        write_jsonl(outputs[key], rows)
    report = {'scope': 'fixed base BM25/BGE hybrid top10; verified labels only; not feature matrix',
              'groups': dict(groups), 'labels': dict(counts), 'skipped': dict(skipped),
              'candidate_rows': len(all_rows), 'labeled_training_rows': len(training_rows),
              'review_queue_rows': len(review_queue),
              'input_sha256': {p.name: sha256(p) for p in [*paths.values(), baseline_path]},
              'corpus_sha256': baseline['corpus_sha256'],
              'output_sha256': {p.name: sha256(p) for p in outputs.values()}}
    out = RESULTS / 'ranking_dataset_audit.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('[LambdaMART Candidate Dataset]')
    print('Questions:', groups['total'])
    print('Candidate Rows:', len(all_rows))
    print('Positive Hit Questions:', groups['positive_hit'])
    print('Approved Negative Hit Questions:', groups['negative_hit'])
    print('Trainable Groups:', groups['trainable'])
    print('Positive Without Negative:', groups['positive_without_negative'])
    print('Verified Positive:', counts['verified_positive'])
    print('Approved Negative:', counts['approved_negative'])
    print('Unverified:', counts['not_verified'])
    print('Excluded Validation References:', counts['validation_reference_excluded'])
    print('Labeled Training Rows:', len(training_rows))
    print('Review Queue Rows:', len(review_queue))
    print('Skipped Queries:', dict(skipped))
    print('Results:', out)
    print('Dataset Audit: OK')


if __name__ == '__main__':
    main()
