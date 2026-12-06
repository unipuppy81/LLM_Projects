"""무작위 Negative 추출과 검색 기반 Hard Negative 후보 추출 및 필터링을 수행한다."""

import argparse
import hashlib
import json
import math
import os
import faulthandler
import time
import sys
import random
import re
from collections import Counter, defaultdict

from build_dataset import DATA_DIR, CHUNKS_PATH, filename_key, normalize_text, write_jsonl, read_jsonl


def text_key(text):
    """정규화된 문자열의 SHA-256 해시를 반환한다."""
    return hashlib.sha256(normalize_text(text).casefold().encode('utf-8')).digest()


def load_corpus(path):
    """전체 청크를 읽고 ID, 문서 및 원문 해시로 조회할 수 있게 구성한다."""
    chunks = []
    by_id = {}
    by_file = defaultdict(set)
    by_doc = defaultdict(set)
    with path.open(encoding='utf-8') as file:
        import json
        for row_id, line in enumerate(file):
            chunk = json.loads(line)
            cid = chunk['chunk_id']
            if cid in by_id or not isinstance(chunk['text'], str) or not chunk['text'].strip():
                raise ValueError(f'Invalid corpus chunk: {cid}')
            chunk.update(row_id=row_id, text_key=text_key(chunk['text']))
            chunks.append(chunk)
            by_id[cid] = chunk
            by_file[filename_key(chunk['filename'])].add(chunk['text_key'])
            by_doc[chunk['document_id']].add(chunk['text_key'])
    if not chunks:
        raise ValueError('Empty corpus')
    return chunks, by_id, by_file, by_doc


def sample_triplets(pairs, evidence, corpus, *, seed=42, negatives_per_positive=3, limit=None):
    """참조 문서와 중복 원문을 제외하고 질문별로 중복 없는 Negative를 추출한다."""
    chunks, by_id, by_file, by_doc = corpus
    queries = {row['query_id']: row for row in evidence}
    if len(queries) != len(evidence):
        raise ValueError('Duplicate evidence query ID')
    expected = {(q['query_id'], cid) for q in evidence for cid in q['positive_chunk_ids']}
    actual = {(p['query_id'], p['chunk_id']) for p in pairs}
    if actual != expected or len(actual) != len(pairs):
        raise ValueError('Positive pair and evidence mismatch')
    if negatives_per_positive < 1 or (limit is not None and limit < 1):
        raise ValueError('Invalid sampling size')
    rng = random.Random(seed)
    selected = pairs if limit is None else pairs[:limit]
    used_ids = defaultdict(set)
    used_texts = defaultdict(set)
    exclusions = {}
    rejections = Counter()
    triplets = []
    for pair in selected:
        qid = pair['query_id']
        q = queries[qid]
        positive = by_id[pair['chunk_id']]
        if q['status'] != 'single' or q['is_impossible'] or (
            pair['anchor'] != q['question'] or pair['answer'] != q['answer'] or
            pair['positive'] != positive['text'] or any(
                pair[key] != positive[key] for key in ('row_id', 'document_id', 'filename', 'start_char', 'end_char')
            )
        ):
            raise ValueError(f'Invalid positive pair: {qid}/{positive["chunk_id"]}')
        if qid not in exclusions:
            files = {filename_key(f) for f in q['reference_filenames']}
            docs = set(q['reference_document_ids'])
            ids = set(q['positive_chunk_ids']) | set(q['multi_chunk_ids']) | set(q['partial_chunk_ids'])
            hashes = set()
            for cid in ids:
                c = by_id[cid]
                files.add(filename_key(c['filename']))
                docs.add(c['document_id'])
                hashes.add(c['text_key'])
            for name in files:
                hashes.update(by_file.get(name, set()))
            for doc in docs:
                hashes.update(by_doc.get(doc, set()))
            exclusions[qid] = files, docs, ids, hashes
        files, docs, ids, hashes = exclusions[qid]
        answer = normalize_text(q['answer']).casefold()
        if not answer:
            raise ValueError(f'Empty positive answer: {qid}')
        count = 0
        # 후보 추출 횟수를 제한하여 조건을 충족하는 청크가 부족할 때 무한 반복을 방지한다.
        for _ in range(max(1000, 100 * negatives_per_positive)):
            c = rng.choice(chunks)
            cid = c['chunk_id']
            h = c['text_key']
            if filename_key(c['filename']) in files or c['document_id'] in docs or cid in ids:
                rejections['reference'] += 1
                continue
            if h in hashes:
                rejections['duplicate_reference_text'] += 1
                continue
            if cid in used_ids[qid] or h in used_texts[qid]:
                rejections['duplicate_negative'] += 1
                continue
            if answer in normalize_text(c['text']).casefold():
                rejections['answer_string'] += 1
                continue
            used_ids[qid].add(cid)
            used_texts[qid].add(h)
            triplets.append({
                'query_id': qid, 'anchor': pair['anchor'], 'answer': pair['answer'],
                'positive': pair['positive'], 'negative': c['text'],
                'positive_chunk_id': positive['chunk_id'], 'positive_document_id': positive['document_id'],
                'positive_filename': positive['filename'], 'positive_row_id': positive['row_id'],
                'negative_chunk_id': cid, 'negative_document_id': c['document_id'],
                'negative_filename': c['filename'], 'negative_row_id': c['row_id'],
                'positive_match_type': pair['match_type'], 'negative_type': 'random',
                'negative_review_status': 'unreviewed', 'sampling_seed': seed,
            })
            count += 1
            if count == negatives_per_positive:
                break
        if count != negatives_per_positive:
            raise ValueError(f'Insufficient negative candidates: {qid}/{positive["chunk_id"]}')
    return triplets, rejections


def mining_queries(pairs, evidence, limit=None):
    """단일 청크 정답 쌍을 질문별로 묶고 정답 근거와 일치하는지 검사한다."""
    queries = {row['query_id']: row for row in evidence}
    if len(queries) != len(evidence):
        raise ValueError('Duplicate evidence query ID')
    expected = {(q['query_id'], cid) for q in evidence for cid in q['positive_chunk_ids']}
    actual = {(p['query_id'], p['chunk_id']) for p in pairs}
    if expected != actual or len(actual) != len(pairs):
        raise ValueError('Positive pair and evidence mismatch')
    grouped = defaultdict(list)
    for pair in pairs:
        qid = pair['query_id']
        q = queries[qid]
        if q['status'] != 'single' or q['is_impossible'] or pair['anchor'] != q['question'] or pair['answer'] != q['answer']:
            raise ValueError(f'Invalid positive pair: {qid}')
        grouped[qid].append(pair['chunk_id'])
    # 제목과 본문의 CVE가 불일치하는 문항을 검증 전까지 보류한다.
    held_out = {'TRAIN_Q049'}
    selected = [dict(query_id=qid, anchor=queries[qid]['question'],
                     positive_chunk_ids=ids) for qid, ids in grouped.items()
                if qid not in held_out]
    return selected[:limit], sorted(held_out.intersection(grouped))


def combine_candidates(bm25_hits, dense_hits, chunks, row_map):
    """검색 채널별 점수와 순위를 유지하며 동일 청크를 하나로 합친다."""
    candidates = {}
    for channel, hits in (('bm25', bm25_hits), ('dense', dense_hits)):
        for rank, (row_id, score) in enumerate(hits, 1):
            row_id, score = int(row_id), float(score)
            if row_id < 0 or row_id >= len(chunks) or not math.isfinite(score):
                raise ValueError(f'Invalid {channel} result: {row_id}, {score}')
            if channel == 'bm25' and score <= 0:
                continue
            chunk = chunks[row_id]
            if row_map[chunk['chunk_id']] != row_id:
                raise ValueError('Corpus row mismatch')
            item = candidates.setdefault(row_id, {
                'chunk_id': chunk['chunk_id'], 'row_id': row_id,
                'document_id': chunk['document_id'], 'filename': chunk['filename'],
                'bm25_rank': None, 'bm25_score': None,
                'dense_rank': None, 'dense_score': None,
            })
            if item[f'{channel}_rank'] is not None:
                raise ValueError(f'Duplicate {channel} result: {row_id}')
            item[f'{channel}_rank'] = rank
            item[f'{channel}_score'] = score
    # 후보의 출력 순서는 재현 가능한 순서로 고정하고 채널별 순위는 별도로 보존한다.
    return [candidates[row_id] for row_id in sorted(candidates)]


def mine_candidates(limit=None, top_k=50, batch_size=1, threads=1):
    """BM25와 BGE 검색으로 학습 질문별 상위 청크 후보를 저장한다."""
    # CPU 병렬 실행을 제한하고 토크나이저의 별도 스레드 풀을 비활성화한다.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(threads)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    print('Initializing CPU runtime...', flush=True)
    # PyTorch를 FAISS보다 먼저 로딩한다.
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    import numpy as np
    import faiss
    project_dir = DATA_DIR.parent.parent
    sys.path.insert(0, str(project_dir / 'scripts'))
    import bm25_search as bm25
    import dense_search as dense
    import hybrid_search as hybrid

    clean_dir = DATA_DIR / 'clean'
    pairs = read_jsonl(clean_dir / 'train_positive_pairs.jsonl')
    evidence = read_jsonl(clean_dir / 'train_evidence.jsonl')
    queries, held_out = mining_queries(pairs, evidence, limit)
    if not queries:
        raise ValueError('No eligible training questions')
    bm25.INDEX_DIR = DATA_DIR / 'bm25_index'
    dense.CHUNKS_PATH = CHUNKS_PATH
    dense.INDEX_PATH = DATA_DIR / 'corpus_faiss_pca192_hnsw_m32.index'
    if (dense.FAISS_INDEX_TYPE != 'hnsw' or not dense.PCA_ENABLED or
            dense.PCA_DIMENSION != 192 or dense.HNSW_M != 32):
        raise ValueError('Unexpected retrieval configuration')
    print('Loading dense retriever...', flush=True)
    model, index, chunks = dense.load_retriever()
    # 검색 설정에서 지정한 스레드 수 대신 이 실행의 CPU 제한을 적용한다.
    faiss.omp_set_num_threads(threads)
    print('Mining CPU threads:', threads, flush=True)
    print('Loading BM25 index...', flush=True)
    retriever, tokenizer, row_map = hybrid.load_bm25(chunks)
    print('Checking corpus alignment...', flush=True)
    # BM25 저장 코퍼스와 FAISS 행에 대응하는 청크의 순서 및 내용을 비교한다.
    if len(retriever.corpus) != len(chunks):
        raise ValueError('BM25 corpus size mismatch')
    for i, chunk in enumerate(chunks):
        stored = retriever.corpus[i]
        if any(stored[key] != chunk[key] for key in ('chunk_id', 'filename', 'text')):
            raise ValueError(f'BM25 corpus alignment mismatch at row {i}')
    for pair in pairs:
        i = row_map[pair['chunk_id']]
        if i != pair['row_id'] or chunks[i]['text'] != pair['positive']:
            raise ValueError(f'Positive corpus mismatch: {pair["query_id"]}')
    # 기존 기준선에 기록된 해시를 이용해 코퍼스 및 인덱스의 변경 여부를 확인한다.
    baseline_path = DATA_DIR.parent / 'results' / 'baseline.json'
    with baseline_path.open(encoding='utf-8') as file:
        baseline = json.load(file)
    for key, path in (('corpus_sha256', CHUNKS_PATH), ('hnsw_sha256', dense.INDEX_PATH)):
        with path.open('rb') as file:
            digest = hashlib.file_digest(file, 'sha256').hexdigest()
        if digest != baseline[key]:
            raise ValueError(f'Baseline hash mismatch: {path}')
    k = min(top_k, len(chunks))
    output_dir = DATA_DIR / 'smoke' if limit is not None else clean_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'train_hard_candidates.jsonl'
    temporary = path.with_suffix('.jsonl.tmp')
    counts = Counter()
    print('Mining Questions:', len(queries), flush=True)
    print('Held-out Questions:', held_out, flush=True)
    print('Top K per Channel:', k, flush=True)
    print('Query Batch Size:', batch_size, flush=True)
    try:
        with temporary.open('w', encoding='utf-8') as file:
            for start in range(0, len(queries), batch_size):
                batch = queries[start:start + batch_size]
                label = f'{start + 1}-{min(start + batch_size, len(queries))}/{len(queries)}'
                started = time.perf_counter()
                print(f'[{label}] Encoding queries...', flush=True)
                vectors = dense.encode_questions(model, [q['anchor'] for q in batch])
                print(f'[{label}] Encoding done: {time.perf_counter() - started:.3f}s', flush=True)
                if not np.isfinite(vectors).all():
                    raise ValueError('Invalid query embeddings')
                started = time.perf_counter()
                print(f'[{label}] FAISS search...', flush=True)
                scores, indices = index.search(vectors, k)
                print(f'[{label}] FAISS done: {time.perf_counter() - started:.3f}s', flush=True)
                for q, d_scores, d_ids in zip(batch, scores, indices):
                    started = time.perf_counter()
                    print(f'[{q["query_id"]}] BM25 search...', flush=True)
                    hits = bm25.retrieve(q['anchor'], retriever, tokenizer, k)
                    print(f'[{q["query_id"]}] BM25 done: {time.perf_counter() - started:.3f}s', flush=True)
                    sparse = [(row_map[h['chunk_id']], h['score']) for h in hits]
                    semantic = [(i, s) for i, s in zip(d_ids, d_scores) if i >= 0]
                    candidates = combine_candidates(sparse, semantic, chunks, row_map)
                    positive_ids = set(q['positive_chunk_ids'])
                    counts['bm25'] += sum(c['bm25_rank'] is not None for c in candidates)
                    counts['dense'] += sum(c['dense_rank'] is not None for c in candidates)
                    counts['shared'] += sum(c['bm25_rank'] is not None and c['dense_rank'] is not None for c in candidates)
                    counts['unique'] += len(candidates)
                    counts['positive_hit_questions'] += int(any(c['chunk_id'] in positive_ids for c in candidates))
                    file.write(json.dumps({**q, 'candidates': candidates}, ensure_ascii=False, allow_nan=False) + '\n')
                print(f'Mined: {min(start + batch_size, len(queries))}/{len(queries)}', flush=True)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print('\n[Hard Negative Candidate Mining]')
    print('Questions:', len(queries))
    print('BM25 Candidates:', counts['bm25'])
    print('Dense Candidates:', counts['dense'])
    print('Shared Candidates:', counts['shared'])
    print('Unique Query-Chunk Candidates:', counts['unique'])
    print('Positive Hit Questions:', counts['positive_hit_questions'])
    print('Saved:', path)


def reference_exclusions(rows, corpus):
    """참조 문서와 근거 청크 및 해당 문서의 정규화 원문 해시를 수집한다."""
    _, by_id, by_file, by_doc = corpus
    files, docs, ids, hashes = set(), set(), set(), set()
    for row in rows:
        files.update(filename_key(name) for name in row['reference_filenames'])
        docs.update(row['reference_document_ids'])
        for field in ('positive_chunk_ids', 'multi_chunk_ids', 'partial_chunk_ids'):
            ids.update(row[field])
    for cid in ids:
        chunk = by_id[cid]
        files.add(filename_key(chunk['filename']))
        docs.add(chunk['document_id'])
    for name in files:
        hashes.update(by_file.get(name, ()))
    for doc in docs:
        hashes.update(by_doc.get(doc, ()))
    return files, docs, ids, hashes


def candidate_rrf(candidate):
    """채널별 순위를 가중 역순위 융합 점수로 변환한다."""
    score = 0.0
    for channel, weight in (('bm25', 0.5), ('dense', 1.0)):
        rank = candidate[f'{channel}_rank']
        raw_score = candidate[f'{channel}_score']
        if rank is None:
            if raw_score is not None:
                raise ValueError('Score without retrieval rank')
            continue
        if type(rank) is not int or rank < 1 or raw_score is None or not math.isfinite(raw_score):
            raise ValueError('Invalid retrieval rank or score')
        score += weight / (10 + rank)
    if score <= 0:
        raise ValueError('Candidate has no retrieval channel')
    return score


def filter_query_candidates(record, query, corpus, val_exclusions):
    """참조 문서, 정답 문자열 및 중복 원문을 제외하고 후보 순위를 정한다."""
    _, by_id, _, _ = corpus
    qid = query['query_id']
    if (record['query_id'] != qid or record['anchor'] != query['question'] or
            set(record['positive_chunk_ids']) != set(query['positive_chunk_ids'])):
        raise ValueError(f'Candidate query mismatch: {qid}')
    files, docs, ids, hashes = reference_exclusions([query], corpus)
    vf, vd, vi, vh = val_exclusions
    answer = normalize_text(query['answer']).casefold()
    if not answer:
        raise ValueError(f'Empty answer: {qid}')
    rejected = Counter()
    ranked = []
    seen = set()
    for item in record['candidates']:
        cid = item['chunk_id']
        if cid in seen:
            raise ValueError(f'Duplicate candidate ID: {qid}/{cid}')
        seen.add(cid)
        chunk = by_id[cid]
        if any(item[k] != chunk[k] for k in ('row_id', 'document_id', 'filename')):
            raise ValueError(f'Candidate corpus mismatch: {qid}/{cid}')
        ranked.append({**item, 'rrf_score': candidate_rrf(item)})
    ranked.sort(key=lambda row: (-row['rrf_score'], row['row_id']))
    retained = []
    used_hashes = set()
    # 후보별 최초 제외 사유를 집계하여 입력 수와 출력 수를 대조할 수 있게 한다.
    for item in ranked:
        cid = item['chunk_id']
        c = by_id[cid]
        name, doc, h = filename_key(c['filename']), c['document_id'], c['text_key']
        if cid in ids:
            reason = 'known_evidence_chunk'
        elif name in files or doc in docs:
            reason = 'query_reference_document'
        elif h in hashes:
            reason = 'duplicate_reference_text'
        elif cid in vi or name in vf or doc in vd:
            reason = 'validation_reference'
        elif h in vh:
            reason = 'duplicate_validation_text'
        elif answer in normalize_text(c['text']).casefold():
            reason = 'answer_string'
        elif h in used_hashes:
            reason = 'duplicate_candidate_text'
        else:
            used_hashes.add(h)
            retained.append({**item, 'filtered_rank': len(retained) + 1,
                             'negative_review_status': 'pending'})
            continue
        rejected[reason] += 1
    if len(ranked) != len(retained) + sum(rejected.values()):
        raise ValueError(f'Candidate count mismatch: {qid}')
    return retained, rejected


def filter_hard_candidates(limit=None, review_k=10, audit_size=30, seed=42):
    """검색 후보를 필터링하고 의미 검토용 상위 청크와 감사 표본을 저장한다."""
    clean_dir = DATA_DIR / 'clean'
    pairs = read_jsonl(clean_dir / 'train_positive_pairs.jsonl')
    evidence = read_jsonl(clean_dir / 'train_evidence.jsonl')
    val = read_jsonl(clean_dir / 'val_evidence.jsonl')
    expected, held_out = mining_queries(pairs, evidence)
    records = read_jsonl(clean_dir / 'train_hard_candidates.jsonl')
    if [r['query_id'] for r in records] != [r['query_id'] for r in expected]:
        raise ValueError('Full candidate file does not match eligible training queries')
    records = records[:limit]
    queries = {q['query_id']: q for q in evidence}
    # 후보의 행 번호가 동일 코퍼스를 참조하도록 기준선의 파일 해시를 확인한다.
    with (DATA_DIR.parent / 'results' / 'baseline.json').open(encoding='utf-8') as file:
        baseline = json.load(file)
    with CHUNKS_PATH.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != baseline['corpus_sha256']:
            raise ValueError('Baseline corpus hash mismatch')
    print('Loading corpus...', flush=True)
    corpus = load_corpus(CHUNKS_PATH)
    val_exclusions = reference_exclusions(val, corpus)
    filtered, review = [], []
    rejections = Counter()
    counts = Counter()
    insufficient = []
    for record in records:
        qid = record['query_id']
        q = queries[qid]
        kept, rejected = filter_query_candidates(record, q, corpus, val_exclusions)
        counts['input'] += len(record['candidates'])
        counts['retained'] += len(kept)
        counts['nonempty'] += bool(kept)
        rejections.update(rejected)
        filtered.append({**record, 'candidates': kept, 'rejections': dict(rejected)})
        # 동일 문서의 인접 청크만 검토 대상으로 집중되는 것을 방지한다.
        selected_docs = set()
        selected = []
        for item in kept:
            doc = item['document_id']
            if doc in selected_docs:
                continue
            selected_docs.add(doc)
            selected.append({**item, 'text': corpus[1][item['chunk_id']]['text']})
            if len(selected) == review_k:
                break
        if len(selected) < review_k:
            insufficient.append(qid)
        for item in selected:
            review.append({'query_id': qid, 'anchor': q['question'], 'answer': q['answer'],
                           'positive_chunk_ids': q['positive_chunk_ids'], **item,
                           'negative_review_note': ''})
    # 감사 표본은 재현 가능한 무작위 추출이며 전체 후보의 의미 검증을 대체하지 않는다.
    audit = random.Random(seed).sample(review, min(audit_size, len(review)))
    output_dir = DATA_DIR / 'smoke' if limit is not None else clean_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (('train_hard_filtered', filtered), ('train_hard_review', review),
                       ('train_hard_filter_audit', audit)):
        path = output_dir / f'{name}.jsonl'
        write_jsonl(path, rows)
        print('Saved:', path)
    print('\n[Hard Negative Candidate Filtering]')
    print('Questions:', len(records))
    print('Held-out Questions:', held_out)
    print('Input Candidates:', counts['input'])
    print('Rejected Candidates:', sum(rejections.values()), dict(rejections))
    print('Retained Candidates:', counts['retained'])
    print('Questions with Candidates:', counts['nonempty'])
    print('Review Candidates:', len(review))
    print('Questions Below Review K:', len(insufficient), insufficient)
    print('Audit Samples:', len(audit))
    print('Semantic Review Status: pending')


# 관련성 점수와 식별자 검사를 이용하여 의미 검토 대상을 구분한다.
def issue_identifiers(text):
    """CVE, APAR 및 명시적인 SQLCODE 식별자를 비교용 집합으로 추출한다."""
    text = text.upper()
    ids = set(re.findall(r'\bCVE-\d{4}-\d{4,}\b', text))
    ids.update(re.findall(r'\b(?:JR|IJ|IT|PH|PI|PM|PK|OA|IC|IV|LI|IZ|LO|SE|PJ)\d{5}\b', text))
    ids.update('SQLCODE:' + str(int(x)) for x in re.findall(r'\bSQLCODE\s*[:=]?\s*([+-]?\d+)\b', text))
    return ids


def semantic_decision(row, positive_score, candidate_score, max_logit=0.0, min_margin=3.0):
    """정답 관련 가능성과 점수 차이를 검사하고 자동 선별 결과를 반환한다."""
    if not math.isfinite(positive_score) or not math.isfinite(candidate_score):
        raise ValueError('Non-finite CrossEncoder score')
    common = sorted(issue_identifiers(row['anchor'] + '\n' + row['answer']) & issue_identifiers(row['text']))
    margin = positive_score - candidate_score
    reasons = []
    if row['query_id'] in {'TRAIN_Q049', 'DEV_Q243'}:
        reasons.append('question_answer_mismatch_holdout')
    if common:
        reasons.append('shared_issue_identifier')
    if positive_score <= 0:
        reasons.append('weak_positive_score')
    if candidate_score > max_logit:
        reasons.append('candidate_score_above_threshold')
    if margin < min_margin:
        reasons.append('insufficient_positive_margin')
    status = row['negative_review_status']
    if status == 'rejected':
        decision = 'review_rejected'
    elif status == 'uncertain':
        decision = 'review_uncertain'
    elif reasons:
        decision = 'risk_holdout'
    elif status == 'approved':
        decision = 'review_approved'
    elif status == 'pending':
        decision = 'screened_pending'
    else:
        raise ValueError(f'Invalid review status: {status}')
    return {**row, 'crossencoder_positive_min_logit': positive_score,
            'crossencoder_candidate_logit': candidate_score,
            'crossencoder_margin': margin, 'shared_issue_identifiers': common,
            'semantic_screen_reasons': reasons, 'semantic_screen_status': decision,
            'semantic_screen_pass': not reasons}


def validate_semantic_review(original, reviewed, pairs, evidence):
    """검토 전후 후보의 내용 및 정답 매핑이 일치하는지 확인한다."""
    key = lambda r: (r['query_id'], r['chunk_id'])
    source = {key(r): r for r in original}
    updated = {key(r): r for r in reviewed}
    if len(source) != len(original) or len(updated) != len(reviewed) or source.keys() != updated.keys():
        raise ValueError('Review candidate key mismatch')
    queries = {r['query_id']: r for r in evidence}
    eligible, _ = mining_queries(pairs, evidence)
    eligible_ids = {r['query_id'] for r in eligible}
    grouped = defaultdict(list)
    for row in reviewed:
        base = source[key(row)]
        if any(row.get(k) != v for k, v in base.items() if not k.startswith('negative_review_')):
            raise ValueError(f'Review content mismatch: {key(row)}')
        qid = row['query_id']
        q = queries[qid]
        if qid not in eligible_ids or row['anchor'] != q['question'] or row['answer'] != q['answer'] or set(row['positive_chunk_ids']) != set(q['positive_chunk_ids']):
            raise ValueError(f'Review evidence mismatch: {qid}')
        if row['negative_review_status'] not in {'pending', 'approved', 'rejected', 'uncertain'}:
            raise ValueError(f'Invalid review status: {key(row)}')
        grouped[qid].append(row)
    return grouped


def semantic_filter(limit=None, batch_size=8, threads=1, audit_size=30, seed=42,
                    max_logit=0.0, min_margin=3.0):
    """CrossEncoder로 후보의 관련성을 측정하고 검토 대상 및 위험 후보를 저장한다."""
    clean = DATA_DIR / 'clean'
    original = read_jsonl(clean / 'train_hard_review.jsonl')
    reviewed = read_jsonl(clean / 'train_hard_review_partial.jsonl')
    pairs = read_jsonl(clean / 'train_positive_pairs.jsonl')
    evidence = read_jsonl(clean / 'train_evidence.jsonl')
    grouped = validate_semantic_review(original, reviewed, pairs, evidence)
    if not grouped:
        raise ValueError('Empty review candidates')
    positives = defaultdict(list)
    for pair in pairs:
        positives[pair['query_id']].append(pair['positive'])
    qids = list(grouped)[:limit]
    # 모델 추론 전에 스레드 제한을 설정한다.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(threads)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    import numpy as np
    from sentence_transformers import CrossEncoder
    device = ('cuda' if torch.cuda.is_available() else
              'mps' if torch.backends.mps.is_available() else 'cpu')
    model_path = DATA_DIR.parent.parent / 'models' / 'ms-marco-MiniLM-L6-v2'
    if not model_path.is_dir():
        raise FileNotFoundError(f'Local CrossEncoder not found: {model_path}')
    print('Loading CrossEncoder:', model_path, flush=True)
    model = CrossEncoder(str(model_path), device=device, max_length=512, local_files_only=True)
    print('Device:', device, flush=True)
    print('Questions:', len(qids), flush=True)
    print('Candidate Max Logit:', max_logit, flush=True)
    print('Minimum Positive Margin:', min_margin, flush=True)
    output = []
    for index, qid in enumerate(qids, 1):
        rows = grouped[qid]
        question = rows[0]['anchor']
        texts = positives[qid] + [r['text'] for r in rows]
        n_positive = len(positives[qid])
        if n_positive == 0:
            raise ValueError(f'Missing positive: {qid}')
        # 활성화 함수를 적용하지 않아 모든 점수를 동일한 Logit 척도로 비교한다.
        with torch.inference_mode():
            scores = np.asarray(model.predict(
                [(question, text) for text in texts],
                batch_size=batch_size, activation_fn=torch.nn.Identity(),
                show_progress_bar=False, convert_to_numpy=True,
            )).reshape(-1)
        if len(scores) != len(texts) or not np.isfinite(scores).all():
            raise ValueError(f'Invalid CrossEncoder scores: {qid}')
        # 정답 청크가 여러 개라면 가장 낮은 정답 점수를 기준으로 보수적으로 검사한다.
        positive_score = float(scores[:n_positive].min())
        output.extend(semantic_decision(row, positive_score, float(score), max_logit, min_margin)
                      for row, score in zip(rows, scores[n_positive:]))
        if index == 1 or index % 10 == 0 or index == len(qids):
            print(f'Scored: {index}/{len(qids)}', flush=True)
    pending = [r for r in output if r['semantic_screen_status'] == 'screened_pending']
    audit = random.Random(seed).sample(pending, min(audit_size, len(pending)))
    status_counts = Counter(r['semantic_screen_status'] for r in output)
    label_counts = Counter((r['negative_review_status'], r['semantic_screen_pass']) for r in output)
    output_dir = DATA_DIR / 'smoke' if limit is not None else clean
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (('train_hard_semantic', output), ('train_hard_semantic_audit', audit)):
        path = output_dir / f'{name}.jsonl'
        temporary = path.with_suffix('.jsonl.tmp')
        try:
            write_jsonl(temporary, rows)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        print('Saved:', path)
    print('\n[Hard Negative Semantic Screening]')
    print('Questions:', len(qids))
    print('Input Candidates:', len(output))
    print('Screening Status:', dict(status_counts))
    print('Risk Reasons:', dict(Counter(reason for row in output for reason in row['semantic_screen_reasons'])))
    for label in ('approved', 'rejected', 'uncertain'):
        print(f'Existing {label} (rule pass / total):', label_counts[label, True], '/', label_counts[label, True] + label_counts[label, False])
    print('Questions with Screened or Approved Candidates:', len({r['query_id'] for r in output if r['semantic_screen_status'] in {'screened_pending', 'review_approved'}}))
    print('Audit Samples:', len(audit))
    print('New Semantic Approvals: 0')


def matched_triplets(pairs, evidence, val_evidence, scored, reviewed, random_rows,
                     mined, corpus, *, seed=42, limit=None, negatives_per_positive=3):
    """승인된 검색 후보와 무작위 후보를 동일한 질문 및 정답 청크에 대응시킨다."""
    grouped = validate_semantic_review(scored, reviewed, pairs, evidence)
    source = {(r['query_id'], r['chunk_id']): r for r in scored}
    for r in reviewed:
        old = source[r['query_id'], r['chunk_id']]
        if old['negative_review_status'] != 'pending' and old['negative_review_status'] != r['negative_review_status']:
            raise ValueError('Existing review label changed')
    _, by_id, _, _ = corpus
    qs = {r['query_id']: r for r in evidence}
    val_ids = {r['query_id'] for r in val_evidence}
    pair_map = {(p['query_id'], p['chunk_id']): p for p in pairs}
    val_exclusions = reference_exclusions(val_evidence, corpus)
    retrieved = {}
    for r in mined:
        qid = r['query_id']
        if qid in retrieved or qid not in qs or r['anchor'] != qs[qid]['question']:
            raise ValueError(f'Invalid mined query: {qid}')
        retrieved[qid] = {by_id[c['chunk_id']]['text_key'] for c in r['candidates']}
    random_by_pair = defaultdict(list)
    seen_random = set()
    for r in random_rows:
        key = (r['query_id'], r['positive_chunk_id'])
        triple = (*key, r['negative_chunk_id'])
        if triple in seen_random or key not in pair_map or r['negative_type'] != 'random':
            raise ValueError(f'Invalid random triplet: {triple}')
        seen_random.add(triple)
        random_by_pair[key].append(r)
    rng = random.Random(seed)
    hard, random_control = [], []
    counts = Counter()
    held_out = {'TRAIN_Q049', 'DEV_Q243'}
    eligible = [qid for qid, rows in grouped.items() if qid not in held_out and
                any(r['negative_review_status'] == 'approved' for r in rows)]
    for qid in eligible[:limit]:
        q = qs[qid]
        if qid in val_ids or qid not in retrieved:
            raise ValueError(f'Invalid training query: {qid}')
        files, docs, ids, hashes = reference_exclusions([q], corpus)
        vf, vd, vi, vh = val_exclusions
        answer = normalize_text(q['answer']).casefold()
        if not answer:
            raise ValueError(f'Empty answer: {qid}')

        def allowed(c):
            name, doc, cid, h = filename_key(c['filename']), c['document_id'], c['chunk_id'], c['text_key']
            return (name not in files | vf and doc not in docs | vd and
                    cid not in ids | vi and h not in hashes | vh and
                    answer not in normalize_text(c['text']).casefold())

        approved = sorted((r for r in grouped[qid] if r['negative_review_status'] == 'approved'),
                          key=lambda r: (r['filtered_rank'], r['chunk_id']))
        used_hard, used_random = set(), set()
        for r in approved:
            c = by_id[r['chunk_id']]
            if any(r[k] != c[k] for k in ('row_id', 'filename', 'document_id', 'text')) or not allowed(c):
                raise ValueError(f'Invalid approved candidate: {qid}/{c["chunk_id"]}')
            if not r.get('negative_review_note', '').strip():
                raise ValueError(f'Missing review note: {qid}/{c["chunk_id"]}')
        hard_hashes = {by_id[r['chunk_id']]['text_key'] for r in approved}
        # 여러 정답 청크가 있더라도 후보를 질문 내에서 한 번만 사용한다.
        for cid in q['positive_chunk_ids']:
            key = (qid, cid)
            p = pair_map[key]
            pos = by_id[cid]
            if p['positive'] != pos['text'] or any(p[k] != pos[k] for k in ('row_id', 'filename', 'document_id')):
                raise ValueError(f'Invalid positive: {key}')
            pool = []
            for r in random_by_pair[key]:
                c = by_id[r['negative_chunk_id']]
                if (r['anchor'], r['answer'], r['positive']) != (q['question'], q['answer'], pos['text']) or any(
                    r['negative_' + k] != c[k] for k in ('chunk_id', 'row_id', 'document_id', 'filename')) or r['negative'] != c['text']:
                    raise ValueError(f'Random triplet content mismatch: {key}')
                if allowed(c) and c['text_key'] not in hard_hashes | retrieved[qid] | used_random:
                    pool.append(r)
            pool.sort(key=lambda r: r['negative_chunk_id'])
            rng.shuffle(pool)
            n = 0
            for r in approved:
                if n >= negatives_per_positive:
                    break
                c = by_id[r['chunk_id']]
                if c['text_key'] in used_hard:
                    continue
                while pool and by_id[pool[-1]['negative_chunk_id']]['text_key'] in used_random:
                    pool.pop()
                if not pool:
                    counts['insufficient_random_control'] += 1
                    break
                control = pool.pop()
                match_id = f'{qid}:{cid}:{n + 1}'
                hard.append({
                    'match_id': match_id, 'query_id': qid, 'anchor': q['question'], 'answer': q['answer'],
                    'positive': pos['text'], 'negative': c['text'],
                    'positive_chunk_id': cid, 'positive_document_id': pos['document_id'],
                    'positive_filename': pos['filename'], 'positive_row_id': pos['row_id'],
                    'negative_chunk_id': c['chunk_id'], 'negative_document_id': c['document_id'],
                    'negative_filename': c['filename'], 'negative_row_id': c['row_id'],
                    'positive_match_type': p['match_type'], 'negative_type': 'hard',
                    'negative_review_status': 'approved', 'negative_review_note': r['negative_review_note'],
                    'negative_review_method': 'llm_semantic_review', 'sampling_seed': seed,
                    'rrf_score': r['rrf_score'], 'filtered_rank': r['filtered_rank'],
                    'crossencoder_candidate_logit': r['crossencoder_candidate_logit'],
                    'crossencoder_margin': r['crossencoder_margin'],
                })
                # 무작위 후보의 의미 검토 상태는 별도 검토 파일에서 확정한다.
                random_control.append({**control, 'match_id': match_id, 'negative_review_status': 'pending',
                                       'negative_review_note': '', 'negative_review_method': 'pending'})
                used_hard.add(c['text_key'])
                used_random.add(by_id[control['negative_chunk_id']]['text_key'])
                n += 1
        counts['unused_approved'] += len(approved) - len(used_hard)
    fields = ('match_id', 'query_id', 'anchor', 'answer', 'positive_chunk_id', 'positive')
    if not hard or len(hard) != len(random_control) or any(
            any(h[k] != r[k] for k in fields) for h, r in zip(hard, random_control)):
        raise ValueError('Empty or mismatched comparison dataset')
    return hard, random_control, counts


def build_hard_triplets(limit=None, seed=42, negatives_per_positive=3):
    """승인된 Hard Negative와 대응되는 Random Negative 비교 데이터를 저장한다."""
    clean = DATA_DIR / 'clean'
    print('Loading corpus...', flush=True)
    corpus = load_corpus(CHUNKS_PATH)
    hard, control, counts = matched_triplets(
        *[read_jsonl(clean / f'{name}.jsonl') for name in (
            'train_positive_pairs', 'train_evidence', 'val_evidence', 'train_hard_semantic',
            'train_hard_semantic_reviewed', 'train_random_triplets', 'train_hard_candidates')],
        corpus, seed=seed, limit=limit, negatives_per_positive=negatives_per_positive)
    output = DATA_DIR / 'smoke' if limit is not None else clean
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (('train_hard_triplets', hard), ('train_random_matched_triplets', control),
                       ('train_random_matched_review', control)):
        path = output / f'{name}.jsonl'
        tmp = path.with_suffix('.jsonl.tmp')
        try:
            write_jsonl(tmp, rows)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        print('Saved:', path)
    print('\n[Matched Hard/Random Triplets]')
    print('Questions:', len({r['query_id'] for r in hard}))
    print('Positive Pairs:', len({(r['query_id'], r['positive_chunk_id']) for r in hard}))
    print('Hard Triplets:', len(hard))
    print('Random Matched Triplets:', len(control))
    print('Unmatched / Unused:', dict(counts))
    print('Random Review Pending:', len(control))
    print('Held-out Questions: TRAIN_Q049, DEV_Q243')


def main():
    """무작위 Triplet 생성, 검색 기반 후보 추출 또는 후보 필터링을 실행한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('random', 'hard-candidates', 'hard-filter', 'hard-semantic', 'hard-triplets'), default='random')
    parser.add_argument('--semantic-batch-size', type=int, default=8)
    parser.add_argument('--max-negative-logit', type=float, default=0.0)
    parser.add_argument('--min-positive-margin', type=float, default=3.0)
    parser.add_argument('--review-k', type=int, default=10)
    parser.add_argument('--top-k', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--split', choices=('train', 'val', 'all'), default='all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--negatives-per-positive', type=int, default=3)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--audit-size', type=int, default=20)
    args = parser.parse_args()
    if args.negatives_per_positive < 1 or args.audit_size < 0 or (args.limit is not None and args.limit < 1):
        parser.error('Invalid sampling size')
    if args.mode == 'hard-triplets':
        if args.split != 'train':
            parser.error('Hard triplets require --split train')
        build_hard_triplets(args.limit, args.seed, args.negatives_per_positive)
        return
    if args.mode == 'hard-semantic':
        if (args.split != 'train' or args.semantic_batch_size < 1 or args.threads < 1 or
                not math.isfinite(args.max_negative_logit) or not math.isfinite(args.min_positive_margin) or args.min_positive_margin < 0):
            parser.error('Invalid semantic screening settings')
        semantic_filter(args.limit, args.semantic_batch_size, args.threads, args.audit_size, args.seed,
                        args.max_negative_logit, args.min_positive_margin)
        return
    if args.mode == 'hard-filter':
        if args.split != 'train' or args.review_k < 1:
            parser.error('Hard filtering requires --split train and --review-k >= 1')
        filter_hard_candidates(args.limit, args.review_k, args.audit_size, args.seed)
        return
    if args.mode == 'hard-candidates':
        if args.split != 'train':
            parser.error('Hard candidate mining requires --split train')
        if args.top_k < 1 or args.batch_size < 1 or args.threads < 1:
            parser.error('Invalid retrieval size')
        # 장시간 반환되지 않는 호출의 Python 스택을 출력하고 종료 시 진단을 해제한다.
        faulthandler.dump_traceback_later(60, repeat=True)
        try:
            mine_candidates(args.limit, args.top_k, args.batch_size, args.threads)
        finally:
            faulthandler.cancel_dump_traceback_later()
        return
    corpus = load_corpus(CHUNKS_PATH)
    print('Corpus Chunks:', len(corpus[0]))
    output_dir = DATA_DIR / 'smoke' if args.limit is not None else DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = ('train', 'val') if args.split == 'all' else (args.split,)
    for split in splits:
        pairs = read_jsonl(DATA_DIR / f'{split}_positive_pairs.jsonl')
        evidence = read_jsonl(DATA_DIR / f'{split}_evidence.jsonl')
        triplets, rejections = sample_triplets(pairs, evidence, corpus, seed=args.seed,
                                             negatives_per_positive=args.negatives_per_positive,
                                             limit=args.limit)
        audit = random.Random(args.seed).sample(triplets, min(args.audit_size, len(triplets)))
        path = output_dir / f'{split}_random_triplets.jsonl'
        audit_path = output_dir / f'{split}_random_negative_audit.jsonl'
        write_jsonl(path, triplets)
        write_jsonl(audit_path, audit)
        print(f'\n[{split} Random Negative Sampling]')
        print('Seed:', args.seed)
        print('Positive Pairs:', len(triplets) // args.negatives_per_positive)
        print('Unique Questions:', len({t['query_id'] for t in triplets}))
        print('Negatives per Positive:', args.negatives_per_positive)
        print('Triplets:', len(triplets))
        print('Rejected Candidates:', sum(rejections.values()), dict(rejections))
        print('Audit Samples:', len(audit))
        print('Saved:', path)
        print('Audit:', audit_path)


if __name__ == '__main__':
    main()
