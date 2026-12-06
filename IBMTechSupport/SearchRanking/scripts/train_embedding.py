"""검증된 Triplet과 Positive Pair로 BGE 임베딩 모델을 학습한다."""

import argparse
import gc
import hashlib
import json
import math
import os
import random
import tempfile
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets' / 'clean'
BASE_MODEL = ROOT.parent / 'models' / 'bge-small-en-v1.5'
HELD_OUT = {'TRAIN_Q049', 'DEV_Q243'}
REVIEW_FIELDS = {'negative_review_status', 'negative_review_note', 'negative_review_method'}
MATCH_FIELDS = ('match_id', 'query_id', 'anchor', 'answer', 'positive', 'positive_chunk_id',
                'positive_document_id', 'positive_filename', 'positive_row_id', 'positive_match_type')


def require(condition, message):
    """데이터 또는 학습 상태가 조건을 만족하지 않으면 실행을 중단한다."""
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    """JSONL 레코드를 읽고 비어 있는 파일을 거부한다."""
    with path.open(encoding='utf-8') as file:
        rows = [json.loads(line) for line in file if line.strip()]
    require(rows and all(isinstance(r, dict) for r in rows), f'Invalid JSONL: {path}')
    return rows


def index_rows(rows, fields):
    """복합 키를 기준으로 레코드를 인덱싱하고 중복을 검사한다."""
    result = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        require(key not in result, f'Duplicate key: {key}')
        result[key] = row
    return result


def text_key(value):
    """유니코드, 대소문자 및 공백 차이를 정규화한다."""
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def filename_key(value):
    """경로의 마지막 파일명만 비교한다."""
    return value.replace('\\', '/').rsplit('/', 1)[-1].casefold()


def validate_data(hard, random_raw, random_reviewed, semantic, positives, train, val):
    """매칭 관계, 승인 상태, 근거 원문 및 검증 분할과의 중복을 검사한다."""
    hmap = index_rows(hard, ('match_id',))
    rmap = index_rows(random_raw, ('match_id',))
    reviewed = index_rows(random_reviewed, ('match_id',))
    sources = index_rows(semantic, ('query_id', 'chunk_id'))
    pmap = index_rows(positives, ('query_id', 'chunk_id'))
    tmap = index_rows(train, ('query_id',))
    vmap = index_rows(val, ('query_id',))
    require(hmap.keys() == rmap.keys() == reviewed.keys(), 'Match ID sets differ')
    require(not (tmap.keys() & vmap.keys()), 'Train/validation query IDs overlap')
    val_questions = {text_key(r['question']) for r in val}
    val_docs = {d for r in val for d in r['reference_document_ids']}
    val_files = {filename_key(f) for r in val for f in r['reference_filenames']}
    val_chunks = {c for r in val for field in ('positive_chunk_ids', 'multi_chunk_ids', 'partial_chunk_ids') for c in r[field]}
    seen_hard, seen_random = set(), set()
    ordered_hard, ordered_random = [], []
    for key in sorted(hmap):
        h, raw, r = hmap[key], rmap[key], reviewed[key]
        require({k: v for k, v in raw.items() if k not in REVIEW_FIELDS} ==
                {k: v for k, v in r.items() if k not in REVIEW_FIELDS}, f'Random review changed source data: {key}')
        require(all(h[k] == r[k] for k in MATCH_FIELDS), f'Anchor/positive mismatch: {key}')
        qid = h['query_id']
        require(qid not in HELD_OUT and (qid,) in tmap and (qid,) not in vmap, f'Ineligible query: {qid}')
        q = tmap[qid,]
        p = pmap[qid, h['positive_chunk_id']]
        require(h['anchor'] == q['question'] and h['answer'] == q['answer'] and
                text_key(h['anchor']) not in val_questions, f'Query mismatch or overlap: {qid}')
        require(h['positive_chunk_id'] in q['positive_chunk_ids'], f'Unapproved positive: {key}')
        require(all(h[a] == p[b] for a, b in (
            ('anchor', 'anchor'), ('answer', 'answer'), ('positive', 'positive'),
            ('positive_document_id', 'document_id'), ('positive_filename', 'filename'),
            ('positive_row_id', 'row_id'), ('positive_match_type', 'match_type'))), f'Positive source mismatch: {key}')
        require(h['negative_type'] == 'hard' and r['negative_type'] == 'random', f'Wrong negative type: {key}')
        source = sources[qid, h['negative_chunk_id']]
        require(source['negative_review_status'] == 'approved' and
                all(h[a] == source[b] for a, b in (
                    ('anchor', 'anchor'), ('answer', 'answer'), ('negative', 'text'),
                    ('negative_document_id', 'document_id'), ('negative_filename', 'filename'),
                    ('negative_row_id', 'row_id'))), f'Hard review source mismatch: {key}')
        require(h['positive_chunk_id'] in source['positive_chunk_ids'], f'Hard review positive mismatch: {key}')
        qdocs = set(q['reference_document_ids'])
        qfiles = {filename_key(f) for f in q['reference_filenames']}
        qchunks = {c for field in ('positive_chunk_ids', 'multi_chunk_ids', 'partial_chunk_ids') for c in q[field]}
        for row, seen in ((h, seen_hard), (r, seen_random)):
            require(row['negative_review_status'] == 'approved' and row.get('negative_review_note', '').strip(),
                    f'Negative not approved: {key}')
            for field in ('anchor', 'answer', 'positive', 'negative'):
                require(isinstance(row[field], str) and row[field].strip(), f'Empty {field}: {key}')
            for prefix in ('positive_', 'negative_'):
                require(row[prefix + 'document_id'] not in val_docs and
                        filename_key(row[prefix + 'filename']) not in val_files and
                        row[prefix + 'chunk_id'] not in val_chunks, f'Validation evidence overlap: {key}')
            require(row['negative_document_id'] not in qdocs and
                    filename_key(row['negative_filename']) not in qfiles and
                    row['negative_chunk_id'] not in qchunks and
                    row['negative_document_id'] != row['positive_document_id'] and
                    text_key(row['answer']) not in text_key(row['negative']) and
                    text_key(row['positive']) != text_key(row['negative']), f'Invalid negative: {key}')
            nk = (qid, row['negative_chunk_id'])
            require(nk not in seen, f'Duplicate negative: {nk}')
            seen.add(nk)
        require(h['negative_chunk_id'] != r['negative_chunk_id'] and
                text_key(h['negative']) != text_key(r['negative']), f'Identical negative: {key}')
        ordered_hard.append(h)
        ordered_random.append(r)
    require(not (seen_hard & seen_random), 'Hard/random negative sets overlap within query')
    return {'hard': ordered_hard, 'random': ordered_random}


def load_data():
    """검토 원본과 학습용 Triplet을 함께 읽어 검증한다."""
    names = ('train_hard_triplets', 'train_random_matched_triplets', 'train_random_matched_reviewed',
             'train_hard_semantic_reviewed', 'train_positive_pairs', 'train_evidence', 'val_evidence')
    paths = [DATA / (name + '.jsonl') for name in names]
    datasets = validate_data(*(read_jsonl(p) for p in paths))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    hard = datasets['hard']
    print('[Matched Triplet Validation]')
    print('Questions:', len({r['query_id'] for r in hard}))
    print('Positive Pairs:', len({(r['query_id'], r['positive_chunk_id']) for r in hard}))
    print('Hard Triplets:', len(hard))
    print('Random Triplets:', len(datasets['random']))
    print('Match IDs / Reviews / Validation Overlap: OK', flush=True)
    return datasets, hashes


def triplet_loss(anchor, positive, negative, margin):
    """L2 정규화한 임베딩의 Cosine 유사도 차이에 hinge loss를 적용한다."""
    import torch
    from torch.nn import functional as F
    a, p, n = (F.normalize(x.float(), p=2, dim=-1) for x in (anchor, positive, negative))
    sp, sn = (a * p).sum(-1), (a * n).sum(-1)
    losses = torch.relu(sn - sp + margin)
    return losses.mean(), sp, sn, losses


def encode_train(model, texts, device):
    """텍스트를 전처리하고 미분 가능한 임베딩을 계산한다."""
    import torch
    preprocess = getattr(model, 'preprocess', None)
    features = preprocess(texts) if callable(preprocess) else model.tokenize(texts)
    # 텐서만 연산 장치로 이동하고 입력 메타데이터는 보존한다.
    features = {k: v.to(device) if torch.is_tensor(v) else v for k, v in features.items()}
    return model(features)['sentence_embedding']


def forward_triplets(model, rows, device, margin):
    """공유 Bi-Encoder에 세 입력을 전달해 Triplet Loss를 계산한다."""
    a, p, n = (encode_train(model, [r[k] for r in rows], device)
               for k in ('anchor', 'positive', 'negative'))
    return triplet_loss(a, p, n, margin)


def token_stats(model, rows, max_length, fields=('anchor', 'positive', 'negative')):
    """특수 토큰을 포함한 원래 입력 길이와 잘림 대상 수를 집계한다."""
    result = {}
    for field in fields:
        lengths = []
        for start in range(0, len(rows), 16):
            batch = [r[field] for r in rows[start:start + 16]]
            ids = model.tokenizer(batch, add_special_tokens=True, padding=False,
                                  truncation=False, verbose=False)['input_ids']
            lengths.extend(map(len, ids))
        result[field] = {'count': len(lengths), 'max_tokens': max(lengths),
                         'over_max_length': sum(n > max_length for n in lengths)}
    return result


def smoke_train(datasets, hashes, args):
    """소규모 Hard Triplet에서 역전파, 가중치 변경, 저장 및 재로드를 검산한다."""
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('OMP_NUM_THREADS', str(args.threads))
    import torch
    torch.set_num_threads(args.threads)
    from sentence_transformers import SentenceTransformer
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'mps':
        require(torch.backends.mps.is_available(), 'MPS is not available')
    require(BASE_MODEL.is_dir(), f'Model directory missing: {BASE_MODEL}')
    target = ROOT / 'models' / 'smoke' / 'bge_hard_smoke'
    report_path = ROOT / 'results' / 'embedding_smoke.json'
    require(not target.exists(), f'Smoke checkpoint already exists: {target}. Preserve or move it before repeating.')
    print('Loading BGE:', BASE_MODEL, flush=True)
    model = SentenceTransformer(str(BASE_MODEL), device=args.device, local_files_only=True)
    get_dimension = getattr(model, 'get_embedding_dimension', None)
    dimension = get_dimension() if callable(get_dimension) else model.get_sentence_embedding_dimension()
    require(dimension == 384, 'Unexpected embedding dimension')
    require(args.max_length <= model.max_seq_length, 'Requested length exceeds base model limit')
    model.max_seq_length = args.max_length
    stats = {name: token_stats(model, rows, args.max_length) for name, rows in datasets.items()}
    print('Token Length Audit:', json.dumps(stats), flush=True)
    rows = list(datasets['hard'])
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.limit]
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    logs = []
    changed = False
    start = time.perf_counter()
    print('Device:', args.device, '| Smoke Triplets:', len(rows), flush=True)
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset + args.batch_size]
        optimizer.zero_grad(set_to_none=True)
        loss, sp, sn, individual = forward_triplets(model, batch, args.device, args.margin)
        require(torch.isfinite(loss).item(), 'Non-finite loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        grad = float(norm.detach().cpu())
        active = int((individual > 0).sum().item())
        updated = False
        if grad > 0:
            tracked = next(p for p in model.parameters() if p.grad is not None and torch.count_nonzero(p.grad).item())
            before = tracked.detach().clone()
            optimizer.step()
            updated = not torch.equal(before, tracked.detach())
            changed |= updated
            del before, tracked
        logs.append({'step': len(logs) + 1, 'match_ids': [r['match_id'] for r in batch],
                     'loss': float(loss.detach().cpu()), 'positive_cosine': sp.detach().cpu().tolist(),
                     'negative_cosine': sn.detach().cpu().tolist(), 'active_triplets': active,
                     'gradient_norm': grad, 'parameter_changed': updated})
        print(f"Step {len(logs)} | Loss: {logs[-1]['loss']:.6f} | Grad: {grad:.6f} | Updated: {updated}", flush=True)
        del loss, sp, sn, individual, norm
    require(changed, 'No parameter update observed; inspect active triplets and margin before proceeding')
    probe = [rows[0]['anchor'], rows[0]['positive']]
    model.eval()
    expected = model.encode(probe, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    require(expected.shape == (2, 384) and bool(torch.isfinite(torch.as_tensor(expected)).all()), 'Invalid checkpoint probe')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.bge_smoke_') as tmp:
        checkpoint = Path(tmp) / 'checkpoint'
        model.save(str(checkpoint))
        del optimizer, model
        gc.collect()
        if args.device == 'mps':
            torch.mps.empty_cache()
        restored = SentenceTransformer(str(checkpoint), device=args.device, local_files_only=True)
        actual = restored.encode(probe, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        require(restored.max_seq_length == args.max_length, 'Checkpoint sequence length mismatch')
        require(torch.allclose(torch.as_tensor(expected), torch.as_tensor(actual), rtol=1e-4, atol=1e-5),
                'Checkpoint inference mismatch')
        max_diff = float(abs(expected - actual).max())
        del restored
        checkpoint.rename(target)
    report = {'model': str(BASE_MODEL), 'checkpoint': str(target), 'device': args.device,
              'settings': {'seed': args.seed, 'lr': args.lr, 'margin': args.margin, 'batch_size': args.batch_size,
                           'max_length': args.max_length, 'threads': args.threads, 'weight_decay': 0.01,
                           'gradient_clip_norm': 1.0, 'query_prefix': ''},
              'data_sha256': hashes, 'token_lengths': stats, 'steps': logs,
              'parameter_update_verified': changed, 'reload_max_abs_diff': max_diff,
              'seconds': time.perf_counter() - start, 'torch_version': str(torch.__version__)}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_report = report_path.with_suffix('.json.tmp')
    tmp_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp_report.replace(report_path)
    print('Parameter Update: OK')
    print('Checkpoint Reload: OK | Max Abs Diff:', max_diff)
    print('Saved:', target)
    print('Report:', report_path)


def train_arm(rows, order, args, target, name):
    """독립적인 초기 모델에서 지정된 배치 순서로 전체 Triplet을 학습한다."""
    import torch
    from sentence_transformers import SentenceTransformer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'mps':
        torch.mps.manual_seed(args.seed)
    model = SentenceTransformer(str(BASE_MODEL), device=args.device, local_files_only=True)
    get_dimension = getattr(model, 'get_embedding_dimension', None)
    dimension = get_dimension() if callable(get_dimension) else model.get_sentence_embedding_dimension()
    require(dimension == 384, 'Unexpected embedding dimension')
    require(args.max_length <= model.max_seq_length, 'Requested length exceeds base model limit')
    model.max_seq_length = args.max_length
    stats = token_stats(model, rows, args.max_length)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    logs, epochs = [], []
    changed = False
    started = time.perf_counter()
    print(f'\n[Training: {name}] Device: {args.device} | Triplets: {len(rows)}', flush=True)
    for epoch, indices in enumerate(order, 1):
        model.train()
        total_loss = total_sp = total_sn = 0.0
        total_active = total_count = updates = 0
        for offset in range(0, len(indices), args.batch_size):
            batch = [rows[i] for i in indices[offset:offset + args.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            loss, sp, sn, individual = forward_triplets(model, batch, args.device, args.margin)
            require(torch.isfinite(loss).item(), 'Non-finite loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            grad = float(norm.detach().cpu())
            active = int((individual > 0).sum().item())
            # 비교 조건을 일치시키기 위해 두 모델 모두 배치마다 AdamW를 수행한다.
            if not changed and grad > 0:
                tracked = next(p for p in model.parameters() if p.grad is not None and torch.count_nonzero(p.grad).item())
                before = tracked.detach().clone()
                optimizer.step()
                changed = not torch.equal(before, tracked.detach())
                del before, tracked
            else:
                optimizer.step()
            updates += int(grad > 0)
            count = len(batch)
            value = float(loss.detach().cpu())
            positive = float(sp.detach().sum().cpu())
            negative = float(sn.detach().sum().cpu())
            total_loss += value * count
            total_sp += positive
            total_sn += negative
            total_active += active
            total_count += count
            logs.append({'epoch': epoch, 'step': len(logs) + 1,
                         'match_ids': [r['match_id'] for r in batch], 'loss': value,
                         'positive_cosine_mean': positive / count, 'negative_cosine_mean': negative / count,
                         'active_triplets': active, 'gradient_norm': grad})
            if (len(logs) % 10 == 0 or offset + count == len(indices)):
                print(f'{name} | Epoch {epoch}/{len(order)} | Step {len(logs)} | Loss: {value:.6f}', flush=True)
            del loss, sp, sn, individual, norm
        summary = {'epoch': epoch, 'triplets': total_count, 'loss': total_loss / total_count,
                   'positive_cosine_mean': total_sp / total_count, 'negative_cosine_mean': total_sn / total_count,
                   'active_triplets': total_active, 'nonzero_gradient_steps': updates}
        epochs.append(summary)
        print(f"{name} | Epoch {epoch} | Mean Loss: {summary['loss']:.6f} | Active: {total_active}/{total_count}", flush=True)
    require(changed, f'No parameter update observed: {name}')
    model.eval()
    probe = [rows[0]['anchor'], rows[0]['positive']]
    expected = model.encode(probe, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    require(expected.shape == (2, 384) and bool(torch.isfinite(torch.as_tensor(expected)).all()), 'Invalid checkpoint probe')
    model.save(str(target))
    del model, optimizer
    gc.collect()
    if args.device == 'mps':
        torch.mps.empty_cache()
    restored = SentenceTransformer(str(target), device=args.device, local_files_only=True)
    actual = restored.encode(probe, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    require(restored.max_seq_length == args.max_length, 'Checkpoint sequence length mismatch')
    require(torch.allclose(torch.as_tensor(expected), torch.as_tensor(actual), rtol=1e-4, atol=1e-5), 'Checkpoint inference mismatch')
    max_diff = float(abs(expected - actual).max())
    del restored
    gc.collect()
    if args.device == 'mps':
        torch.mps.empty_cache()
    return {'token_lengths': stats, 'epochs': epochs, 'steps': logs,
            'parameter_update_verified': changed, 'reload_max_abs_diff': max_diff,
            'seconds': time.perf_counter() - started}


def train_matched(datasets, hashes, args):
    """동일한 초기 가중치와 배치 순서에서 두 Negative 유형을 독립적으로 학습한다."""
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('OMP_NUM_THREADS', str(args.threads))
    import torch
    torch.set_num_threads(args.threads)
    if args.device == 'mps':
        require(torch.backends.mps.is_available(), 'MPS is not available')
    require(BASE_MODEL.is_dir(), f'Model directory missing: {BASE_MODEL}')
    require([r['match_id'] for r in datasets['hard']] == [r['match_id'] for r in datasets['random']], 'Match order differs')
    target = ROOT / 'models' / 'bge_matched_triplet'
    report_path = ROOT / 'results' / 'embedding_matched_training.json'
    require(not target.exists() and not report_path.exists(), 'Training output already exists; preserve or move it before repeating')
    rng = random.Random(args.seed)
    order = []
    for _ in range(args.epochs):
        indices = list(range(len(datasets['hard'])))
        rng.shuffle(indices)
        order.append(indices)
    target.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {'base_model': str(BASE_MODEL), 'device': args.device,
              'settings': {'epochs': args.epochs, 'seed': args.seed, 'lr': args.lr, 'margin': args.margin,
                           'batch_size': args.batch_size, 'max_length': args.max_length, 'threads': args.threads,
                           'weight_decay': 0.01, 'gradient_clip_norm': 1.0, 'query_prefix': ''},
              'data_sha256': hashes, 'torch_version': str(torch.__version__),
              'match_order': [[datasets['hard'][i]['match_id'] for i in indices] for indices in order], 'runs': {}}
    # 두 모델의 학습과 재로드 검증이 모두 성공한 경우에만 체크포인트를 공개한다.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.bge_matched_') as tmp:
        checkpoints = Path(tmp) / 'checkpoints'
        checkpoints.mkdir()
        for name in ('random', 'hard'):
            result = train_arm(datasets[name], order, args, checkpoints / name, name)
            result['checkpoint'] = str(target / name)
            report['runs'][name] = result
        checkpoints.rename(target)
    tmp_report = report_path.with_suffix('.json.tmp')
    tmp_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp_report.replace(report_path)
    print('Matched Training: OK')
    print('Saved:', target)
    print('Report:', report_path)


def mnrl_pairs(datasets, evidence):
    """매칭 Triplet에서 고유 Positive Pair와 알려진 정답 근거를 추출한다."""
    queries = index_rows(evidence, ('query_id',))
    pairs = {}
    for row in datasets['hard']:
        key = (row['query_id'], row['positive_chunk_id'])
        fields = {k: row[k] for k in MATCH_FIELDS if k != 'match_id'}
        if key in pairs:
            require(all(pairs[key][k] == v for k, v in fields.items()), f'Inconsistent pair: {key}')
            continue
        q = queries[row['query_id'],]
        fields['known_docs'] = set(q['reference_document_ids']) | {row['positive_document_id']}
        fields['known_files'] = {filename_key(f) for f in q['reference_filenames']} | {filename_key(row['positive_filename'])}
        fields['known_chunks'] = {c for f in ('positive_chunk_ids', 'multi_chunk_ids', 'partial_chunk_ids') for c in q[f]}
        fields['known_chunks'].add(row['positive_chunk_id'])
        pairs[key] = fields
    return [pairs[k] for k in sorted(pairs)]


def mnrl_conflict(a, b):
    """두 질문의 알려진 정답이 서로 Negative가 되는 경우를 검사한다."""
    if (a['query_id'] == b['query_id'] or text_key(a['anchor']) == text_key(b['anchor'])
            or text_key(a['positive']) == text_key(b['positive'])
            or text_key(a['answer']) == text_key(b['answer'])
            or a['known_docs'] & b['known_docs'] or a['known_files'] & b['known_files']
            or a['known_chunks'] & b['known_chunks']):
        return True
    for q, p in ((a, b), (b, a)):
        if (p['positive_document_id'] in q['known_docs']
                or filename_key(p['positive_filename']) in q['known_files']
                or p['positive_chunk_id'] in q['known_chunks']
                or text_key(q['answer']) in text_key(p['positive'])):
            return True
    return False


def mnrl_batches(rows, batch_size, rng):
    """충돌 없는 배치로 모든 쌍을 한 번씩 배치하고 단일 샘플 배치를 방지한다."""
    n = len(rows)
    require(n >= 2 and batch_size >= 2, 'MNRL requires at least two pairs per batch')
    size = min(n, batch_size)
    count, remainder = divmod(n, size)
    sizes = [size] * count + ([remainder] if remainder else [])
    if sizes[-1] == 1:
        require(size >= 3, 'Odd number of pairs requires batch size >= 3')
        sizes[-2] -= 1
        sizes[-1] = 2
    conflicts = {i: set() for i in range(n)}
    for i in range(n):
        for j in range(i):
            if mnrl_conflict(rows[i], rows[j]):
                conflicts[i].add(j)
                conflicts[j].add(i)
    # 무작위 순서를 재시도하며 이미 배치된 쌍과 충돌하는 후보는 건너뛴다.
    for _ in range(1000):
        remaining = list(range(n))
        rng.shuffle(remaining)
        batches = []
        for k in sizes:
            batch = []
            for i in remaining:
                if not (conflicts[i] & set(batch)):
                    batch.append(i)
                    if len(batch) == k:
                        break
            if len(batch) != k:
                break
            batches.append(batch)
            used = set(batch)
            remaining = [i for i in remaining if i not in used]
        if not remaining:
            require(sorted(i for b in batches for i in b) == list(range(n)), 'Invalid MNRL batch coverage')
            require(all(len(b) >= 2 and all(j not in conflicts[i] for i in b for j in b if i != j)
                        for b in batches), 'MNRL batch conflict')
            return batches, sum(map(len, conflicts.values())) // 2
    raise ValueError('Could not construct conflict-free MNRL batches; inspect pair conflicts or change batch size')


def forward_mnrl(model, rows, device, scale):
    """Cosine 유사도 행렬의 대각선을 정답으로 사용하는 단방향 MNRL을 계산한다."""
    import torch
    from torch.nn import functional as F
    q = F.normalize(encode_train(model, [r['anchor'] for r in rows], device).float(), dim=-1)
    p = F.normalize(encode_train(model, [r['positive'] for r in rows], device).float(), dim=-1)
    cosine = q @ p.T
    labels = torch.arange(len(rows), device=cosine.device)
    loss = F.cross_entropy(cosine * scale, labels)
    return loss, cosine


def train_mnrl(datasets, hashes, args):
    """고유 Positive Pair를 사용해 MNRL 학습 및 체크포인트 재로드를 검증한다."""
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('OMP_NUM_THREADS', str(args.threads))
    import torch
    torch.set_num_threads(args.threads)
    from sentence_transformers import SentenceTransformer
    require(BASE_MODEL.is_dir(), f'Model directory missing: {BASE_MODEL}')
    if args.device == 'mps':
        require(torch.backends.mps.is_available(), 'MPS is not available')
        torch.mps.manual_seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = mnrl_pairs(datasets, read_jsonl(DATA / 'train_evidence.jsonl'))
    full_count = len(rows)
    smoke = args.mode == 'mnrl-smoke'
    if smoke:
        rng.shuffle(rows)
        rows = rows[:args.limit]
    epochs = 1 if smoke else args.epochs
    orders = [mnrl_batches(rows, args.batch_size, rng) for _ in range(epochs)]
    conflicts = orders[0][1]
    target = ROOT / 'models' / ('smoke/bge_mnrl_smoke' if smoke else 'bge_mnrl')
    report_path = ROOT / 'results' / ('embedding_mnrl_smoke.json' if smoke else 'embedding_mnrl_training.json')
    require(not target.exists() and not report_path.exists(), 'MNRL output already exists; preserve or move it before repeating')
    print(f'[MNRL Pair Validation] Pairs: {len(rows)}/{full_count} | Conflicting pair combinations: {conflicts}', flush=True)
    print('Known Evidence Conflicts / Batch Coverage: OK', flush=True)
    model = SentenceTransformer(str(BASE_MODEL), device=args.device, local_files_only=True)
    get_dimension = getattr(model, 'get_embedding_dimension', None)
    dimension = get_dimension() if callable(get_dimension) else model.get_sentence_embedding_dimension()
    require(dimension == 384, 'Unexpected embedding dimension')
    require(args.max_length <= model.max_seq_length, 'Requested length exceeds base model limit')
    model.max_seq_length = args.max_length
    stats = token_stats(model, rows, args.max_length, ('anchor', 'positive'))
    require(all(v['over_max_length'] == 0 for v in stats.values()), 'MNRL input truncation detected')
    print('Token Length Audit:', json.dumps(stats), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps, summaries = [], []
    changed = False
    started = time.perf_counter()
    for epoch, (batches, _) in enumerate(orders, 1):
        model.train()
        total_loss = total_correct = total_pairs = 0
        for indices in batches:
            batch = [rows[i] for i in indices]
            n = len(batch)
            optimizer.zero_grad(set_to_none=True)
            loss, cosine = forward_mnrl(model, batch, args.device, args.scale)
            require(torch.isfinite(loss).item() and torch.isfinite(cosine).all().item(), 'Non-finite MNRL output')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            grad = float(norm.detach().cpu())
            if not changed and grad > 0:
                tracked = next(p for p in model.parameters() if p.grad is not None and torch.count_nonzero(p.grad).item())
                before = tracked.detach().clone()
                optimizer.step()
                changed = not torch.equal(before, tracked.detach())
                del before, tracked
            else:
                optimizer.step()
            with torch.no_grad():
                diagonal = cosine.diag()
                correct = int((cosine.argmax(dim=1) == torch.arange(n, device=cosine.device)).sum().item())
                sp = float(diagonal.mean().cpu())
                sn = float(((cosine.sum() - diagonal.sum()) / (n * (n - 1))).cpu())
                value = float(loss.detach().cpu())
            total_loss += value * n
            total_correct += correct
            total_pairs += n
            steps.append({'epoch': epoch, 'step': len(steps) + 1, 'pairs': n,
                          'pair_ids': [[r['query_id'], r['positive_chunk_id']] for r in batch],
                          'in_batch_negatives_per_query': n - 1, 'loss': value,
                          'positive_cosine_mean': sp, 'negative_cosine_mean': sn,
                          'batch_accuracy': correct / n, 'gradient_norm': grad})
            print(f'MNRL | Epoch {epoch}/{epochs} | Step {len(steps)} | Batch: {n} | Loss: {value:.6f} | Grad: {grad:.6f}', flush=True)
            del loss, cosine, norm, diagonal
        summary = {'epoch': epoch, 'pairs': total_pairs, 'loss': total_loss / total_pairs,
                   'in_batch_accuracy': total_correct / total_pairs}
        summaries.append(summary)
        print(f"MNRL | Epoch {epoch} | Mean Loss: {summary['loss']:.6f} | In-batch Accuracy: {summary['in_batch_accuracy']:.4f}", flush=True)
    require(changed, 'No parameter update observed')
    model.eval()
    probe = [rows[0]['anchor'], rows[0]['positive']]
    expected = model.encode(probe, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    require(expected.shape == (2, 384) and torch.isfinite(torch.as_tensor(expected)).all().item(), 'Invalid checkpoint probe')
    target.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.bge_mnrl_') as tmp:
        checkpoint = Path(tmp) / 'checkpoint'
        model.save(str(checkpoint))
        del model, optimizer
        gc.collect()
        if args.device == 'mps':
            torch.mps.empty_cache()
        restored = SentenceTransformer(str(checkpoint), device=args.device, local_files_only=True)
        actual = restored.encode(probe, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        require(restored.max_seq_length == args.max_length, 'Checkpoint sequence length mismatch')
        require(torch.allclose(torch.as_tensor(expected), torch.as_tensor(actual), rtol=1e-4, atol=1e-5), 'Checkpoint inference mismatch')
        max_diff = float(abs(expected - actual).max())
        del restored
        checkpoint.rename(target)
    report = {'base_model': str(BASE_MODEL), 'checkpoint': str(target), 'device': args.device,
              'scope': 'unique matched positive pairs; known conflicts excluded; unlabelled false negatives possible',
              'full_pairs': full_count, 'pairs': len(rows), 'conflicting_pair_combinations': conflicts,
              'settings': {'loss': 'MNRL query-to-document', 'epochs': epochs, 'batch_size': args.batch_size,
                           'scale': args.scale, 'lr': args.lr, 'seed': args.seed, 'max_length': args.max_length,
                           'threads': args.threads, 'weight_decay': 0.01, 'gradient_clip_norm': 1.0, 'query_prefix': ''},
              'data_sha256': hashes, 'torch_version': str(torch.__version__), 'token_lengths': stats,
              'epochs': summaries, 'steps': steps, 'parameter_update_verified': changed,
              'reload_max_abs_diff': max_diff, 'seconds': time.perf_counter() - started}
    tmp_report = report_path.with_suffix('.json.tmp')
    tmp_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp_report.replace(report_path)
    print('Parameter Update: OK')
    print('Checkpoint Reload: OK | Max Abs Diff:', max_diff)
    print('Saved:', target)
    print('Report:', report_path)
    print('MNRL Training: OK')


def main():
    """학습 데이터 검증 및 Triplet 또는 MNRL 학습을 실행한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('validate', 'smoke', 'train', 'mnrl-smoke', 'mnrl'))
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--limit', type=int, default=8, help='Smoke test only')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--margin', type=float, default=0.2)
    parser.add_argument('--scale', type=float, default=20.0)
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 4 if args.mode.startswith('mnrl') else 2
    if not math.isfinite(args.scale) or args.scale <= 0:
        parser.error('Invalid MNRL scale')
    if args.mode.startswith('mnrl') and (args.batch_size < 2 or (args.mode == 'mnrl-smoke' and args.limit < 2)):
        parser.error('MNRL requires at least two pairs per batch')
    if min(args.limit, args.batch_size, args.max_length, args.threads, args.epochs) < 1 or not (
            math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.margin) and 0 < args.margin <= 2):
        parser.error('Invalid training settings')
    datasets, hashes = load_data()
    if args.mode == 'smoke':
        smoke_train(datasets, hashes, args)
    elif args.mode == 'train':
        train_matched(datasets, hashes, args)
    elif args.mode in ('mnrl-smoke', 'mnrl'):
        train_mnrl(datasets, hashes, args)


if __name__ == '__main__':
    main()
