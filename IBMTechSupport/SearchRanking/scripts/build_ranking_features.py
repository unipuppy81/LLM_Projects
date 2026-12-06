"""5-2: 검증된 LambdaMART 학습 행에 추론 시 사용 가능한 특징을 생성한다."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from build_ranking_dataset import require, read_jsonl, index, sha256, write_jsonl
from evaluate_reranker import predict, MODELS, MAX_LENGTH, BATCH_SIZE

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / 'datasets' / 'clean'
RESULTS = ROOT / 'results'
FEATURE_NAMES = (
    'bm25_score', 'bm25_rank', 'dense_score', 'dense_rank',
    'rrf_score', 'hybrid_rank', 'crossencoder_logit',
    'product_match', 'version_match', 'error_code_match',
)
# 명시적 제품명/별칭만 사용한다. 일반 단어인 WAS 등은 제외한다.
PRODUCTS = {
    'mq': r'\b(?:ibm\s+mq|websphere\s+mq|mqseries|mq)\b',
    'db2': r'\b(?:ibm\s+)?db2\b',
    'websphere_application_server': r'\bwebsphere\s+application\s+server\b',
    'websphere': r'\bwebsphere\b',
    'bpm': r'\b(?:business\s+process\s+manager|bpm)\b',
    'odm': r'\b(?:operational\s+decision\s+manager|odm)\b',
    'datapower': r'\bdatapower\b',
    'maximo': r'\bmaximo\b',
    'cognos': r'\bcognos\b',
    'tivoli': r'\btivoli\b',
    'filenet': r'\bfile\s*net\b',
    'infosphere': r'\binfosphere\b',
    'domino': r'\bdomino\b',
    'ibm_i': r'\b(?:ibm\s+i|as/400|iseries)\b',
    'aix': r'\baix\b',
    'z_os': r'\bz/os\b',
    'liberty': r'\b(?:websphere\s+liberty|open\s+liberty|liberty\s+profile)\b',
    'integration_bus': r'\b(?:ibm\s+integration\s+bus|websphere\s+message\s+broker)\b',
    'app_connect': r'\bapp\s+connect\s+enterprise\b',
}
PRODUCT_PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in PRODUCTS.items()}
# 버전 접두사 또는 2개 이상의 점으로 구성된 명시적 버전 후보.
VERSION = re.compile(r'\b(?:version\s*|ver\.?\s*|v\s*)(\d+(?:\.\d+){1,3}(?:\s*FP\s*\d+)?)\b|(?<![\w.])(\d+(?:\.\d+){2,3}(?:\s*FP\s*\d+)?)(?![\w.])', re.I)
ERROR = re.compile(r'\b(?:CVE-\d{4}-\d{4,}|(?:IV|IT|PI|PH|IJ|JR|PM|PK|IC|IO|IZ|LI|LO|OA|II|HE|GA|SW|SE)\d{5}|[A-Z]{3,8}\d{3,5}[A-Z]|SQLCODE\s*[:=]?\s*[+-]?\d+|SQL\d{3,5}[A-Z]|(?:MQRC|AMQ)\s*[_-]?\s*\d{3,5}[A-Z]?|MQRC_[A-Z0-9_]+)\b', re.I)
MQ_REASON = re.compile(r'\b(?:MQ(?:RC)?\s+(?:reason\s+)?(?:code\s*)?|reason\s+code\s*[:=]?\s*)(\d{4})\b', re.I)


def product_ids(text):
    return {name for name, pattern in PRODUCT_PATTERNS.items() if pattern.search(text)}


def version_ids(text):
    return {re.sub(r'\s+', '', a or b).upper() for a, b in VERSION.findall(text)}


def error_ids(text):
    return {re.sub(r'\s+', '', m.group()).upper() for m in ERROR.finditer(text)} | {
        'MQ_REASON_' + m.group(1) for m in MQ_REASON.finditer(text)
    }


def extract_features(row, logit):
    """레이블, 참조 답변, 검토 상태 등을 특징 계산에 사용하지 않는다."""
    query, document = row['query'], row['document']
    features = {k: row[k] for k in FEATURE_NAMES[:6]}
    features.update(crossencoder_logit=float(logit),
                    product_match=int(bool(product_ids(query) & product_ids(document))),
                    version_match=int(bool(version_ids(query) & version_ids(document))),
                    error_code_match=int(bool(error_ids(query) & error_ids(document))))
    require(tuple(features) == FEATURE_NAMES, 'Feature order mismatch')
    require(all(v is None or (isinstance(v, (int, float)) and math.isfinite(v))
                for v in features.values()), 'Invalid numeric feature')
    for channel in ('bm25', 'dense'):
        require((features[channel+'_score'] is None) == (features[channel+'_rank'] is None),
                'Missing score/rank mismatch')
    return features


def load_training_data():
    audit_path = RESULTS / 'ranking_dataset_audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    candidate_path = CLEAN / 'train_ranking_candidates.jsonl'
    label_path = CLEAN / 'train_ranking_labeled.jsonl'
    paths = (candidate_path, label_path)
    hashes = {p.name: sha256(p) for p in paths}
    require(all(hashes[p.name] == audit['output_sha256'][p.name] for p in paths), '5-1 output changed')
    candidates = read_jsonl(candidate_path)
    labeled = read_jsonl(label_path)
    candidate_map = index(candidates, 'query_id', 'chunk_id')
    label_map = index(labeled, 'query_id', 'chunk_id')
    require(len(candidates) == audit['candidate_rows'] and len(labeled) == audit['labeled_training_rows'], 'Audit count mismatch')
    groups = defaultdict(list)
    for row in candidates:
        groups[row['query_id']].append(row)
    require(len(groups) == audit['groups']['total'], 'Candidate group count mismatch')
    train_groups = {}
    expected = {}
    for qid, rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r['hybrid_rank'])
        require(len(rows) == 10 and [r['hybrid_rank'] for r in rows] == list(range(1, 11)), f'Invalid candidate ranks: {qid}')
        require(len({r['query'] for r in rows}) == 1, f'Query mismatch: {qid}')
        require(all(r['label'] is None or type(r['label']) is int and r['label'] in (0, 1) for r in rows), f'Invalid labels: {qid}')
        if {0, 1} <= {r['label'] for r in rows}:
            train_groups[qid] = rows
            for row in rows:
                if row['label'] is not None:
                    require(row['label_source'] == ('verified_positive' if row['label'] else 'approved_negative'), 'Unverified label')
                    expected[qid, row['chunk_id']] = row
    require(expected == label_map and all(candidate_map[k] == v for k, v in label_map.items()), 'Labeled rows mismatch')
    require(len(train_groups) == audit['groups']['trainable'] and bool(train_groups), 'Trainable groups mismatch')
    hashes[audit_path.name] = sha256(audit_path)
    return train_groups, hashes


def score_groups(groups, scorer):
    output = []
    for qid, rows in groups.items():
        # 전체 Top 10을 4단계와 동일한 배치 구성으로 추론한다.
        question = {'question': rows[0]['query'], 'candidates': [
            {'chunk_id': r['chunk_id'], 'text': r['document']} for r in rows]}
        logits = scorer(question)
        require(len(logits) == len(rows) and all(math.isfinite(v) for v in logits), f'Invalid logits: {qid}')
        for row, logit in zip(rows, logits):
            if row['label'] is None:
                continue
            output.append({'query_id': qid, 'chunk_id': row['chunk_id'],
                           'label': row['label'], 'features': extract_features(row, logit)})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=('auto','mps','cuda','cpu'), default='auto')
    args = parser.parse_args()
    groups, hashes = load_training_data()
    print('[LambdaMART Feature Engineering]', flush=True)
    print('Trainable Groups:', len(groups))
    print('Scoring Candidate Rows:', sum(map(len, groups.values())), flush=True)
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    selected = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(selected)
    path = MODELS['base']
    require(path.is_dir(), f'Missing base CrossEncoder: {path}')
    model_hashes = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob('*')) if p.is_file()}
    comparison = json.loads((RESULTS / 'reranker_comparison.json').read_text(encoding='utf-8'))
    require(comparison['model_hashes']['base'] == model_hashes, 'Base CrossEncoder differs from stage 4')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device).eval()
    require(model.config.num_labels == 1, 'Expected single-logit CrossEncoder')
    print('Device:', device, '| Model:', path.name, '| Max Length:', MAX_LENGTH, '| Batch Size:', BATCH_SIZE, flush=True)
    count = 0
    def scorer(question):
        nonlocal count
        _, logits, _ = predict(torch, tokenizer, model, question, device)
        count += 1
        if count % 10 == 0 or count == len(groups):
            print(f'Groups: {count}/{len(groups)}', flush=True)
        return logits
    rows = score_groups(groups, scorer)
    sizes = Counter(r['query_id'] for r in rows)
    labels = Counter(r['label'] for r in rows)
    stats = {name: {'missing': sum(r['features'][name] is None for r in rows),
                    'distinct_nonmissing': len({r['features'][name] for r in rows if r['features'][name] is not None})}
             for name in FEATURE_NAMES}
    out = CLEAN / 'train_ranking_features.jsonl'
    report_path = RESULTS / 'ranking_feature_audit.json'
    require(not out.exists() and not report_path.exists(), 'Feature output already exists; archive both outputs before rerunning')
    write_jsonl(out, rows)
    report = {'scope': 'verified training rows only; frozen base BGE and base CrossEncoder; no answer/label-derived features',
              'input_sha256': hashes, 'base_crossencoder_sha256': model_hashes,
              'feature_names': list(FEATURE_NAMES), 'feature_stats': stats,
              'groups': len(sizes), 'group_sizes': list(sizes.values()), 'group_query_ids': list(sizes),
              'rows': len(rows), 'labels': dict(labels), 'device': str(device),
              'max_length': MAX_LENGTH, 'batch_size': BATCH_SIZE, 'output_sha256': sha256(out),
              'limitations': ['Missing channel scores/ranks represent absence from top 50; not zero.',
                              'Identifier features are heuristic exact matches and may miss aliases or mistake numeric strings for versions.']}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('\n[Feature Matrix]')
    print('Rows:', len(rows), '| Features:', len(FEATURE_NAMES), '| Groups:', len(sizes))
    print('Labels:', dict(labels))
    for name, s in stats.items():
        print(f"{name:<22} Missing: {s['missing']:3d} | Distinct: {s['distinct_nonmissing']:3d}")
    print('Output:', out)
    print('Results:', report_path)
    print('Feature Engineering: OK')


if __name__ == '__main__':
    main()
