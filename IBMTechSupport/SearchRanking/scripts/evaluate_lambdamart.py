"""5-6: 기존 Hybrid Top10을 고정하고 RRF, Base CE, LambdaMART를 비교한다."""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

from build_ranking_dataset import hybrid_top10, require, sha256, text_key
from build_ranking_features import FEATURE_NAMES, extract_features
from evaluate_reranker import (load_candidates, read_json, read_jsonl, predict,
                               rank_scores, score_ranking, summarize, MODELS,
                               BASELINE, CORPUS, EVIDENCE, MAX_LENGTH, BATCH_SIZE)
from train_lambdamart import load_features, make_matrix, verify_setup, PARAMS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets'
RESULTS = ROOT / 'results'
MODEL = ROOT / 'models' / 'lambdamart' / 'lambdamart.txt'


def matrix(rows, logits):
    """학습과 동일한 Feature 순서 및 결측값 표현을 유지한다."""
    import numpy as np
    require(len(rows) == len(logits), 'Feature/logit length mismatch')
    features = [extract_features(row, logit) for row, logit in zip(rows, logits)]
    X = np.array([[np.nan if f[k] is None else f[k] for k in FEATURE_NAMES]
                  for f in features], dtype=np.float64)
    require(X.shape == (len(rows), len(FEATURE_NAMES)) and not np.isinf(X).any(),
            'Invalid feature matrix')
    return X, features


def restore_retrieval(questions, torch, baseline):
    """Mining 때와 동일한 검색으로 원본 점수를 복구하고 후보 일치를 검사한다."""
    import faiss
    import numpy as np
    sys.path.insert(0, str(ROOT.parent / 'scripts'))
    import bm25_search as bm25
    import dense_search as dense
    import hybrid_search as hybrid
    from retrieval_config import load_retrieval_config
    from negative_sampling import combine_candidates
    config = load_retrieval_config()
    for section in ('bm25', 'dense', 'hybrid', 'reranker'):
        for key, value in baseline['config'][section].items():
            require(config[section].get(key) == value, f'Retrieval config mismatch: {section}.{key}')
    bm25.INDEX_DIR = DATA / 'bm25_index'
    dense.CHUNKS_PATH = CORPUS
    dense.INDEX_PATH = DATA / 'corpus_faiss_pca192_hnsw_m32.index'
    require(sha256(dense.INDEX_PATH) == baseline['hnsw_sha256'], 'HNSW hash mismatch')
    model, faiss_index, chunks = dense.load_retriever()
    faiss.omp_set_num_threads(1)
    retriever, tokenizer, row_map = hybrid.load_bm25(chunks)
    require(len(retriever.corpus) == len(chunks), 'BM25 corpus size mismatch')
    for i, chunk in enumerate(chunks):
        require(all(retriever.corpus[i][k] == chunk[k] for k in ('chunk_id','filename','text')),
                f'BM25 corpus alignment mismatch: {i}')
    print('[Restore Retrieval Features]', flush=True)
    result = {}
    for i, q in enumerate(questions, 1):
        vector = dense.encode_questions(model, [q['question']])
        require(np.isfinite(vector).all(), 'Invalid query vector')
        scores, ids = faiss_index.search(vector, min(50, len(chunks)))
        sparse = bm25.retrieve(q['question'], retriever, tokenizer, min(50, len(chunks)))
        merged = combine_candidates([(row_map[h['chunk_id']], h['score']) for h in sparse],
                                    [(j,s) for j,s in zip(ids[0],scores[0]) if j >= 0], chunks, row_map)
        ranked = hybrid_top10(merged)
        actual = [r['chunk_id'] for r in ranked]
        expected = [c['chunk_id'] for c in q['candidates']]
        require(actual == expected, f'Hybrid Top10 mismatch: {q["id"]}; actual={actual}; expected={expected}')
        result[q['id']] = [{**r, 'query': q['question'], 'document': c['text']}
                           for r,c in zip(ranked,q['candidates'])]
        if i % 10 == 0 or i == len(questions):
            print(f'Retrieval: {i}/{len(questions)}', flush=True)
    return result


def evaluate_group(q, rows, logits, booster):
    """동일 후보에서 세 순위를 계산한다. 정답은 score_ranking에서만 사용한다."""
    import numpy as np
    started = time.perf_counter()
    X, features = matrix(rows, logits)
    feature_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    scores = booster.predict(X, num_threads=PARAMS['num_threads'])
    require(scores.shape == (len(rows),) and np.isfinite(scores).all(), 'Invalid ranking scores')
    lm_rank = rank_scores(q['candidates'], scores.tolist())
    lm_ms = (time.perf_counter() - started) * 1000
    ranks = {'rrf': [c['chunk_id'] for c in q['candidates']],
             'crossencoder': rank_scores(q['candidates'], logits), 'lambdamart': lm_rank}
    models = {name: {'ranked_ids': rank, 'metrics': score_ranking(q, rank)}
              for name, rank in ranks.items()}
    models['crossencoder']['candidate_logits'] = list(logits)
    models['lambdamart']['candidate_scores'] = scores.tolist()
    return models, features, lm_ms, feature_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--device', choices=('auto','cpu','mps','cuda'), default='auto')
    args = parser.parse_args()
    require(args.limit is None or args.limit > 0, 'Invalid limit')
    require(args.repeats > 0, 'Invalid repeats')
    output = RESULTS / ('lambdamart_comparison.json' if args.limit is None else 'lambdamart_comparison_smoke.json')
    require(not output.exists(), f'Output already exists: {output}')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import numpy as np
    baseline = read_json(BASELINE)
    questions, hashes = load_candidates(args.limit)
    training = read_json(RESULTS / 'lambdamart_training.json')
    comparison = read_json(RESULTS / 'reranker_comparison.json')
    train_rows, audit = load_features()
    X, y, sizes, qids = make_matrix(train_rows, audit)
    require(training['feature_names'] == list(FEATURE_NAMES) and training['params'] == PARAMS,
            'Training configuration mismatch')
    require(training['feature_sha256'] == audit['output_sha256'] and training['group_query_ids'] == qids,
            'Training feature/group mismatch')
    require(sha256(MODEL) == training['model_sha256'], 'LambdaMART model hash mismatch')
    all_val = list(read_jsonl(EVIDENCE))
    train_evidence = {r['query_id']:r for r in read_jsonl(DATA/'clean'/'train_evidence.jsonl')}
    require(not set(qids) & {r['query_id'] for r in all_val}, 'Train/validation ID overlap')
    require(not {text_key(train_evidence[qid]['question']) for qid in qids} &
            {text_key(r['question']) for r in all_val}, 'Train/validation question overlap')
    require(comparison['assets'] == hashes, 'Stage 4 assets changed')
    old = {r['id']: r for r in comparison['per_question']}
    base_path = MODELS['base']
    model_hashes = {str(p.relative_to(base_path)):sha256(p) for p in sorted(base_path.rglob('*')) if p.is_file()}
    require(model_hashes == audit['base_crossencoder_sha256'] == comparison['model_hashes']['base'],
            'Base CrossEncoder checkpoint mismatch')
    print('Validation / Training Assets: OK', flush=True)
    rows_by_id = restore_retrieval(questions, torch, baseline)
    gc.collect()
    print(f'Fixed Hybrid Exact Match: {len(questions)}/{len(questions)}', flush=True)
    # PyTorch/FAISS 초기화 이후 LightGBM을 로딩한다.
    import lightgbm as lgb
    require(verify_setup(audit,y,sizes,qids,lgb.__version__) == training['setup_sha256'], 'Setup hash mismatch')
    booster = lgb.Booster(model_file=str(MODEL))
    require(booster.feature_name() == list(FEATURE_NAMES) and booster.num_trees() == training['actual_trees'],
            'LambdaMART feature/tree mismatch')
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    selected = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(selected)
    tokenizer = AutoTokenizer.from_pretrained(base_path,local_files_only=True)
    ce = AutoModelForSequenceClassification.from_pretrained(base_path,local_files_only=True).to(device).eval()
    require(ce.config.num_labels == 1, 'Expected single logit')
    print('Device:', device, '| LightGBM:', lgb.__version__, '| Repeats:', args.repeats, flush=True)
    for q in questions[:3]:
        _, logits, _ = predict(torch,tokenizer,ce,q,device)
        evaluate_group(q,rows_by_id[q['id']],logits,booster)
    details = []
    for i,q in enumerate(questions,1):
        rows = rows_by_id[q['id']]
        for repeat in range(args.repeats):
            ranked, logits, ce_ms = predict(torch,tokenizer,ce,q,device)
            models, features, lm_ms, feature_ms = evaluate_group(q,rows,logits,booster)
            if repeat == 0:
                detail = {'id':q['id'], 'status':q['status'], 'candidate_ids':[c['chunk_id'] for c in q['candidates']],
                          'relevant_filenames':sorted(q['docs']), 'relevant_chunk_ids':sorted(q['chunks']),
                          'features':features, 'models':models,
                          'stage4_base_rank_match':ranked == old[q['id']]['models']['base']['ranked_ids']}
                for name in ('crossencoder','lambdamart'):
                    detail['models'][name]['latency_ms'] = []
                detail['lambdamart_pipeline_ms'] = []
            for name, ms in [('crossencoder',ce_ms),('lambdamart',lm_ms)]:
                saved=detail['models'][name]
                saved['latency_ms'].append(ms)
                if saved['ranked_ids'] != models[name]['ranked_ids']:
                    saved['repeat_rank_changed']=True
            detail['lambdamart_pipeline_ms'].append(ce_ms+feature_ms+lm_ms)
        details.append(detail)
        if i % 10 == 0 or i == len(questions):
            print(f'Questions: {i}/{len(questions)}',flush=True)
    summary={name:summarize(details,name) for name in ('rrf','crossencoder','lambdamart')}
    from evaluate_reranker import percentile
    pipeline=[v for d in details for v in d['lambdamart_pipeline_ms']]
    summary['lambdamart']['pipeline_ms']={'p50':percentile(pipeline,.5),'p95':percentile(pipeline,.95),'samples':len(pipeline)}
    print('\n[Ranking Comparison]')
    for scope in ('document','evidence'):
        if scope not in summary['rrf']: continue
        print(f'{scope} ({summary["rrf"][scope]["questions"]} questions)')
        print(f'{"Model":<14} {"Hit@5":>8} {"MRR@10":>8} {"NDCG@5":>8} {"Hit@10":>8}')
        for name, result in summary.items():
            m=result[scope]['metrics']
            print(f'{name:<14} {m["Hit@5"]:8.4f} {m["MRR@10"]:8.4f} {m["NDCG@5"]:8.4f} {m["Hit@10"]:8.4f}')
    print('\n[Latency: ms; retrieval excluded]')
    for name, key in [('crossencoder','latency_ms'),('lambdamart','latency_ms'),('lambdamart','pipeline_ms')]:
        d=summary[name][key]
        print(f'{name} {key}: p50={d["p50"]:.4f} | p95={d["p95"]:.4f}')
    parity=sum(d['stage4_base_rank_match'] for d in details)
    print(f'Stage 4 Base Exact Rank Match: {parity}/{len(details)}')
    require(parity == len(details), 'Stage 4 CE rank differs; investigate before comparing')
    report={'scope':'fixed base hybrid top10 development evaluation; no learned embedding or tuned CE',
            'assets':hashes,'model_sha256':sha256(MODEL),'training_sha256':sha256(RESULTS/'lambdamart_training.json'),
            'feature_audit_sha256':sha256(RESULTS/'ranking_feature_audit.json'),'base_crossencoder_sha256':model_hashes,
            'feature_names':list(FEATURE_NAMES),'device':str(device),'lightgbm_version':lgb.__version__,
            'config':{'candidate_k':10,'channel_k':50,'batch_size':BATCH_SIZE,'max_length':MAX_LENGTH,'repeats':args.repeats,'limit':args.limit},
            'latency_scope':'CE tokenization/forward/CPU scores/sort; LM tree prediction/sort only; pipeline sum of CE + feature extraction + LM; retrieval excluded',
            'fixed_hybrid_exact_match':len(details),'stage4_base_exact_match':parity,'summary':summary,'per_question':details}
    with output.open('x',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('Results:',output)
    print('LambdaMART Comparison: OK')


if __name__ == '__main__':
    main()
