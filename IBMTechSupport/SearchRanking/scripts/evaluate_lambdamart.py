"""5-6: 고정 후보 랭킹 비교. 6-2: 학습 Embedding과 No-CE 결합 평가."""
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


def merge_hits(sparse, scores, ids, chunks, row_map):
    from negative_sampling import combine_candidates
    return hybrid_top10(combine_candidates(
        [(row_map[h['chunk_id']], h['score']) for h in sparse],
        [(j,s) for j,s in zip(ids,scores) if j >= 0], chunks, row_map))


def restore_retrieval(questions, torch, baseline):
    """Mining 때와 동일한 검색으로 원본 점수를 복구하고 후보 일치를 검사한다."""
    import faiss
    import numpy as np
    sys.path.insert(0, str(ROOT.parent / 'scripts'))
    import bm25_search as bm25
    import dense_search as dense
    import hybrid_search as hybrid
    from retrieval_config import load_retrieval_config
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
        ranked = merge_hits(sparse, scores[0], ids[0], chunks, row_map)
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


NO_CE_NAMES = tuple(k for k in FEATURE_NAMES if k != 'crossencoder_logit')
NO_CE_INDICES = [FEATURE_NAMES.index(k) for k in NO_CE_NAMES]


def load_pca_transform(path):
    """Use the archived learned-model projection, never the base-model PCA."""
    import numpy as np
    with np.load(path, allow_pickle=False) as arrays:
        means = [(k, np.asarray(arrays[k], dtype=np.float32).reshape(384))
                 for k in arrays.files if arrays[k].shape in ((384,), (1,384))
                 and ('mean' in k.lower() or k.lower() in ('mu','center','centre'))]
        components = [(k, np.asarray(arrays[k], dtype=np.float32))
                      for k in arrays.files if arrays[k].shape in ((384,192),(192,384))]
    require(len(means) == len(components) == 1, 'Unrecognized PCA arrays; inspect archived NPZ keys')
    mean = means[0][1]
    weights = components[0][1]
    if weights.shape == (192,384):
        weights = weights.T
    require(np.isfinite(mean).all() and np.isfinite(weights).all(), 'Invalid PCA transform')
    return mean, weights


def project_random(vector, mean, weights):
    import numpy as np
    require(vector.shape == (1,384) and np.isfinite(vector).all(), 'Invalid learned embedding')
    projected = np.ascontiguousarray((vector - mean) @ weights, dtype=np.float32)
    norm = np.linalg.norm(projected, axis=1, keepdims=True)
    require(np.isfinite(projected).all() and np.all(norm > 0), 'Invalid PCA embedding')
    return np.ascontiguousarray(projected / norm, dtype=np.float32)


def no_ce_rank(booster, q, X):
    """X is already the nine-feature matrix in the saved model's order."""
    import numpy as np
    require(X.shape == (len(q['candidates']),len(NO_CE_NAMES)), 'No-CE matrix mismatch')
    scores = booster.predict(X, num_threads=PARAMS['num_threads'])
    require(scores.shape == (len(q['candidates']),) and np.isfinite(scores).all(), 'Invalid No-CE scores')
    rank = rank_scores(q['candidates'], scores.tolist())
    return rank, scores.tolist()


def combined(args):
    """6-2: compare base cached candidates with learned random HNSW retrieval.

    The base-trained No-CE booster is frozen: this is a transfer experiment,
    not matched-distribution retraining or an independent test.
    """
    require(args.limit is None or args.limit > 0, 'Invalid limit')
    require(args.repeats > 0, 'Invalid repeats')
    output = RESULTS / ('embedding_ranking_comparison.json' if args.limit is None
                        else 'embedding_ranking_comparison_smoke.json')
    require(not output.exists(), f'Output already exists: {output}')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from analyze_lambdamart_features import cached_matrix
    from evaluate_reranker import sync
    import lightgbm as lgb
    sys.path.insert(0, str(ROOT.parent / 'scripts'))
    import bm25_search as bm25
    import hybrid_search as hybrid
    from retrieval_config import load_retrieval_config

    questions, hashes = load_candidates(args.limit)
    baseline = read_json(BASELINE)
    config = load_retrieval_config()
    for section in ('bm25','hybrid'):
        for key,value in baseline['config'][section].items():
            require(config[section].get(key) == value, f'Retrieval configuration changed: {section}.{key}')
    comp_path = RESULTS / 'lambdamart_comparison.json'
    analysis_path = RESULTS / 'lambdamart_feature_analysis.json'
    export_path = RESULTS / 'lambdamart_no_ce_training.json'
    export = read_json(export_path)
    comparison = read_json(comp_path)
    analysis = read_json(analysis_path)
    no_ce_path = ROOT / 'models' / 'lambdamart_no_ce' / 'lambdamart.txt'
    require(export['validation_assets'] == comparison['assets'] == hashes, 'Validation assets changed')
    require(export['comparison_sha256'] == sha256(comp_path) and
            export['feature_analysis_sha256'] == sha256(analysis_path) and
            export['model_sha256'] == sha256(no_ce_path), 'No-CE artifacts changed')
    require(export['lightgbm_version'] == lgb.__version__ and export['params'] == PARAMS,
            'No-CE training runtime mismatch')
    require(not set(export['group_query_ids']) & {q['id'] for q in questions}, 'No-CE query overlap')
    booster = lgb.Booster(model_file=str(no_ce_path))
    require(booster.feature_name() == list(NO_CE_NAMES) == export['feature_names'] and
            booster.num_trees() == export['actual_trees'], 'No-CE model schema mismatch')
    cached = {r['id']:r for r in comparison['per_question']}
    previous = {r['id']:r['models']['model'] for r in
                analysis['ablations']['drop_crossencoder_logit']['per_question']}

    compressed_path = RESULTS / 'embedding_compressed_random.json'
    stage3_path = RESULTS / 'embedding_compression_comparison_random.json'
    compressed = read_json(compressed_path)
    stage3 = read_json(stage3_path)
    require(compressed == stage3['compression'], 'Stage 3 compression metadata mismatch')
    require(compressed['model'] == 'random' and compressed['limit'] is None and
            compressed['source_index']['limit'] is None and compressed['dimension'] == 192 and
            compressed['normalize_embeddings'] and compressed['source_index']['normalize_embeddings'],
            'Full normalized random index required')
    require(stage3['assets'] == compressed['assets'], 'Stage 3 asset mismatch')
    for key,name in [('corpus_sha256',CORPUS.name),('dataset_sha256','val_106.json'),
                     ('evidence_sha256',EVIDENCE.name),('baseline_sha256',BASELINE.name)]:
        require(compressed['assets'][key] == hashes[name], f'Stage 3 {key} changed')
    require(compressed['source_index']['corpus_sha256'] == hashes[CORPUS.name], 'Index corpus changed')
    pca_file = DATA / compressed['files']['transform']['filename']
    index_file = DATA / compressed['files']['hnsw_m32']['filename']
    for key,path in [('transform',pca_file),('hnsw_m32',index_file)]:
        require(path.is_file() and sha256(path) == compressed['files'][key]['sha256'],
                f'Learned index asset missing or changed: {path}')
    mean,weights = load_pca_transform(pca_file)
    ann = faiss.read_index(str(index_file))
    require(isinstance(ann,faiss.IndexHNSWFlat) and ann.d == 192 and
            ann.metric_type == faiss.METRIC_INNER_PRODUCT and ann.ntotal == compressed['vectors'],
            'Unexpected learned index')
    require(compressed['hnsw']['m'] == 32 and compressed['hnsw']['efSearch'] == 128, 'HNSW config mismatch')
    ann.hnsw.efSearch = 128
    faiss.omp_set_num_threads(1)
    chunks = list(read_jsonl(CORPUS))
    require(len(chunks) == ann.ntotal, 'Corpus/index row count mismatch')
    bm25.INDEX_DIR = DATA / 'bm25_index'
    retriever, tokenizer, row_map = hybrid.load_bm25(chunks)
    require(len(retriever.corpus) == len(chunks) == len(row_map), 'BM25 corpus size mismatch')
    for i,chunk in enumerate(chunks):
        require(row_map[chunk['chunk_id']] == i and
                all(retriever.corpus[i][k] == chunk[k] for k in ('chunk_id','filename','text')),
                f'BM25 corpus alignment mismatch: {i}')
    model_path = ROOT / 'models' / 'bge_matched_triplet' / 'random'
    require(model_path.is_dir(), f'Learned embedding checkpoint missing: {model_path}')
    # Archived checkpoint hash algorithm is not available in the current repo.
    # Record individual file hashes, and verify actual dense retrieval against Stage 3.
    checkpoint_files = {str(p.relative_to(model_path)):sha256(p) for p in sorted(model_path.rglob('*')) if p.is_file()}
    require(checkpoint_files, 'Empty learned checkpoint')
    selected = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(selected)
    model = SentenceTransformer(str(model_path),device=str(device),local_files_only=True)
    model.max_seq_length = compressed['source_index']['max_seq_length']
    require(model.max_seq_length == 512 and compressed['source_index']['prompt'] == '', 'Unexpected embedding prompt/length')
    old_dense = {r['id']:r['rankings'] for r in stage3['indexes']['pca_hnsw192']['per_question']}
    require(all(q['id'] in old_dense and q['id'] in cached and q['id'] in previous for q in questions),
            'Missing prior question')
    print('[Embedding + No-CE Ranking]',flush=True)
    print('Validation / Model / Index Assets: OK (learned checkpoint verified by retrieval parity below)')
    print('Device:',device,'| Learned HNSW:',ann.ntotal,'x',ann.d,'| Repeats:',args.repeats,flush=True)

    def retrieve(q):
        sync(torch,device)
        start = time.perf_counter()
        vector = model.encode([q['question']],prompt='',normalize_embeddings=True,
                              convert_to_numpy=True,batch_size=1,show_progress_bar=False)
        vector = np.ascontiguousarray(vector,dtype=np.float32)
        projected = project_random(vector,mean,weights)
        scores, ids = ann.search(projected,min(50,len(chunks)))
        sparse = bm25.retrieve(q['question'],retriever,tokenizer,min(50,len(chunks)))
        ranked = merge_hits(sparse,scores[0],ids[0],chunks,row_map)
        require(len(ranked)==10,'Insufficient unique hybrid candidates')
        candidates = [chunks[r['row_id']] for r in ranked]
        rows = [{**r,'query':q['question'],'document':c['text']} for r,c in zip(ranked,candidates)]
        sync(torch,device)
        retrieval_ms = (time.perf_counter()-start)*1000
        start = time.perf_counter()
        # Reuse existing extractor; placeholder CE value is discarded before prediction.
        X,_ = matrix(rows,[0.0]*len(rows))
        new_q = {**q,'candidates':candidates}
        rank,pred = no_ce_rank(booster,new_q,X[:,NO_CE_INDICES])
        rerank_ms = (time.perf_counter()-start)*1000
        dense_hits = [{'chunk_id':chunks[int(i)]['chunk_id'],'score':float(s)}
                      for i,s in zip(ids[0][:10],scores[0][:10]) if i>=0]
        return new_q, rank, pred, dense_hits, retrieval_ms, rerank_ms

    for q in questions[:3]:
        retrieve(q)
    details = []
    for i,q in enumerate(questions,1):
        old = cached[q['id']]
        base_X = cached_matrix(q,old)[:,NO_CE_INDICES]
        base_rank,base_scores = no_ce_rank(booster,q,base_X)
        prior = previous[q['id']]
        require(base_rank == prior['ranked_ids'] and
                np.allclose(base_scores,prior['candidate_scores'],rtol=0,atol=1e-10),
                f'Base No-CE prediction mismatch: {q["id"]}')
        base_rrf = [c['chunk_id'] for c in q['candidates']]
        require(base_rrf == old['models']['rrf']['ranked_ids'], 'Base RRF mismatch')
        result = {'id':q['id'],'status':q['status'],'models':{
            'base_rrf':{'ranked_ids':base_rrf,'metrics':score_ranking(q,base_rrf)},
            'base_no_ce':{'ranked_ids':base_rank,'metrics':score_ranking(q,base_rank)}}}
        prior_dense = old_dense[q['id']][:10]
        expected_scores = {h['chunk_id']:h['score'] for h in prior_dense}
        require(len(expected_scores)==10,'Invalid Stage 3 dense result')
        for repeat in range(args.repeats):
            nq,rank,pred,dense_hits,retrieval_ms,rerank_ms = retrieve(q)
            learned_rrf = [c['chunk_id'] for c in nq['candidates']]
            if repeat == 0:
                actual_ids = [h['chunk_id'] for h in dense_hits]
                prior_ids = [h['chunk_id'] for h in prior_dense]
                overlap = set(actual_ids)&set(prior_ids)
                max_diff = max((abs(h['score']-expected_scores[h['chunk_id']])
                                for h in dense_hits if h['chunk_id'] in overlap),default=None)
                result['dense_parity'] = {'exact_rank':actual_ids==prior_ids,'overlap':len(overlap),'max_abs_score_diff':max_diff}
                result['models'].update(
                    random_rrf={'ranked_ids':learned_rrf,'metrics':score_ranking(nq,learned_rrf),'latency_ms':[]},
                    random_no_ce={'ranked_ids':rank,'metrics':score_ranking(nq,rank),'candidate_scores':pred,'latency_ms':[]})
                result['random_candidates'] = [{k:c[k] for k in ('chunk_id','filename')} for c in nq['candidates']]
                result['random_rerank_ms'] = []
            else:
                require(learned_rrf == result['models']['random_rrf']['ranked_ids'] and
                        rank == result['models']['random_no_ce']['ranked_ids'],f'Repeat rank changed: {q["id"]}')
            result['models']['random_rrf']['latency_ms'].append(retrieval_ms)
            result['models']['random_no_ce']['latency_ms'].append(retrieval_ms+rerank_ms)
            result['random_rerank_ms'].append(rerank_ms)
        details.append(result)
        if i%10==0 or i==len(questions):
            print(f'Questions: {i}/{len(questions)}',flush=True)
    # Different search K (50 vs 10) / hardware may slightly alter ANN rank.
    # Large disagreement is not accepted as a reproduction of the learned model.
    dense_exact = sum(d['dense_parity']['exact_rank'] for d in details)
    mean_overlap = sum(d['dense_parity']['overlap'] for d in details)/(10*len(details))
    max_diff = max((d['dense_parity']['max_abs_score_diff'] for d in details
                    if d['dense_parity']['max_abs_score_diff'] is not None),default=float('inf'))
    print(f'Base No-CE Exact Rank Match: {len(details)}/{len(details)}')
    print(f'Stage 3 Dense Top10 Exact Match: {dense_exact}/{len(details)} | Mean Overlap: {mean_overlap:.4f} | Max Score Diff: {max_diff:.6f}')
    require(mean_overlap >= .95 and max_diff <= .005,'Learned retrieval parity failed; check checkpoint/PCA/device before comparison')
    names = ('base_rrf','base_no_ce','random_rrf','random_no_ce')
    summary = {name:summarize(details,name) for name in names}
    print('\n[Combined Ranking Comparison]')
    for scope in ('document','evidence'):
        if scope not in summary['base_rrf']: continue
        print(f'{scope} ({summary["base_rrf"][scope]["questions"]} questions)')
        print(f'{"Model":<18} {"Hit@5":>8} {"MRR@10":>8} {"NDCG@5":>8} {"Hit@10":>8}')
        for name in names:
            m=summary[name][scope]['metrics']
            print(f'{name:<18} {m["Hit@5"]:8.4f} {m["MRR@10"]:8.4f} {m["NDCG@5"]:8.4f} {m["Hit@10"]:8.4f}')
    print('\n[Learned pipeline latency; ms, including retrieval]')
    for name in names[2:]:
        ms=summary[name]['latency_ms']
        print(f'{name}: p50={ms["p50"]:.4f} | p95={ms["p95"]:.4f}')
    report={'scope':'development transfer comparison; no CE execution, no retraining, not independent test',
            'assets':hashes,'no_ce_model_sha256':sha256(no_ce_path),'no_ce_export_sha256':sha256(export_path),
            'comparison_sha256':sha256(comp_path),'stage3_compression_sha256':sha256(compressed_path),
            'stage3_comparison_sha256':sha256(stage3_path),'learned_checkpoint_file_hashes':checkpoint_files,
            'learned_checkpoint_original_digest':compressed['source_index']['checkpoint_sha256'],
            'learned_checkpoint_original_digest_verified':False,
            'feature_names':list(NO_CE_NAMES),'device':str(device),'repeats':args.repeats,'limit':args.limit,
            'dense_parity':{'exact_rank_matches':dense_exact,'mean_top10_overlap':mean_overlap,'max_abs_score_diff':max_diff,
                            'required_overlap':.95,'maximum_allowed_score_diff':.005},
            'base_no_ce_exact_rank_matches':len(details),'summary':summary,'per_question':details,
            'limitations':['Base rows reuse Stage 5 features; no base latency measured in this run.',
                           'Frozen base-trained booster sees learned embedding scores out of its training distribution.',
                           'Stage 3 checkpoint digest algorithm unavailable; individual file hashes and retrieval parity recorded.',
                           'Same development set used for model selection; no independent test claim.']}
    with output.open('x',encoding='utf-8') as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('CrossEncoder Inference: Not executed')
    print('Results:',output)
    print('Embedding Ranking Comparison: OK')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('fixed','combined'), default='fixed')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--device', choices=('auto','cpu','mps','cuda'), default='auto')
    args = parser.parse_args()
    if args.mode == 'combined':
        return combined(args)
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
