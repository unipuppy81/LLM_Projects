# STAGE3_ADAPTIVE_JUDGE_V2
# STAGE3_LIGHT_RUNTIME_V1
import argparse
import sys
import time
from threading import Lock
from pathlib import Path

import torch
import yaml
from load_base_model import load_model

from answerability_detection import select_evidence_documents
from rag_guardrails_per_document import choose_guardrail_runner

PROJECT_DIR = Path(__file__).resolve().parents[1]
ABSTAIN = "INSUFFICIENT_INFORMATION"
TOP_K = 5


# region 검색 시스템 로드

class LambdaMARTSearchSystem(tuple):
    """기존 4-tuple API와 검색 시스템 인스턴스별 No-CE 모델 수명을 유지한다.

    자산과 설정은 시스템 생성부터 폐기까지 변경하지 않는다는 전제다.
    변경 시 새 load_search_system("lambdamart")로 다시 로드해야 한다.
    잠금은 최초 모델 로딩에만 적용되며, 병렬 검색 자체를 보장하지 않는다.
    """

    def __init__(self, assets):
        self._no_ce_booster = None
        self._no_ce_init_lock = Lock()

    def prepare_no_ce(self):
        """검증과 로딩이 모두 성공한 경우에만 인스턴스에 모델을 저장한다."""
        with self._no_ce_init_lock:
            if self._no_ce_booster is None:
                self._no_ce_booster = _load_no_ce_booster(self)
            return self._no_ce_booster


def lambdamart_asset_paths():
    datasets = PROJECT_DIR / "SearchRanking" / "datasets"
    return (datasets / "corpus_chunks.jsonl",
            datasets / "corpus_faiss_pca192_hnsw_m32.index",
            datasets / "bm25_index")


def load_search_system(method="hybrid"):
    import dense_search as dense
    import bm25_search as bm25
    from hybrid_search import load_bm25

    if method != "lambdamart":
        embedding_model, faiss_index, chunks = dense.load_retriever()
        bm25_index = load_bm25(chunks)
        return embedding_model, faiss_index, bm25_index, chunks

    # 5-6에서 재현성 검증을 완료한 SearchRanking 자산을 명시적으로 사용한다.
    # Base BGE 및 PCA는 기존 평가와 동일한 서비스 설정/경로를 유지한다.
    corpus, index, bm25_dir = lambdamart_asset_paths()
    for path in (corpus, index, bm25_dir / "params.index.json", dense.PCA_MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"No-CE retrieval asset missing: {path}")
    print("[No-CE Retrieval Assets]", flush=True)
    print("Corpus:", corpus, flush=True)
    print("FAISS:", index, flush=True)
    print("BM25:", bm25_dir, flush=True)
    print("PCA:", dense.PCA_MODEL_PATH, flush=True)

    # 기존 로더 재사용. CLI의 순차 실행에서만 임시 경로를 적용하고,
    # 로딩 성공/실패와 관계없이 원래 경로를 복구한다.
    original = dense.CHUNKS_PATH, dense.INDEX_PATH, bm25.INDEX_DIR
    try:
        dense.CHUNKS_PATH, dense.INDEX_PATH, bm25.INDEX_DIR = corpus, index, bm25_dir
        embedding_model, faiss_index, chunks = dense.load_retriever()
        bm25_index = load_bm25(chunks)
    finally:
        dense.CHUNKS_PATH, dense.INDEX_PATH, bm25.INDEX_DIR = original
    return LambdaMARTSearchSystem((embedding_model, faiss_index, bm25_index, chunks))


def _load_no_ce_booster(search_system):
    """검증된 자산으로 LightGBM 모델을 한 번 로드한다."""
    ranking_root = PROJECT_DIR / "SearchRanking"
    scripts = str(ranking_root / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)

    import lightgbm as lgb
    from retrieval_config import load_retrieval_config
    from evaluate_lambdamart import NO_CE_NAMES
    from build_ranking_dataset import require, sha256
    from evaluate_reranker import read_json

    manifest_path = ranking_root / "results" / "lambdamart_no_ce_training.json"
    baseline_path = ranking_root / "results" / "baseline.json"
    model_path = ranking_root / "models" / "lambdamart_no_ce" / "lambdamart.txt"
    for path in (manifest_path, baseline_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(f"No-CE 배포 파일이 없습니다: {path}")
    manifest = read_json(manifest_path)
    baseline = read_json(baseline_path)
    require(sha256(baseline_path) == manifest['validation_assets']['baseline.json'],
            'No-CE baseline metadata mismatch')
    require(sha256(model_path) == manifest['model_sha256'], 'No-CE model hash mismatch')
    require(lgb.__version__ == manifest['lightgbm_version'], 'LightGBM version mismatch')
    require(manifest['feature_names'] == list(NO_CE_NAMES), 'No-CE feature schema mismatch')
    config = load_retrieval_config()
    for section in ('bm25', 'dense', 'hybrid'):
        for key, value in baseline['config'][section].items():
            require(config[section].get(key) == value,
                    f'No-CE retrieval config mismatch: {section}.{key}')
    # 실제 로딩에 사용한 SearchRanking 자산의 해시를 확인한다.
    require(isinstance(search_system, LambdaMARTSearchSystem),
            'Use load_search_system("lambdamart") or retrieve_all without search_system')
    corpus_path, index_path, _ = lambdamart_asset_paths()
    require(sha256(corpus_path) == baseline['corpus_sha256'],
            f'No-CE corpus hash mismatch: {corpus_path}')
    require(sha256(index_path) == baseline['hnsw_sha256'],
            f'No-CE HNSW hash mismatch: {index_path}')
    embedding_model, faiss_index, bm25_index, chunks = search_system
    retriever, tokenizer, row_map = bm25_index
    require(faiss_index.d == 192 and faiss_index.ntotal == len(chunks), 'No-CE FAISS shape mismatch')
    require(len(retriever.corpus) == len(row_map) == len(chunks), 'No-CE BM25 corpus size mismatch')
    for i, chunk in enumerate(chunks):
        require(row_map[chunk['chunk_id']] == i and
                all(retriever.corpus[i][k] == chunk[k] for k in ('chunk_id', 'filename', 'text')),
                f'No-CE BM25 corpus alignment mismatch: row={i}')
    booster = lgb.Booster(model_file=str(model_path))
    require(booster.feature_name() == list(NO_CE_NAMES) and
            booster.num_trees() == manifest['actual_trees'], 'No-CE booster schema mismatch')
    print('No-CE Model / Service Assets: OK', flush=True)

    return booster


def retrieve_all_lambdamart(questions, top_k, search_system):
    """No-CE 순위 계산. 동일 검색 시스템의 검증된 Booster를 재사용한다.

    score는 LambdaMART raw score이며, 후보 생성과 특징/정렬 정책은 기존과 같다.
    """
    if not 1 <= top_k <= 10:
        raise ValueError("lambdamart top_k는 1~10 사이여야 합니다.")
    if not isinstance(search_system, LambdaMARTSearchSystem):
        raise ValueError('Use load_search_system("lambdamart") or retrieve_all without search_system')
    booster = search_system.prepare_no_ce()

    import numpy as np
    import dense_search as dense
    from bm25_search import retrieve as bm25_retrieve
    from evaluate_lambdamart import merge_hits, matrix, no_ce_rank, NO_CE_INDICES
    from build_ranking_dataset import require

    embedding_model, faiss_index, bm25_index, chunks = search_system
    retriever, tokenizer, row_map = bm25_index
    k = min(50, len(chunks))
    require(k > 0, 'Empty retrieval corpus')
    start = time.perf_counter()
    documents_by_question = []
    # 5-6 기준선과 동일하게 질문별 인코딩한다.
    for question in questions:
        vector = dense.encode_questions(embedding_model, [question])
        require(np.isfinite(vector).all(), 'Invalid query embedding')
        scores, ids = faiss_index.search(vector, k)
        sparse = bm25_retrieve(question, retriever, tokenizer, k)
        ranked = merge_hits(sparse, scores[0], ids[0], chunks, row_map)
        if not ranked:
            documents_by_question.append([])
            continue
        candidates = [chunks[r['row_id']] for r in ranked]
        rows = [{**r, 'query': question, 'document': c['text']}
                for r, c in zip(ranked, candidates)]
        # 공통 extractor의 CE 자리에는 0을 넣되, 실제 모델 입력에서는 제거한다.
        X, _ = matrix(rows, [0.0] * len(rows))
        rank, predictions = no_ce_rank(booster, {'candidates': candidates}, X[:, NO_CE_INDICES])
        by_id = {r['chunk_id']: (r, c, score)
                 for r, c, score in zip(ranked, candidates, predictions)}
        documents = []
        for cid in rank[:top_k]:
            row, chunk, score = by_id[cid]
            documents.append({
                'row_id': row['row_id'], 'chunk_id': cid,
                'filename': dense.chunk_filename(chunk), 'text': chunk['text'],
                'score': float(score),
            })
        documents_by_question.append(documents)
    return documents_by_question, time.perf_counter() - start


def retrieve_all(questions, method, top_k, search_system=None):
    from dense_search import chunk_filename
    from hybrid_search import search_all, BM25_INDEX_DIR

    if method not in ("hybrid", "reranker", "stage2", "stage3", "lambdamart"):
        raise ValueError("지원하지 않는 검색 방식입니다.")
    if top_k < 1:
        raise ValueError("top_k는 1 이상이어야 합니다.")
    if method == "lambdamart" and top_k > 10:
        raise ValueError("lambdamart top_k는 10 이하이어야 합니다.")

    if method == "lambdamart":
        if search_system is None:
            search_system = load_search_system(method)
        return retrieve_all_lambdamart(questions, top_k, search_system)

    if isinstance(search_system, LambdaMARTSearchSystem):
        raise ValueError("No-CE 검색 자산은 lambdamart 모드에서만 사용합니다.")
    if search_system is None:
        if not (BM25_INDEX_DIR / "params.index.json").is_file():
            raise FileNotFoundError("Hybrid BM25 인덱스가 없습니다.")
        search_system = load_search_system()

    from reranker_search import load_reranker, rerank_candidates, get_chunk_text

    if method in ("stage2", "stage3"):
        from constraint_retrieval import retrieve_all_stage2
        return retrieve_all_stage2(
            questions=questions,
            top_k=top_k,
            search_system=search_system,
            stage3_light=(method == "stage3"),
        )

    embedding_model, faiss_index, bm25_index, chunks = search_system
    reranker = load_reranker() if method == "reranker" else None
    start = time.perf_counter()
    results = search_all(embedding_model, faiss_index, bm25_index, questions)
    hybrid_rankings = [result[2] for result in results]

    if reranker is None:
        selected = [
            [
                {"row_id": row_id, "score": result[3][row_id]}
                for row_id in result[2][:top_k]
            ]
            for result in results
        ]
    else:
        reranked = rerank_candidates(reranker, questions, hybrid_rankings, chunks)
        selected = [items[:top_k] for items in reranked]

    documents_by_question = []
    for items in selected:
        documents = []
        for item in items:
            row_id = item["row_id"]
            chunk = chunks[row_id]
            documents.append({
                "row_id": row_id,
                "chunk_id": chunk.get("chunk_id"),
                "filename": chunk_filename(chunk),
                "text": get_chunk_text(chunk),
                "score": float(item["score"]),
            })
        documents_by_question.append(documents)

    return documents_by_question, time.perf_counter() - start

# endregion


# region 관련 문서 검색

def retrieve_documents(question, embedding_model, faiss_index, bm25_index, chunks, method, top_k):
    if method == "lambdamart":
        raise ValueError('For lambdamart use retrieve_all([question], "lambdamart", top_k)')
    search_system = (embedding_model, faiss_index, bm25_index, chunks)
    documents_by_question, _ = retrieve_all(
        questions=[question],
        method=method,
        top_k=top_k,
        search_system=search_system,
    )
    return documents_by_question[0]

# endregion


# region RAG 프롬프트 생성

def build_rag_prompt(question, documents, prompt_config):
    contexts = "\n\n".join(
        f"Document {index}\n"
        f"Source: {document['filename']}\n"
        f"Content:\n{document['text']}"
        for index, document in enumerate(documents, start=1)
    )
    user_prompt = prompt_config["user_template"].format(question=question, contexts=contexts)
    return [
        {"role": "system", "content": prompt_config["system"]},
        {"role": "user", "content": user_prompt},
    ]

# endregion


# region Qwen RAG 답변 생성

def generate_rag_answer(model, tokenizer, generation_config, question, documents, prompt_config):
    messages = build_rag_prompt(question, documents, prompt_config)
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    input_tokens = inputs["input_ids"].shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        outputs = model.generate(**inputs, generation_config=generation_config)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    generation_seconds = time.perf_counter() - start

    generated_tokens = outputs[0, input_tokens:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    return answer, generation_seconds, input_tokens

# endregion


# region RAG 실행

def run_rag(question, method, top_k, config_path=None, *, retrieval_only=False):
    config_path = Path(config_path) if config_path is not None else PROJECT_DIR / "configs/rag/v3.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if method == "stage3" and config.get("guardrails", {}).get("enabled", False):
        # Stage2 and existing RAG modes remain unchanged.
        config["guardrails"] = dict(config["guardrails"])
        config["guardrails"].setdefault("judge_mode", "strict")

    retry_top_k = (top_k if retrieval_only else
                   int(config.get("guardrails", {}).get("retry_top_k", top_k)))
    if retry_top_k < top_k:
        raise ValueError("guardrails.retry_top_k must be >= top_k")
    if method == "lambdamart" and retry_top_k > 10:
        raise ValueError("lambdamart retry_top_k must be <= 10")

    search_system = load_search_system(method)

    search_start = time.perf_counter()
    documents_by_question, _ = retrieve_all(
        questions=[question], method=method, top_k=retry_top_k,
        search_system=search_system,
    )
    documents = documents_by_question[0]
    search_seconds = time.perf_counter() - search_start

    print("\n[Retrieved Documents]")
    for rank, document in enumerate(documents, start=1):
        print(f"\n[Rank {rank}]")
        print("Filename:", document["filename"])
        print("Chunk ID:", document["chunk_id"])
        print("Score:", round(document["score"], 4))
        if "constraint_reasons" in document:
            print("Retrieval Signals:", document["constraint_reasons"])
        print("Text:", document["text"][:300])

    if retrieval_only:
        print("\n[Retrieval Smoke]")
        print("Retriever:", method)
        print("Retrieved Documents:", len(documents))
        print("Search Seconds (including method initialization):", round(search_seconds, 3))
        print("Generation: Not executed")
        if method == "lambdamart":
            print("CrossEncoder Inference: Not executed")
        if len(documents) != top_k:
            raise RuntimeError(f"Expected {top_k} documents, got {len(documents)}")
        if len({d['chunk_id'] for d in documents}) != len(documents):
            raise RuntimeError("Duplicate retrieved chunk ID")
        print("Retrieval Smoke: OK")
        return

    model, tokenizer, generation_config = load_model(config)

    if config.get("guardrails", {}).get("enabled", False):
        guarded_result = choose_guardrail_runner(config)(
            question=question,
            retrieved_documents=documents,
            model=model,
            tokenizer=tokenizer,
            generation_config=generation_config,
            prompt_config=config["prompt"],
            generate_answer=generate_rag_answer,
            top_k=top_k,
            retry_top_k=retry_top_k,
        )
        answer = guarded_result["answer"]
        generation_seconds = guarded_result["generation_seconds"]
        input_tokens = guarded_result["input_tokens"]
        print("Guardrail Status:", guarded_result["status"])
        print("Judge History:", guarded_result["judge_history"])
        print("Grounding Verification:", guarded_result["verification"])
        print("Judge Seconds:", guarded_result["judge_seconds"])
        print("Verification Seconds:", guarded_result["verification_seconds"])
    else:
        evidence_documents = select_evidence_documents(model, tokenizer, question, documents)
        if evidence_documents:
            answer, generation_seconds, input_tokens = generate_rag_answer(
                model, tokenizer, generation_config, question,
                evidence_documents, config["prompt"],
            )
        else:
            answer = ABSTAIN
            generation_seconds = 0.0
            input_tokens = 0

    print("\n[RAG Result]")
    print("Question:", question)
    print("Retriever:", method)
    print("Retrieved Documents:", len(documents))
    print("Input Tokens:", input_tokens)
    print("\nAnswer:")
    print(answer)
    print("\n[Performance]")
    print("Search Seconds:", round(search_seconds, 3))
    print("Generation Seconds:", round(generation_seconds, 3))
    print("Abstained:", answer == ABSTAIN)
    print("\nRAG Pipeline: OK")

# endregion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True, type=str)
    parser.add_argument("--retriever", choices=("hybrid", "reranker", "stage2", "stage3", "lambdamart"), default="reranker")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/rag/v3.yaml")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM generation; verify retrieval only")
    args = parser.parse_args()

    if not 1 <= args.top_k <= (10 if args.retriever == "lambdamart" else 50):
        parser.error("--top-k 범위를 확인하세요 (lambdamart: 1~10, 그 외: 1~50).")
    run_rag(args.question, args.retriever, args.top_k, args.config,
            retrieval_only=args.retrieval_only)


if __name__ == "__main__":
    main()
