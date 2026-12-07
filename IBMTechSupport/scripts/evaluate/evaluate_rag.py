"""Existing RAG evaluator with optional paired SearchRanking evaluation.

Run via python -m evaluate.evaluate_rag (IBMTechSupport/scripts on PYTHONPATH).
The shared-assets experiment keeps the generator, prompts and guardrails fixed.
"""
import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import yaml

from load_base_model import load_model
from .common import score_predictions, save_jsonl, save_json, report, check_output
from rag_pipeline import generate_rag_answer, retrieve_all, load_search_system, lambdamart_asset_paths
from rag_guardrails_per_document import choose_guardrail_runner

PROJECT_DIR = Path(__file__).resolve().parents[2]
RANKING_ROOT = PROJECT_DIR / "SearchRanking"


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_shared_assets(dataset_path):
    baseline_path = RANKING_ROOT / "results" / "baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    corpus, index, bm25_dir = lambdamart_asset_paths()
    # The reused 120-question benchmark has its own recorded dataset hash.
    # Do not modify the development baseline or relax corpus/index checks.
    test120_path = PROJECT_DIR / "data/processed/test_fresh_120.json"
    expected_dataset_sha = (
        "b8258ce0fede666ac1b7714c6c3b2c83a41950e29bc8ca7215bcd560bf76ab34"
        if dataset_path.resolve() == test120_path.resolve()
        else baseline["dataset_sha256"]
    )
    if sha256(dataset_path) != expected_dataset_sha:
        raise ValueError(f"Shared evaluation dataset mismatch: {dataset_path}")
    for path, key in ((corpus, "corpus_sha256"), (index, "hnsw_sha256")):
        if sha256(path) != baseline[key]:
            raise ValueError(f"Shared evaluation asset mismatch: {path}")
    from retrieval_config import load_retrieval_config
    current = load_retrieval_config()
    for section in ("bm25", "dense", "hybrid", "reranker"):
        if current[section] != baseline["config"][section]:
            raise ValueError(f"Shared retrieval configuration mismatch: {section}")
    import dense_search as dense
    # BM25 index/PCA identity is recorded independently of the original manifest.
    assets = {"baseline_sha256": sha256(baseline_path),
              "dataset_sha256": expected_dataset_sha,
              "corpus_sha256": baseline["corpus_sha256"],
              "hnsw_sha256": baseline["hnsw_sha256"],
              "pca_sha256": sha256(dense.PCA_MODEL_PATH),
              "bm25_files": {str(p.relative_to(bm25_dir)): sha256(p)
                             for p in sorted(bm25_dir.rglob("*")) if p.is_file()},
              "retrieval_config": current,
              "stage2_selected_config_sha256": sha256(PROJECT_DIR / "configs/rag/retrieval_stage2_selected.yaml")}
    if not assets["bm25_files"]:
        raise ValueError("Missing BM25 index")
    print("Shared Evaluation Assets: OK", flush=True)
    return assets


def smoke_records(records):
    """First answerable and first impossible in dataset order; not a quality test."""
    indices = [next((i for i, r in enumerate(records) if r["is_impossible"] is flag), None)
               for flag in (False, True)]
    if any(i is None for i in indices):
        raise ValueError("Smoke requires both answerable and impossible records")
    return [records[i] for i in sorted(indices)]


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def peak_rss_gib():
    """OS process peak resident memory (Windows peak working set)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize / 1024**3
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / (1024**3 if sys.platform == "darwin" else 1024**2)
    except ImportError:
        return None


def latency_summary(seconds):
    """Linear-interpolated percentiles, in milliseconds."""
    values = sorted(float(x) * 1000 for x in seconds)
    if not values or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("Invalid latency samples")
    def percentile(q):
        i = (len(values) - 1) * q
        low, high = math.floor(i), math.ceil(i)
        return values[low] + (values[high] - values[low]) * (i - low)
    return {"count": len(values), "mean_ms": sum(values) / len(values),
            "p50_ms": percentile(.5), "p95_ms": percentile(.95), "max_ms": values[-1]}


def select_profile_records(records, count, seed=42):
    """Fixed proportional sample, independent of predictions and retrieval scores."""
    if not 2 <= count <= len(records):
        raise ValueError("Profile question count must be between 2 and dataset size")
    rng = random.Random(seed)
    answerable = [r for r in records if not r["is_impossible"]]
    impossible = [r for r in records if r["is_impossible"]]
    if not answerable or not impossible:
        raise ValueError("Profile requires both classes")
    n = max(1, count - len(impossible), min(len(answerable), count - 1,
                                           round(count * len(answerable) / len(records))))
    selected = rng.sample(answerable, n) + rng.sample(impossible, count - n)
    ids = {r["id"] for r in selected}
    return [r for r in records if r["id"] in ids]


def cuda_peaks(device):
    if device.type != "cuda":
        return None
    synchronize(device)
    return {"allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            "reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3}


def profile_search(questions, retrieve, device, repeats):
    """Warm up the loaded search system, then time the actual one-query API.

    Per-call validation/booster loading/evidence expansion inside the existing
    retrieval functions remain part of request latency. Cold shared-system
    and CrossEncoder loading are outside these timings.
    """
    for question in questions[:2]:
        retrieve([question])
        synchronize(device)
    timings, first_docs, internal_seconds = [], [], 0.0
    for repeat in range(repeats):
        print(f"[Profile Search] Repeat {repeat + 1}/{repeats}", flush=True)
        for i, question in enumerate(questions):
            synchronize(device)
            started = time.perf_counter()
            result, elapsed = retrieve([question])
            synchronize(device)
            timings.append(time.perf_counter() - started)
            internal_seconds += elapsed
            if len(result) != 1:
                raise RuntimeError("Profile retrieval row count mismatch")
            if repeat == 0:
                first_docs.append(result[0])
            elif [d["chunk_id"] for d in result[0]] != [d["chunk_id"] for d in first_docs[i]]:
                raise RuntimeError(f"Profile retrieval IDs changed at question {i + 1}")
    return first_docs, internal_seconds, timings


def validate_crossencoder_checkpoint(model_path, recorded_hashes):
    """Compare portable file names and actual checkpoint bytes, not download caches."""
    model_path = Path(model_path)

    def normalize(name):
        return name.replace("\\", "/")

    def relevant(name):
        return not name.startswith(".cache/") and name.split("/")[-1] != ".DS_Store"

    expected = {}
    for name, digest in recorded_hashes.items():
        name = normalize(name)
        if relevant(name):
            if name in expected and expected[name] != digest:
                raise ValueError(f"Conflicting Stage4 hashes: {name}")
            expected[name] = digest
    required = {"config.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json"}
    if not required.issubset(expected):
        raise ValueError(f"Incomplete Stage4 checkpoint manifest: {sorted(required - expected.keys())}")
    actual = {}
    for path in sorted(model_path.rglob("*")):
        name = path.relative_to(model_path).as_posix()
        if relevant(name) and path.is_file():
            actual[name] = sha256(path)
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    changed = sorted(name for name in expected.keys() & actual.keys()
                     if expected[name] != actual[name])
    if missing or extra or changed:
        raise ValueError(
            "Local base CrossEncoder does not match Stage4 checkpoint: "
            f"missing={missing}; extra={extra}; SHA256 mismatch={changed}"
        )
    return actual


class LocalLogitReranker:
    """Stage 4 단일-logit 경로를 기존 Stage3 predict 인터페이스에 연결한다."""

    def __init__(self):
        ranking_scripts = str(RANKING_ROOT / "scripts")
        if ranking_scripts not in sys.path:
            sys.path.insert(0, ranking_scripts)
        from train_reranker import load_model as load_crossencoder, forward_pairs, MODEL_PATH, MAX_LENGTH
        from retrieval_config import load_retrieval_config
        config = load_retrieval_config()["reranker"]
        if config["model"].split("/")[-1] != MODEL_PATH.name or int(config["max_length"]) != MAX_LENGTH:
            raise ValueError("Stage4 CrossEncoder configuration mismatch")
        manifest = json.loads((RANKING_ROOT / "results/reranker_comparison.json").read_text(encoding="utf-8"))
        self.model_hashes = validate_crossencoder_checkpoint(
            MODEL_PATH, manifest["model_hashes"]["base"]
        )
        # Stage 4에서 검증된 MPS 경로를 Mac에서 사용하고 FP32를 명시한다.
        self.device = torch.device("cuda" if torch.cuda.is_available() else
                                   "mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer, self.model = load_crossencoder(self.device)
        self.model.float().eval()
        self.forward_pairs = forward_pairs
        with torch.inference_mode():
            for name, param in self.model.named_parameters():
                if not torch.isfinite(param).all().item():
                    raise RuntimeError(f"Non-finite CrossEncoder parameter: {name}")
        print(f"Stage4 Local CrossEncoder: {MODEL_PATH.name} | Device: {self.device} | "
              f"Dtype: {self.model.dtype} | SHA256: OK | Parameters Finite: OK", flush=True)

    def predict(self, pairs, *, batch_size, show_progress_bar=False, convert_to_numpy=True):
        import numpy as np
        if not pairs or batch_size < 1 or not convert_to_numpy:
            raise ValueError("Nonempty pairs, positive batch_size and numpy output required")
        scores = []
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start:start + batch_size]
                rows = [{"query": q, "document": d} for q, d in batch]
                logits, inputs = self.forward_pairs(self.model, self.tokenizer, rows, self.device)
                if tuple(logits.shape) != (len(batch),) or not torch.isfinite(logits).all().item():
                    raise RuntimeError(f"Invalid raw CrossEncoder logits: batch={start}, "
                                       f"expected={(len(batch),)}, actual={tuple(logits.shape)}, "
                                       f"finite={int(torch.isfinite(logits).sum().item())}/{logits.numel()}, "
                                       f"nan={int(torch.isnan(logits).sum().item())}, "
                                       f"inf={int(torch.isinf(logits).sum().item())}, "
                                       f"device={self.device}, dtype={self.model.dtype}, "
                                       f"input_shape={tuple(inputs['input_ids'].shape)}")
                scores.extend(logits.float().cpu().tolist())
        result = np.asarray(scores, dtype=np.float32)
        if result.shape != (len(pairs),) or not np.isfinite(result).all():
            raise RuntimeError(f"Invalid CrossEncoder output: expected={len(pairs)}, actual={result.shape}")
        print(f"CrossEncoder Raw Logits: {len(result)}/{len(pairs)} | Finite: OK", flush=True)
        return result


def create_predictions(records, config, *, shared_assets=False, faiss_threads=None, profile_repeats=0):
    method = config["retrieval"]["method"]
    top_k = int(config["retrieval"]["top_k"])
    guardrails = config.get("guardrails", {})
    guarded = bool(guardrails.get("enabled", False))
    retry_top_k = int(guardrails.get("retry_top_k", top_k)) if guarded else top_k
    if not 1 <= top_k <= retry_top_k:
        raise ValueError("Invalid retrieval top_k/retry_top_k")
    if method == "lambdamart" and retry_top_k > 10:
        raise ValueError("LambdaMART supports at most 10 retrieved documents")
    guardrail_runner = choose_guardrail_runner(config) if guarded else None
    questions = [record["question"] for record in records]
    profile_device = None
    search_samples = []
    answer_samples = []
    search_gpu_peak = None
    answer_gpu_peak = None
    if profile_repeats:
        # is_available() does not necessarily initialize CUDA's allocator.
        # Initialize the selected CUDA device before resetting peak counters.
        torch.cuda.init()
        device_index = torch.cuda.current_device()
        profile_device = torch.device("cuda", device_index)
        # A real allocation initializes per-device allocator statistics.
        probe = torch.empty(1, device=profile_device, dtype=torch.float32)
        synchronize(profile_device)
        del probe
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device_index)
        print(f"Profile CUDA Ready: {profile_device} | "
              f"{torch.cuda.get_device_name(device_index)}", flush=True)
    start = time.perf_counter()
    runtime_threads = None
    crossencoder_backend = None
    crossencoder_hashes = None
    crossencoder_device = None
    crossencoder_dtype = None
    if shared_assets:
        import dense_search as dense
        import faiss
        # Override only the runtime variable, not the frozen YAML or its cached dict.
        configured_threads = dense.FAISS_THREADS
        try:
            if faiss_threads is not None:
                dense.FAISS_THREADS = faiss_threads
            search_system = load_search_system("lambdamart")
        finally:
            dense.FAISS_THREADS = configured_threads
        # Validate corpus alignment for both arms, not just the No-CE arm.
        bm25_index, chunks = search_system[2:]
        retriever, tokenizer_index, row_map = bm25_index
        if not chunks or len(retriever.corpus) != len(row_map) or len(row_map) != len(chunks):
            raise ValueError("Shared BM25 corpus length mismatch")
        for i, chunk in enumerate(chunks):
            if (row_map[chunk["chunk_id"]] != i or
                any(retriever.corpus[i][k] != chunk[k] for k in ("chunk_id", "filename", "text"))):
                raise ValueError(f"Shared BM25 alignment mismatch: row={i}")
        # Existing retrieval API accepts a plain tuple for the legacy retrievers.
        system = search_system if method == "lambdamart" else tuple(search_system)
        load_seconds = time.perf_counter() - start
        if faiss_threads is not None:
            faiss.omp_set_num_threads(faiss_threads)
        runtime_threads = int(faiss.omp_get_max_threads())
        if faiss_threads is not None and runtime_threads != faiss_threads:
            raise RuntimeError("FAISS runtime thread override failed")
        print(f"FAISS Runtime Threads: {runtime_threads} | YAML: {configured_threads}", flush=True)
        if method == "stage3":
            # 기존 Stage3 검색/제약/문서 확장 정책은 그대로 사용한다.
            # CrossEncoder.predict 래퍼만 검증된 Stage4 raw-logit 경로로 교체한다.
            from constraint_retrieval import retrieve_all_stage2, load_selected_config
            if not load_selected_config()["selected"]["reranker_enabled"]:
                raise ValueError("Stage3 comparison requires its configured CrossEncoder")
            reranker = LocalLogitReranker()
            crossencoder_backend = "stage4_local_raw_logits"
            crossencoder_hashes = reranker.model_hashes
            crossencoder_device = str(reranker.device)
            crossencoder_dtype = str(reranker.model.dtype)
            if faiss_threads is not None:
                faiss.omp_set_num_threads(faiss_threads)
            def retrieve_stage3(batch):
                return retrieve_all_stage2(batch, retry_top_k, search_system=system,
                                           reranker=reranker, stage3_light=True)
            if profile_repeats:
                docs, retrieval_seconds, search_samples = profile_search(
                    questions, retrieve_stage3, profile_device, profile_repeats)
            else:
                docs, retrieval_seconds = retrieve_stage3(questions)
            synchronize(reranker.device)
            del retrieve_stage3, reranker
        else:
            if profile_repeats:
                docs, retrieval_seconds, search_samples = profile_search(
                    questions, lambda batch: retrieve_all(batch, method, retry_top_k, search_system=system),
                    profile_device, profile_repeats)
            else:
                docs, retrieval_seconds = retrieve_all(questions, method, retry_top_k, search_system=system)
        if profile_repeats:
            search_gpu_peak = cuda_peaks(profile_device)
        del system, search_system, bm25_index, retriever, row_map, chunks, tokenizer_index, chunk
        gc.collect()
        if crossencoder_device == "mps":
            torch.mps.empty_cache()
        if profile_repeats:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(profile_device)
    else:
        docs, retrieval_seconds = retrieve_all(questions, method, retry_top_k)
        load_seconds = None
    retrieval_wall_seconds = time.perf_counter() - start
    if len(docs) != len(records):
        raise RuntimeError("Retrieval row count mismatch")
    for record, documents in zip(records, docs):
        ids = [d["chunk_id"] for d in documents]
        if len(ids) != len(set(ids)) or not all(ids):
            raise ValueError(f"Invalid retrieved IDs: {record['id']}")
        if len(documents) > retry_top_k:
            raise ValueError(f"Too many retrieved documents: {record['id']}")
    print(f"Retrieval Complete: {len(docs)}/{len(records)}", flush=True)
    model_start = time.perf_counter()
    model, tokenizer, generation_config = load_model(config)
    device = model.device
    synchronize(device)
    model_load_seconds = time.perf_counter() - model_start
    if device.type == "cuda" and not profile_repeats:
        torch.cuda.reset_peak_memory_stats(device)
    rows = []
    generation_seconds = judge_seconds = verification_seconds = total_input_tokens = 0
    guardrail_counts = Counter()
    # Warmups are not scored or timed in the summary. Keep only first-pass
    # predictions; all measured repeats contribute to latency distributions.
    sequence = ([( -1, i) for i in range(min(2, len(records)))] if profile_repeats else [])
    sequence += [(repeat, i) for repeat in range(profile_repeats or 1) for i in range(len(records))]
    for repeat, i in sequence:
        index = i + 1
        record, documents = records[i], docs[i]
        synchronize(device)
        started = time.perf_counter()
        if guarded:
            result = guardrail_runner(question=record["question"], retrieved_documents=documents,
                                      model=model, tokenizer=tokenizer,
                                      generation_config=generation_config, prompt_config=config["prompt"],
                                      generate_answer=generate_rag_answer, top_k=top_k, retry_top_k=retry_top_k)
            answer, seconds, input_tokens = result["answer"], result["generation_seconds"], result["input_tokens"]
            if repeat == 0:
                judge_seconds += result["judge_seconds"]
                verification_seconds += result["verification_seconds"]
                guardrail_counts[result["status"]] += 1
            guardrail_data = {"status": result["status"], "judge_history": result["judge_history"],
                              "verification": result["verification"],
                              "used_chunk_ids": [d.get("chunk_id") for d in result["used_documents"]],
                              "candidate_answer": result["candidate_answer"]}
        else:
            answer, seconds, input_tokens = generate_rag_answer(model, tokenizer, generation_config,
                                      record["question"], documents, config["prompt"])
            guardrail_data = None
        synchronize(device)
        answer_stage_seconds = time.perf_counter() - started
        if not isinstance(answer, str):
            raise TypeError(f"Invalid answer: {record['id']}")
        if profile_repeats:
            if repeat >= 0:
                answer_samples.append(answer_stage_seconds)
            label = "Warmup" if repeat < 0 else f"Repeat {repeat + 1}/{profile_repeats}"
            print(f"[Profile Answer] {label}: {index}/{len(records)}", flush=True)
        if repeat != 0:
            continue
        generation_seconds += seconds
        total_input_tokens += input_tokens
        rows.append({"id": record["id"], "question": record["question"],
                     "reference_answer": record["answer"], "is_impossible": record["is_impossible"],
                     "prediction": answer, "retrieved_documents": documents, "input_tokens": input_tokens,
                     "answer_stage_seconds": answer_stage_seconds,
                     **({"guardrails": guardrail_data} if guarded else {})})
        status = f" | {guardrail_data['status']}" if guarded else ""
        print(f"Generated: {index}/{len(records)}{status}", flush=True)
    if profile_repeats:
        answer_gpu_peak = cuda_peaks(device)
    rss = peak_rss_gib()
    stats = {"retrieval_seconds": round(retrieval_seconds, 3),
             "retrieval_load_seconds": load_seconds,
             "faiss_runtime_threads": runtime_threads,
             "crossencoder_backend": crossencoder_backend,
             "crossencoder_model_sha256": crossencoder_hashes,
             "crossencoder_device": crossencoder_device,
             "crossencoder_dtype": crossencoder_dtype,
             "retrieval_wall_seconds": retrieval_wall_seconds,
             "generation_model_load_seconds": model_load_seconds,
             "generation_seconds": round(generation_seconds, 3),
             "answer_stage_total_seconds": sum(r["answer_stage_seconds"] for r in rows),
             "avg_input_tokens": round(total_input_tokens / len(records), 1),
             "generation_device": str(device), "generation_dtype": str(model.dtype),
             "peak_gpu_memory_gb": (round(torch.cuda.max_memory_allocated(device) / 1024**3, 3)
                                    if device.type == "cuda" else None),
             "peak_process_rss_gib": rss,
             "mps_allocated_end_gib": (torch.mps.current_allocated_memory() / 1024**3 if device.type == "mps" else None)}
    if guarded:
        stats.update({"guardrails_enabled": True, "judge_mode": guardrails.get("judge_mode", "strict"),
                      **({"top5_recheck": True, "top5_recheck_method": guardrails.get("top5_recheck_method", "verbatim")}
                         if guardrails.get("top5_recheck") else {}),
                      **({"answerability_prompt_sha256": guardrails["answerability_prompt_sha256"],
                          "retrieval_config_sha256": guardrails["retrieval_config_sha256"]}
                         if guardrails.get("judge_mode") == "per_document_v3" else {}),
                      "judge_seconds": round(judge_seconds, 3), "verification_seconds": round(verification_seconds, 3),
                      "guardrail_status_counts": dict(guardrail_counts)})
    if profile_repeats:
        if len(search_samples) != len(answer_samples) or len(search_samples) != len(records) * profile_repeats:
            raise RuntimeError("Profile sample count mismatch")
        stats["profile"] = {
            "repeats": profile_repeats, "warmups_per_phase": min(2, len(records)),
            "seed": 42, "questions": len(records),
            "gpu_name": torch.cuda.get_device_name(profile_device),
            "torch_version": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "search_request_latency": latency_summary(search_samples),
            "answer_stage_latency": latency_summary(answer_samples),
            "phase_sum_latency": latency_summary([a + b for a, b in zip(search_samples, answer_samples)]),
            "search_peak_cuda": search_gpu_peak, "answer_peak_cuda": answer_gpu_peak,
            "peak_process_rss_gib": rss,
            "search_samples_seconds": search_samples, "answer_samples_seconds": answer_samples,
            "notes": ["Request timings use the existing one-question retrieval API with shared assets loaded; per-call validation and setup inside the retrieval function are included.",
                      "Phase-sum latency is search plus answer for matching question/repeat, not a directly timed end-to-end request; model load is excluded.",
                      "CUDA peaks include loading and warmups, report PyTorch allocator allocated/reserved only; not total GPU memory.",
                      "Process RSS is lifetime peak, not a stage-specific measure. Predictions/quality and answer_stage_total_seconds describe first measured pass only.",
                      "Profile subset is not a full-validation peak or an independent quality test."]}
    return rows, stats


def run(args):
    config = load_config(args.config)
    if args.profile:
        if args.smoke or not args.shared_ranking_assets or args.retriever not in ("stage3", "lambdamart") or args.device != "cuda" or not torch.cuda.is_available():
            raise ValueError("--profile requires CUDA, explicit stage3/lambdamart, --shared-ranking-assets, and no --smoke")
        if args.profile_repeats < 2:
            raise ValueError("--profile-repeats must be >= 2")
    if args.faiss_threads is not None:
        if args.faiss_threads < 1 or not args.shared_ranking_assets:
            raise ValueError("--faiss-threads requires a positive integer and --shared-ranking-assets")
    if args.retriever:
        config["retrieval"]["method"] = args.retriever
    if args.device:
        config["model"]["device"] = args.device
    if (args.retriever or args.smoke or args.shared_ranking_assets or args.device) and args.output_dir is None:
        raise ValueError("Use --output-dir for an overridden evaluation")
    dataset_path = PROJECT_DIR / config["dataset"]["path"]
    records = json.loads(dataset_path.read_text(encoding="utf-8"))
    expected = config["dataset"]["expected_count"]
    if len(records) != expected or not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Dataset count or IDs mismatch")
    assets = validate_shared_assets(dataset_path) if args.shared_ranking_assets else None
    if args.smoke:
        records = smoke_records(records)
    elif args.profile:
        records = select_profile_records(records, args.profile_questions)
    output_dir = PROJECT_DIR / (args.output_dir or config["output"]["directory"])
    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "metrics.json"
    check_output(predictions_path)
    check_output(metrics_path)
    print(f"[RAG {'Profile' if args.profile else 'Smoke' if args.smoke else 'Evaluation'}] Retriever: {config['retrieval']['method']} | Questions: {len(records)}", flush=True)
    rows, performance = create_predictions(records, config, shared_assets=args.shared_ranking_assets,
                                           faiss_threads=args.faiss_threads,
                                           profile_repeats=args.profile_repeats if args.profile else 0)
    metrics = score_predictions(records, rows, "clean", config["inference"]["batch_size"])
    metrics.update({"retriever": config["retrieval"]["method"], "top_k": config["retrieval"]["top_k"],
                    "scope": "paired profile subset; not quality evaluation" if args.profile else "two-question smoke; not quality evaluation" if args.smoke else "reused 120-question benchmark; not independent test" if dataset_path.resolve() == (PROJECT_DIR / "data/processed/test_fresh_120.json").resolve() else "development evaluation; not independent test",
                    "question_ids": [r["id"] for r in records], "dataset_sha256": sha256(dataset_path),
                    "shared_assets": assets, "config": {k: v for k, v in config.items() if k != "output"},
                    **performance})
    save_jsonl(predictions_path, rows)
    if args.shared_ranking_assets:
        save_json(metrics_path, metrics)
        print("\n[RAG Results]")
        for key in ("retriever", "total", "answerable", "impossible", "exact_match_percent",
                    "token_f1_percent", "abstention_rate_percent", "false_refusal_rate_percent",
                    "guardrail_status_counts", "retrieval_wall_seconds", "answer_stage_total_seconds",
                    "peak_process_rss_gib", "generation_device", "generation_dtype"):
            print(f"{key}: {metrics.get(key)}")
        if args.profile:
            print("\n[Latency / Memory Profile]")
            for key in ("questions", "repeats", "search_request_latency", "answer_stage_latency", "phase_sum_latency", "search_peak_cuda", "answer_peak_cuda", "peak_process_rss_gib"):
                print(f"{key}: {metrics['profile'][key]}")
        print("Predictions:", predictions_path)
        print("Metrics:", metrics_path)
    else:
        report(metrics, metrics_path)
    print("RAG Profile: OK" if args.profile else "RAG Smoke: OK" if args.smoke else "RAG Evaluation: OK", flush=True)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="RAG 성능 평가")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "configs/rag/v1.yaml")
    parser.add_argument("--retriever", choices=("hybrid", "reranker", "stage2", "stage3", "lambdamart"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--shared-ranking-assets", action="store_true")
    parser.add_argument("--faiss-threads", type=int, help="Runtime-only FAISS OpenMP thread count for shared assets")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Paired warm CUDA latency/memory profile")
    parser.add_argument("--profile-questions", type=int, default=12)
    parser.add_argument("--profile-repeats", type=int, default=2)
    parser.add_argument("--output-dir", type=Path)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
