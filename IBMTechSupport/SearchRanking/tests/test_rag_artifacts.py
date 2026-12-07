"""6-7: audit saved 6-5/6-6 results, without running the models again.
Place in IBMTechSupport/SearchRanking/tests/ and run explicitly with pytest.
This is a development-result integrity test, not a held-out quality test.
"""
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]
RANKING = PROJECT / "SearchRanking"
sys.path.insert(0, str(PROJECT / "scripts"))
from evaluate.common import score_predictions

METHODS = ("stage3", "lambdamart")
SCOPES = {"rag_full": 106, "rag_profile": 12}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@pytest.fixture(scope="module")
def artifacts():
    dataset = PROJECT / "data/processed/val_106.json"
    records = read_json(dataset)
    assert len(records) == 106 == len({r["id"] for r in records})
    outputs = {}
    for scope in SCOPES:
        for method in METHODS:
            folder = RANKING / "results" / scope / method
            outputs[scope, method] = (read_json(folder / "metrics.json"),
                                      read_jsonl(folder / "predictions.jsonl"))
    return records, sha256(dataset), outputs


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("method", METHODS)
def test_prediction_integrity(artifacts, scope, method):
    records, dataset_hash, outputs = artifacts
    metrics, rows = outputs[scope, method]
    count = SCOPES[scope]
    assert len(rows) == count == metrics["total"]
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == count
    assert ids == metrics["question_ids"]
    assert metrics["retriever"] == method
    assert metrics["dataset_sha256"] == dataset_hash
    selected = [r for r in records if r["id"] in set(ids)]
    assert ids == [r["id"] for r in selected]
    # Use the same metric implementation as the existing evaluator.
    recomputed = score_predictions(selected, [dict(r) for r in rows],
                                   metrics["dataset"], metrics["batch_size"])
    for key in ("total", "answerable", "impossible", "exact_match_percent",
                "token_f1_percent", "abstention_rate_percent", "false_refusal_rate_percent"):
        assert recomputed[key] == metrics[key], key
    assert dict(Counter(r["guardrails"]["status"] for r in rows)) == metrics["guardrail_status_counts"]
    assert metrics["generation_device"].startswith("cuda")
    assert metrics["faiss_runtime_threads"] == 1
    retry_k = metrics["config"]["guardrails"]["retry_top_k"]
    for r in rows:
        docs = r["retrieved_documents"]
        assert isinstance(docs, list) and len(docs) <= retry_k
        chunk_ids = [d["chunk_id"] for d in docs]
        assert all(chunk_ids) and len(set(chunk_ids)) == len(chunk_ids), r["id"]
        assert all(isinstance(d["text"], str) and d["text"].strip() and
                   math.isfinite(d["score"]) for d in docs), r["id"]
        assert math.isfinite(r["answer_stage_seconds"]) and r["answer_stage_seconds"] >= 0


@pytest.mark.parametrize("scope", SCOPES)
def test_paired_conditions(artifacts, scope):
    _, _, outputs = artifacts
    a, _ = outputs[scope, "stage3"]
    b, _ = outputs[scope, "lambdamart"]
    assert a["question_ids"] == b["question_ids"]
    assert a["shared_assets"] == b["shared_assets"]
    def fixed_config(m):
        cfg = dict(m["config"])
        cfg["retrieval"] = {k: v for k, v in cfg["retrieval"].items() if k != "method"}
        return cfg
    assert fixed_config(a) == fixed_config(b)
    assert a["generation_dtype"] == b["generation_dtype"]
    assert a["crossencoder_backend"] == "stage4_local_raw_logits"
    assert a["crossencoder_model_sha256"]
    assert b["crossencoder_backend"] is None


def test_corpus_alignment(artifacts):
    _, _, outputs = artifacts
    # Only keep referenced rows in memory; Stage3 expands text, so its
    # output text is not required to equal the original chunk verbatim.
    needed = {}
    for (_, method), (_, rows) in outputs.items():
        for r in rows:
            for d in r["retrieved_documents"]:
                index = d["row_id"]
                assert isinstance(index, int) and index >= 0
                needed.setdefault(index, []).append((method, d))
    assert needed, "No retrieved documents in the saved evaluations"
    corpus = RANKING / "datasets/corpus_chunks.jsonl"
    baseline = read_json(RANKING / "results/baseline.json")
    assert sha256(corpus) == baseline["corpus_sha256"]
    assert sha256(RANKING / "datasets/corpus_faiss_pca192_hnsw_m32.index") == baseline["hnsw_sha256"]
    with corpus.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i not in needed:
                continue
            chunk = json.loads(line)
            for method, d in needed.pop(i):
                assert d["chunk_id"] == chunk["chunk_id"], i
                if method == "lambdamart":
                    assert d["text"] == chunk["text"], i
            if not needed:
                break
    assert not needed, "Retrieved row IDs outside corpus"


@pytest.mark.parametrize("method", METHODS)
def test_profile_samples(artifacts, method):
    _, _, outputs = artifacts
    m, _ = outputs["rag_profile", method]
    p = m["profile"]
    assert p["questions"] == 12 and p["repeats"] == 2
    assert p["seed"] == 42 and p["warmups_per_phase"] == 2
    search, answer = p["search_samples_seconds"], p["answer_samples_seconds"]
    assert len(search) == len(answer) == 24
    for name, samples in (("search_request_latency", search),
                          ("answer_stage_latency", answer),
                          ("phase_sum_latency", [a+b for a,b in zip(search, answer)])):
        values = sorted(x*1000 for x in samples)
        assert all(math.isfinite(x) and x >= 0 for x in values)
        stats = p[name]
        assert stats["count"] == len(values)
        def percentile(q):
            pos = (len(values)-1)*q
            lo, hi = math.floor(pos), math.ceil(pos)
            return values[lo] + (values[hi]-values[lo])*(pos-lo)
        for key, value in (("mean_ms", sum(values)/len(values)),
                           ("p50_ms", percentile(.5)), ("p95_ms", percentile(.95)),
                           ("max_ms", values[-1])):
            assert stats[key] == pytest.approx(value)
    for name in ("search_peak_cuda", "answer_peak_cuda"):
        peak = p[name]
        assert 0 < peak["allocated_gib"] <= peak["reserved_gib"]
        assert math.isfinite(peak["reserved_gib"])
    assert math.isfinite(p["peak_process_rss_gib"]) and p["peak_process_rss_gib"] > 0


# 6-8: explicit opt-in to preserve the lightweight 6-7 suite.
REFACTOR = pytest.mark.skipif(os.environ.get("RAG_REFACTOR_CHECK") != "1",
                               reason="Set RAG_REFACTOR_CHECK=1 for 6-8 checks")


def assert_same_retrieval(expected, actual, question_id):
    assert len(expected) == len(actual), question_id
    for before, after in zip(expected, actual):
        for key in ("row_id", "chunk_id", "filename", "text"):
            assert before[key] == after[key], (question_id, key)
        assert after["score"] == pytest.approx(before["score"], rel=1e-6, abs=1e-7), question_id


@REFACTOR
def test_refactor_live_retrieval(artifacts, monkeypatch):
    """Run 106 search requests plus a repeat, not Qwen generation."""
    import torch
    import faiss
    import dense_search as dense
    import rag_pipeline as rag

    assert torch.cuda.is_available(), "Use the same CUDA environment as 6-5"
    records, _, outputs = artifacts
    metrics, old_rows = outputs["rag_full", "lambdamart"]
    assert [r["id"] for r in records] == [r["id"] for r in old_rows]
    top_k = metrics["config"]["guardrails"]["retry_top_k"]
    calls = []
    original = rag._load_no_ce_booster

    def tracked(system):
        calls.append(1)
        return original(system)

    monkeypatch.setattr(rag, "_load_no_ce_booster", tracked)
    prior_threads = faiss.omp_get_max_threads()
    monkeypatch.setattr(dense, "FAISS_THREADS", 1)
    try:
        system = rag.load_search_system("lambdamart")
        faiss.omp_set_num_threads(1)
        actual, _ = rag.retrieve_all([r["question"] for r in records], "lambdamart", top_k,
                                     search_system=system)
        assert len(actual) == len(old_rows) == 106
        for old, docs in zip(old_rows, actual):
            assert_same_retrieval(old["retrieved_documents"], docs, old["id"])
        repeat, _ = rag.retrieve_all([records[0]["question"]], "lambdamart", top_k,
                                     search_system=system)
        assert_same_retrieval(actual[0], repeat[0], records[0]["id"])
        assert len(calls) == 1, "Booster validation/loading must occur once per system"
        print("Search parity: 106/106; repeat parity: OK; model setup: 1")
    finally:
        faiss.omp_set_num_threads(prior_threads)


@REFACTOR
def test_refactor_profile(artifacts):
    """Compare the new profile to the original without overwriting it."""
    records, dataset_hash, outputs = artifacts
    before, old_rows = outputs["rag_profile", "lambdamart"]
    folder = RANKING / "results/rag_profile_refactored/lambdamart"
    after = read_json(folder / "metrics.json")
    rows = read_jsonl(folder / "predictions.jsonl")
    for key in ("question_ids", "shared_assets", "config", "generation_device",
                "generation_dtype", "faiss_runtime_threads", "dataset_sha256", "retriever"):
        assert before[key] == after[key], key
    p0, p1 = before["profile"], after["profile"]
    for key in ("questions", "repeats", "seed", "warmups_per_phase", "gpu_name",
                "torch_version", "cuda_runtime"):
        assert p0[key] == p1[key], key
    assert len(rows) == len(old_rows) == 12
    assert [r["id"] for r in rows] == [r["id"] for r in old_rows] == after["question_ids"]
    for old, new in zip(old_rows, rows):
        assert_same_retrieval(old["retrieved_documents"], new["retrieved_documents"], old["id"])
    assert after["dataset_sha256"] == dataset_hash
    selected = [r for r in records if r["id"] in set(after["question_ids"])]
    recomputed = score_predictions(selected, [dict(r) for r in rows], after["dataset"], after["batch_size"])
    for key in ("total", "answerable", "impossible", "exact_match_percent", "token_f1_percent",
                "abstention_rate_percent", "false_refusal_rate_percent"):
        assert after[key] == recomputed[key], key
    for key in ("search_samples_seconds", "answer_samples_seconds"):
        assert len(p1[key]) == 24
        assert all(math.isfinite(x) and x >= 0 for x in p1[key])
    for key in ("search_peak_cuda", "answer_peak_cuda"):
        assert 0 < p1[key]["allocated_gib"] <= p1[key]["reserved_gib"]
    assert math.isfinite(p1["peak_process_rss_gib"]) and p1["peak_process_rss_gib"] > 0
    same_answers = sum(a["prediction"] == b["prediction"] for a, b in zip(old_rows, rows))
    print(f"Profile search parity: 12/12; exact prediction parity: {same_answers}/12")
    for metric in ("search_request_latency", "answer_stage_latency", "phase_sum_latency"):
        print(f"{metric}: before={p0[metric]} | after={p1[metric]}")
    print(f"Peak RAM GiB: {p0['peak_process_rss_gib']} -> {p1['peak_process_rss_gib']}")
