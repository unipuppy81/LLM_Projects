import argparse
import faulthandler
import copy
import hashlib
import json
import sys
import time
import random

from pathlib import Path
from statistics import mean, median
from collections import Counter

import torch
import numpy as np

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig,
)
from transformers.generation.streamers import BaseStreamer
from gptqmodel import GPTQModel

ROOT = Path(__file__).resolve().parents[1]

DATA = (
    Path.home()
    / "llm-workspace/model-routing/data"
    / "mmlu_humaneval_routing.json"
)

REFERENCE = Path(
    "/mnt/c/Projects/LLM_Projects/"
    "LLMInference/ModelEvaluation/scripts"
)

sys.path.insert(0, str(REFERENCE))

import evaluate_mmlu_pro as mmlu
import evaluate_humaneval as he

MODELS = ["baseline", "early", "middle", "late", "full"]

LIMITS = {
    "mmlu_pro": 32,
    "humaneval": 512,
}

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=MODELS)
parser.add_argument("--smoke", action="store_true")
parser.add_argument("--reuse-quality", type=Path)
args = parser.parse_args()

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

raw = DATA.read_bytes()
dataset = json.loads(raw)
rows = dataset["rows"]

assert dataset["revisions"]["TIGER-Lab/MMLU-Pro"] == mmlu.REVISION

calibration = json.loads(
    (ROOT / "results/calibration.json").read_text()
)

source = calibration["model_source"]

out = ROOT / "results" / (
    f"{args.model}_smoke.json" if args.smoke
    else f"{args.model}_benchmark.json"
)

if out.exists():
    raise FileExistsError(out)

tokenizer = AutoTokenizer.from_pretrained(source)

generation = GenerationConfig.from_pretrained(source)
generation.do_sample = False
generation.temperature = 1.0
generation.top_p = 1.0
generation.top_k = 50
generation.repetition_penalty = 1.0
generation.use_cache = True

if args.model == "baseline":
    model = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch.bfloat16,
    ).to("cuda").eval()
else:
    wrapper = GPTQModel.load(
        str(ROOT / "models" / f"{args.model}-int4")
    )
    model = wrapper.model.eval()

assert all(
    p.device.type == "cuda"
    for p in model.parameters()
)

torch.cuda.synchronize()

loaded_mib = torch.cuda.memory_allocated() / 1024**2

print("Model:", args.model, flush=True)
print("Loaded MiB:", loaded_mib, flush=True)


class TokenTimer(BaseStreamer):
    def __init__(self):
        self.prompt = True
        self.times = []

    def put(self, value):
        if self.prompt:
            self.prompt = False
            return

        assert value.numel() == 1
        self.times.append(time.perf_counter())

    def end(self):
        pass


@torch.inference_mode()
def generate(prompt, limit, fixed=False):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        text,
        add_special_tokens=False,
        return_tensors="pt",
    ).to("cuda")

    n_input = inputs["input_ids"].shape[-1]

    assert n_input + limit <= 2048

    config = copy.deepcopy(generation)
    config.max_new_tokens = limit
    config.min_new_tokens = limit if fixed else 0

    timer = TokenTimer()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    output = model.generate(
        **inputs,
        generation_config=config,
        use_model_defaults=False,
        do_sample=False,
        repetition_penalty=1.0,
        streamer=timer,
        return_dict_in_generate=False,
    )

    torch.cuda.synchronize()
    end = time.perf_counter()

    peak = torch.cuda.max_memory_allocated() / 1024**2

    generated = output[0, n_input:]
    n_output = generated.numel()

    assert len(timer.times) == n_output
    assert n_output > 0

    if fixed:
        assert n_output == limit

    tpot = (
        (timer.times[-1] - timer.times[0])
        * 1000 / (n_output - 1)
        if n_output > 1 else None
    )

    return {
        "raw_response": tokenizer.decode(
            generated, skip_special_tokens=True
        ),
        "input_tokens": n_input,
        "output_tokens": n_output,
        "ttft_ms": (timer.times[0] - start) * 1000,
        "tpot_ms": tpot,
        "decode_tok_s": 1000 / tpot if tpot else None,
        "e2e_ms": (end - start) * 1000,
        "peak_allocated_mib": peak,
    }


def check_code(code, source, image_id):
    if code is None:
        return {"status": "unparsed"}

    for attempt in range(3):
        result = he.docker_check(
            code, source, image_id, 5
        )

        if result["status"] != "runner_error":
            return result

        time.sleep(2)

    raise RuntimeError(result)


test = [r for r in rows if r["split"] == "test"]

assert Counter(r["task"] for r in test) == {
    "mmlu_pro": 70,
    "humaneval": 20,
}

perf_prompts = [
    r for r in rows
    if r["split"] == "calibration"
    and r["task"] == "mmlu_pro"
    and r["input_tokens"]["1.5B"] + 128 <= 2048
][:4]

assert len(perf_prompts) == 4

if args.smoke:
    test = [
        next(r for r in test if r["task"] == task)
        for task in LIMITS
    ]
    perf_prompts = perf_prompts[:1]

image = he.image_info("python:3.12-slim")

print("Warmup", flush=True)

for q in perf_prompts:
    generate(q["prompt"], 128, fixed=True)

quality = []
performance = []

if args.reuse_quality:
    saved = json.loads(args.reuse_quality.read_text())

    assert not args.smoke
    assert saved["model"] == args.model
    assert saved["smoke"] is False
    assert saved["dataset_sha256"] == hashlib.sha256(raw).hexdigest()
    assert saved["model_source"] == source
    assert saved["docker_image"]["id"] == image["id"]

    quality = saved["quality"]

    assert len(quality) == len(test)
    assert [r["id"] for r in quality] == [r["id"] for r in test]

    print("Restored quality:", len(quality), flush=True)


def save(payload):
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(
        payload, ensure_ascii=False, indent=2
    ))
    tmp.replace(out)


def checkpoint(summary=None):
    save({
        "model": args.model,
        "smoke": args.smoke,
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "model_source": source,
        "docker_image": image,
        "loaded_mib": loaded_mib,
        "quality": quality,
        "performance": performance,
        "summary": summary,
    })


for i, q in enumerate(test[len(quality):], len(quality) + 1):
    task = q["task"]
    src = q["source"]

    result = generate(
        q["prompt"], LIMITS[task]
    )

    answer = result["raw_response"]

    if task == "mmlu_pro":
        prediction = mmlu.extract_answer(
            answer,
            len(src["options"]),
            src["options"],
        )

        result.update(
            prediction=prediction,
            correct=prediction == src["answer"],
            status="unparsed" if prediction is None else "ok",
        )
    else:
        code, mode = he.extract_code(answer, src)
        result.update(
            code=code,
            parse_mode=mode,
            **check_code(code, src, image["id"]),
        )
        result["correct"] = result["status"] == "passed"

    quality.append({
        "id": q["id"],
        "task": task,
        **result,
    })

    checkpoint()

    print(
        f"Quality {i}/{len(test)}",
        task, result["status"],
        flush=True,
    )


repeats = 1 if args.smoke else 3

for repeat in range(repeats):
    for q in perf_prompts:
        faulthandler.dump_traceback_later(60, repeat=True)
        try:
            result = generate(
                q["prompt"], 128, fixed=True
            )
        finally:
            faulthandler.cancel_dump_traceback_later()

        performance.append({
            "id": q["id"],
            "repeat": repeat,
            **result,
        })

        checkpoint()

        print(
            "Performance",
            len(performance),
            "tok/s:", result["decode_tok_s"],
            flush=True,
        )


summary = {}

for task in LIMITS:
    group = [
        r for r in quality if r["task"] == task
    ]

    summary[task] = {
        "n": len(group),
        "correct": sum(r["correct"] for r in group),
        "score_pct": mean(r["correct"] for r in group) * 100,
        "statuses": dict(Counter(r["status"] for r in group)),
    }

summary["performance"] = {
    "n": len(performance),
    "ttft_p50_ms": median(
        r["ttft_ms"] for r in performance
    ),
    "ttft_p95_ms": float(np.percentile(
        [r["ttft_ms"] for r in performance], 95
    )),
    "tpot_p50_ms": median(
        r["tpot_ms"] for r in performance
    ),
    "decode_tok_s_p50": median(
        r["decode_tok_s"] for r in performance
    ),
    "loaded_mib": loaded_mib,
    "peak_allocated_mib": max(
        r["peak_allocated_mib"]
        for r in performance + quality
    ),
}

checkpoint(summary)

print(json.dumps(summary, indent=2))
print("BENCHMARK PASSED", flush=True)
