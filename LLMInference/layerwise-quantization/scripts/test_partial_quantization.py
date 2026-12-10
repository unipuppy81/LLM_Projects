import gc
import json
import time
import torch

from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer
from gptqmodel import GPTQModel, QuantizeConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
OUT = Path("models/smoke-layer0-int4")

DATA = (
    Path.home()
    / "llm-workspace/model-routing/data"
    / "mmlu_humaneval_routing.json"
)

if OUT.exists():
    raise FileExistsError(OUT)

rows = json.loads(DATA.read_text())["rows"]

calibration_rows = [
    r for r in rows if r["split"] == "calibration"
]

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

calibration = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": r["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for r in calibration_rows
]

assert calibration

print("Calibration:", len(calibration))
print("Dataset:", Counter(
    (r["task"], r["split"]) for r in rows
))

# Exclude layers 1~27
dynamic = {
    rf"-:.*\.{i}\..*": {}
    for i in range(1, 28)
}

config = QuantizeConfig(
    bits=4,
    group_size=128,
    sym=True,
    desc_act=True,
    lm_head=False,
    dynamic=dynamic,
)

print("\n=== Quantization ===")

model = GPTQModel.load(MODEL_ID, config)

start = time.perf_counter()

model.quantize(calibration, batch_size=1)

torch.cuda.synchronize()

print("Quantization seconds:",
      time.perf_counter() - start)

model.save(str(OUT))

del model
gc.collect()
torch.cuda.empty_cache()

print("\n=== Reload Quantized Model ===")

model = GPTQModel.load(str(OUT))

quantized_modules = []

for name, module in model.model.named_modules():
    if isinstance(
        getattr(module, "qweight", None),
        torch.Tensor,
    ):
        quantized_modules.append(name)
        print(name, type(module).__name__)

print("Quantized modules:", len(quantized_modules))

expected = {
    f"model.layers.0.{name}"
    for name in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ]
}

assert set(quantized_modules) == expected, (
    "Unexpected quantized modules"
)

print("Layer 0 only: PASS")

print("Layer 1 dtype:",
      model.model.model.layers[1]
      .self_attn.q_proj.weight.dtype)

print("\n=== Inference ===")

tokens = model.generate(
    "The capital of South Korea is",
    max_new_tokens=16,
    do_sample=False,
)[0]

print(tokenizer.decode(
    tokens, skip_special_tokens=True
))

print("GPU allocated MiB:",
      torch.cuda.memory_allocated() / 1024**2)

print("\nSMOKE TEST PASSED")
