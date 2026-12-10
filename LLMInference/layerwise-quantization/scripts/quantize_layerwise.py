import argparse
import gc
import json
import time
import hashlib
import torch

from pathlib import Path
from gptqmodel import GPTQModel, QuantizeConfig

GROUPS = {
    "early": range(0, 9),
    "middle": range(9, 18),
    "late": range(19, 28),
    "full": range(28),
}

parser = argparse.ArgumentParser()
parser.add_argument("group", choices=GROUPS)
args = parser.parse_args()

target = set(GROUPS[args.group])

out = Path("models") / f"{args.group}-int4"

if out.exists():
    raise FileExistsError(out)

raw = Path("results/calibration.json").read_bytes()
data = json.loads(raw)

print("Experiment:", args.group)
print("Target layers:", sorted(target))
print("Calibration samples:", len(data["samples"]))
print("Calibration SHA256:",
      hashlib.sha256(raw).hexdigest())

dynamic = {
    rf"-:.*\.{i}\..*": {}
    for i in range(28)
    if i not in target
}

config = QuantizeConfig(
    bits=4,
    group_size=128,
    sym=True,
    desc_act=True,
    lm_head=False,
    dynamic=dynamic or None,
)

model = GPTQModel.load(
    data["model_source"], config
)

start = time.perf_counter()

model.quantize(
    data["samples"],
    batch_size=1,
)

torch.cuda.synchronize()

print("Quantization seconds:",
      time.perf_counter() - start)

model.save(str(out))

del model
gc.collect()
torch.cuda.empty_cache()

# Reload and verify
model = GPTQModel.load(str(out))

modules = dict(model.model.named_modules())

quantized = {
    name for name, module in modules.items()
    if isinstance(
        getattr(module, "qweight", None),
        torch.Tensor,
    )
}

projections = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]

expected = {
    f"model.layers.{i}.{p}"
    for i in target
    for p in projections
}

assert quantized == expected

for name in quantized:
    assert type(modules[name]).__name__ == \
        "MarlinQuantLinear"

for i in set(range(28)) - target:
    for p in projections:
        name = f"model.layers.{i}.{p}"
        assert modules[name].weight.dtype == \
            torch.bfloat16

embedding = model.model.model.embed_tokens.weight
head = model.model.lm_head.weight

assert embedding.dtype == torch.bfloat16
assert head.dtype == torch.bfloat16

shared = embedding.data_ptr() == head.data_ptr()

print("Shared embedding/head:", shared)

assert shared, "Embedding/head weights not tied"

print("Quantized modules:", len(quantized))
print("GPU allocated MiB:",
      torch.cuda.memory_allocated() / 1024**2)

print("Saved:", out)
print("VERIFICATION PASSED")
