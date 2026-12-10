import json
import random
from pathlib import Path
from statistics import mean

from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import HfApi, snapshot_download

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 42

out = Path("results/calibration.json")
if out.exists():
    raise FileExistsError(out)

source = snapshot_download(
    MODEL_ID, local_files_only=True
)

tokenizer = AutoTokenizer.from_pretrained(source)

data = (
    Path.home()
    / "llm-workspace/model-routing/data"
    / "mmlu_humaneval_routing.json"
)

rows = json.loads(data.read_text())["rows"]

calibration = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": r["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for r in rows
    if r["split"] == "calibration"
]

dataset_id = "Salesforce/wikitext"
revision = HfApi().dataset_info(dataset_id).sha

ds = load_dataset(
    dataset_id,
    "wikitext-2-raw-v1",
    split="train",
    revision=revision,
)

ids = []

for row in ds:
    ids.extend(tokenizer.encode(
        row["text"],
        add_special_tokens=False,
    ))

indices = random.Random(SEED).sample(
    range(len(ids) // 512), 256
)

for i in indices:
    calibration.append(tokenizer.decode(
        ids[i * 512:(i + 1) * 512],
        clean_up_tokenization_spaces=False,
    ))

lengths = [
    len(tokenizer.encode(x))
    for x in calibration
]

out.write_text(json.dumps({
    "model_source": source,
    "dataset_revision": revision,
    "seed": SEED,
    "samples": calibration,
}, ensure_ascii=False, indent=2))

print("Samples:", len(calibration))
print("Mean tokens:", mean(lengths))
print("Saved:", out)
