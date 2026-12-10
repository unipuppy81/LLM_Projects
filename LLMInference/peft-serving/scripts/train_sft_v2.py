"""Paired Unsloth BF16 LoRA / NF4 QLoRA SFT; no RAG or test access."""
import argparse
import hashlib
import json
import math
from importlib.metadata import version
import time
from pathlib import Path

from unsloth import FastLanguageModel  # must precede transformers / peft
import torch
from datasets import Dataset
from huggingface_hub import snapshot_download
from transformers import BitsAndBytesConfig, DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

ROOT = Path(__file__).resolve().parents[1]
REPO = "unsloth/Qwen2.5-1.5B-Instruct"
MAX_LEN = 1024
SEED = 42
EXPECTED = {
    "train_clean_ver2.json": (548, 548, "e219212d32442ed13c0847b2c0712b19dcb3f360d1c38eb8c35e13178f792aba"),
    "val_106.json": (106, 77, "51740842406b7f8e6814dc5a57c57d09da4b72fc0c94e62b430e8cf8ccfb45ae"),
}
GIB = 1024**3


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_rows(name):
    raw = (ROOT / "data" / name).read_bytes()
    total, answerable, expected_hash = EXPECTED[name]
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_hash:
        raise RuntimeError(f"Dataset hash mismatch: {name}: {digest}")
    rows = json.loads(raw)
    valid = [r for r in rows if r["is_impossible"] is False]
    if len(rows) != total or len(valid) != answerable:
        raise RuntimeError(f"Dataset count mismatch: {name}")
    return valid


def encode(rows, tokenizer):
    result = []
    for row in rows:
        q, a = row["question"], row["answer"]
        if not q.strip() or not a.strip():
            raise ValueError(f"Empty question/answer: {row['id']}")
        prompt = [{"role": "user", "content": q}]
        full = prompt + [{"role": "assistant", "content": a}]
        prefix = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        text = tokenizer.apply_chat_template(full, tokenize=False, add_generation_prompt=False)
        prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids[:len(prefix_ids)] != prefix_ids:
            raise ValueError(f"Chat token prefix mismatch: {row['id']}")
        # Qwen's assistant turn ends with im_end; exclude any trailing newline.
        end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        try:
            stop = ids.index(end, len(prefix_ids)) + 1
        except ValueError as exc:
            raise ValueError(f"Missing assistant EOS: {row['id']}") from exc
        ids = ids[:stop]
        if not len(prefix_ids) < len(ids) <= MAX_LEN:
            raise ValueError(f"Invalid sequence length {len(ids)}: {row['id']}")
        result.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                       "labels": [-100] * len(prefix_ids) + ids[len(prefix_ids):]})
    print(f"Encoded {len(result)} rows; max length {max(len(r['input_ids']) for r in result)}", flush=True)
    return Dataset.from_list(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["lora", "qlora"], required=True)
    p.add_argument("--smoke", action="store_true", help="Two optimizer steps, separate output")
    p.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8], default=8,
                   help="Physical train batch size; gradient accumulation is disabled")
    args = p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 GPU required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("This comparison requires a single visible CUDA GPU")
    set_seed(SEED)
    # Lock the already downloaded, dense checkpoint across both methods.
    config = ROOT / "configs" / "sft_base_snapshot.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    if config.exists():
        locked = json.loads(config.read_text(encoding="utf-8"))
        if locked["repo"] != REPO:
            raise RuntimeError("Unexpected locked model repo")
        base = Path(locked["path"])
    else:
        base = Path(snapshot_download(REPO, local_files_only=True)).resolve()
        locked = {"repo": REPO, "revision": base.name, "path": str(base)}
        if not base.is_dir() or not list(base.glob("*.safetensors")):
            raise RuntimeError("Dense cached checkpoint not found")
        write_json(config, locked)
    if not base.is_dir() or not list(base.glob("*.safetensors")):
        raise RuntimeError("Locked model snapshot missing")
    print("Base snapshot:", base, flush=True)
    tag = f"{args.method}_b{args.batch_size}" + ("_smoke" if args.smoke else "")
    out = ROOT / "results" / tag
    adapter = ROOT / "adapters" / tag
    if out.exists() or adapter.exists():
        raise FileExistsError(f"Run output already exists: {out} or {adapter}; preserve or rename before retry")
    out.mkdir(parents=True)
    quantized = args.method == "qlora"
    kwargs = {}
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(base), max_seq_length=MAX_LEN, dtype=torch.bfloat16,
        load_in_4bit=quantized, use_exact_model_name=True,
        local_files_only=True, **kwargs,
    )
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t
    base_vram = torch.cuda.memory_allocated() / GIB
    if bool(getattr(model, "is_loaded_in_4bit", False)) != quantized:
        raise RuntimeError("Unexpected actual quantization state")
    if quantized:
        qc = model.config.quantization_config
        qc = qc.to_dict() if hasattr(qc, "to_dict") else qc
        if qc.get("bnb_4bit_quant_type") != "nf4" or not qc.get("bnb_4bit_use_double_quant") or "bfloat16" not in str(qc.get("bnb_4bit_compute_dtype")):
            raise RuntimeError(f"Unexpected quantization config: {qc}")
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Missing padding token")
    train = encode(read_rows("train_clean_ver2.json"), tokenizer)
    val = encode(read_rows("val_106.json"), tokenizer)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=SEED,
    )
    model.config.use_cache = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable == 0 or any("lora_" not in n for n, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Unexpected trainable parameter set")
    model.print_trainable_parameters()
    if args.smoke:
        # Stress test the longest sequences, not merely the first short rows.
        longest = sorted(range(len(train)), key=lambda i: len(train[i]["input_ids"]), reverse=True)
        train = train.select(longest[:2 * args.batch_size])
        val = val.select(range(4))
    settings = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=1, num_train_epochs=3,
        max_steps=2 if args.smoke else -1,
        learning_rate=2e-4, warmup_steps=0, lr_scheduler_type="linear",
        optim="adamw_torch", weight_decay=0.0, max_grad_norm=1.0,
        bf16=True, fp16=False, seed=SEED, data_seed=SEED,
        gradient_checkpointing=True, prediction_loss_only=True,
        eval_strategy="epoch", eval_on_start=True,
        save_strategy="epoch" if not args.smoke else "no",
        logging_strategy="steps", logging_steps=1 if args.smoke else 5,
        logging_first_step=True, logging_nan_inf_filter=False,
        report_to="none", label_names=["labels"],
    )
    trainer = Trainer(
        model=model, args=settings, train_dataset=train, eval_dataset=val,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100),
    )
    write_json(out / "experiment.json", {
        "method": args.method, "smoke": args.smoke, "base": locked,
        "physical_batch_size": args.batch_size, "gradient_accumulation_steps": 1,
        "smoke_train_selection": "longest sequences" if args.smoke else None,
        "package_versions": {name: version(name) for name in (
            "torch", "transformers", "unsloth", "unsloth_zoo", "peft",
            "torchao", "bitsandbytes", "accelerate", "xformers", "datasets", "trl")},
        "data_sha256": {k: v[2] for k, v in EXPECTED.items()},
        "train_samples": len(train), "validation_samples": len(val),
        "max_sequence_length": MAX_LEN, "loss": "assistant tokens and EOS only",
        "rank": 16, "alpha": 32, "dropout": 0, "trainable_parameters": trainable,
        "base_load_seconds": load_s, "base_allocated_gib": base_vram,
        "training_args": json.loads(settings.to_json_string()),
    })
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t
    history = trainer.state.log_history
    for entry in history:
        for key in ("loss", "eval_loss", "train_loss", "grad_norm"):
            if key in entry and not math.isfinite(float(entry[key])):
                raise RuntimeError(f"Nonfinite {key}: {entry[key]}")
    if not math.isfinite(float(result.training_loss)):
        raise RuntimeError("Nonfinite training loss")
    metrics = {
        "training_and_eval_seconds": elapsed,
        "peak_allocated_gib_training_and_eval": torch.cuda.max_memory_allocated() / GIB,
        "peak_reserved_gib_training_and_eval": torch.cuda.max_memory_reserved() / GIB,
        "global_step": trainer.state.global_step,
        "train_loss": result.training_loss,
        "trainer_metrics": result.metrics,
        "invalid_eval_runtime_entries": [
            {"step": entry.get("step"), "eval_runtime": entry["eval_runtime"]}
            for entry in history if "eval_runtime" in entry and float(entry["eval_runtime"]) <= 0
        ],
    }
    write_json(out / "loss_history.json", history)
    write_json(out / "metrics.json", metrics)
    model.save_pretrained(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    print(json.dumps(metrics, indent=2), flush=True)
    print("SFT completed:", tag, flush=True)


if __name__ == "__main__":
    main()
