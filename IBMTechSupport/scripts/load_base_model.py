from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models" / "Qwen2.5-1.5B-Instruct"


def resolve_device(requested="auto"):
    if requested == "auto":
        requested = ("cuda" if torch.cuda.is_available() else
                     "mps" if torch.backends.mps.is_available() else "cpu")
    if requested not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported device: {requested}")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    return torch.device(requested)


def load_model(config):
    model_config = config["model"]
    inference_config = config["inference"]
    model_path = PROJECT_DIR / model_config["path"]
    dtype = getattr(torch, model_config["dtype"])
    device = resolve_device(model_config.get("device", "auto"))
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Local generation model missing: {model_path}")
    # Preserve the configured precision; do not silently change the model/dtype.
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, local_files_only=True).to(device)
    model.eval()
    generation_config = GenerationConfig(
        max_new_tokens=inference_config["max_new_tokens"],
        do_sample=inference_config["do_sample"],
        num_beams=inference_config["num_beams"],
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    print(f"Generation Device: {model.device} | Dtype: {dtype}", flush=True)
    return model, tokenizer, generation_config


def main():
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    config = {"model": {"path": str(MODEL_DIR), "dtype": "float16"},
              "inference": {"max_new_tokens": 96, "do_sample": False, "num_beams": 1}}
    model, tokenizer, generation_config = load_model(config)
    messages = [{"role": "system", "content": "You are an IBM technical support assistant. Give concise, factual answers."},
                {"role": "user", "content": "What is IBM WebSphere Application Server?"}]
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model.generate(**inputs, generation_config=generation_config)
    answer = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("Model generated an empty response")
    print("Model Device:", model.device)
    print("Model Parameters:", sum(p.numel() for p in model.parameters()))
    print("Input Tokens:", inputs["input_ids"].shape[-1])
    print("Answer:", answer)
    if model.device.type == "cuda":
        print("Peak GPU Memory GB:", torch.cuda.max_memory_allocated() / 1024**3)
    print("Base Model Load: OK")


if __name__ == "__main__":
    main()
