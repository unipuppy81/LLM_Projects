import torch
from transformers import AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
).to("cuda").eval()

print("\n=== Model Architecture ===")
print("Model:", MODEL_ID)
print("Layers:", model.config.num_hidden_layers)
print("Hidden size:", model.config.hidden_size)
print("Tied embeddings:", model.config.tie_word_embeddings)

print("\n=== Layer 0 Linear Modules ===")

for name, module in model.named_modules():
    if name.startswith("model.layers.0."):
        if isinstance(module, torch.nn.Linear):
            print(name, tuple(module.weight.shape))

print("\n=== Embedding / LM Head ===")
print("Embedding:", model.model.embed_tokens.weight.shape)
print("LM Head:", model.lm_head.weight.shape)

print("Shared weight:",
      model.model.embed_tokens.weight.data_ptr()
      == model.lm_head.weight.data_ptr())

print("\n=== GPU Memory ===")
print("Allocated MiB:",
      torch.cuda.memory_allocated() / 1024**2)
print("Reserved MiB:",
      torch.cuda.memory_reserved() / 1024**2)
