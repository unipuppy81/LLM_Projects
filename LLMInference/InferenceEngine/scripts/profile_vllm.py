"""CUDA Profiler API capture of the inference interval only."""
# Set the vLLM environment before importing torch/vLLM via the shared script.
from debug_vllm import make_experiment, print_result
import torch


if __name__ == "__main__":
    llm, params, prompt = make_experiment()
    # Exclude model initialization, KV cache allocation, and initialization warmup.
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        outputs = llm.generate([prompt], params, use_tqdm=False)
        torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()
    print_result(prompt, outputs)
