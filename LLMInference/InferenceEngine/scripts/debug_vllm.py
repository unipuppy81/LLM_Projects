"""Single-request vLLM V1 debugging experiment."""
import os

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_V1"] = "1"

from vllm import LLM, SamplingParams


def make_experiment():
    llm = LLM(
        model="Qwen/Qwen2.5-1.5B-Instruct",
        dtype="float16",
        gpu_memory_utilization=0.7,
        max_model_len=2048,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    params = SamplingParams(temperature=0.0, max_tokens=5, ignore_eos=True)
    prompt = "The capital of South Korea is"
    return llm, params, prompt


def print_result(prompt, outputs):
    print("Prompt:", prompt)
    print("Output:", outputs[0].outputs[0].text)
    print("Token IDs:", outputs[0].outputs[0].token_ids)


if __name__ == "__main__":
    llm, params, prompt = make_experiment()
    outputs = llm.generate([prompt], params, use_tqdm=False)
    print_result(prompt, outputs)
