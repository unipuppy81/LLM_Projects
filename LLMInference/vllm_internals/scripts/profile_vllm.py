"""CUDA Profiler API로 추론 구간만 수집하는 코드."""
# 공통 스크립트를 통해 torch와 vLLM을 가져오기 전에 vLLM 환경 변수를 설정한다.
from debug_vllm import make_experiment, print_result
import torch


if __name__ == "__main__":
    llm, params, prompt = make_experiment()
    # 모델 초기화, KV 캐시 할당 및 초기화 단계의 워밍업을 측정에서 제외한다.
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        outputs = llm.generate([prompt], params, use_tqdm=False)
        torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()
    print_result(prompt, outputs)
