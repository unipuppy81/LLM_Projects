# vLLM 실험 환경

## 하드웨어 및 소프트웨어

GPU 프로파일링 결과는 RTX 3080 Ti 환경에서 수집하였다. RTX 3060 Ti 환경은 소스 빌드 및 추론 확인 환경이며, 이번 GPU 프로파일링 결과에는 포함되지 않는다.

| 항목 | 프로파일링 환경 | 추가 소스 빌드 환경 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti | NVIDIA GeForce RTX 3060 Ti |
| VRAM | 12 GiB | 8 GiB |
| Compute Capability | 8.6 | 8.6 |
| OS | WSL2 / Ubuntu 22.04 | WSL2 / Ubuntu 22.04 |
| WSL 가용 RAM / Swap | 약 15 GiB / 4 GiB | 약 15 GiB / 4 GiB |
| Python | 3.10.12 | 3.10.12 |
| CUDA Toolkit | 12.8.2 | 12.8.2 |
| PyTorch | 2.8.0+cu128 | 2.8.0+cu128 |
| Transformers | 4.57.3 | 4.57.3 |
| vLLM | 0.10.2 V1 | 0.10.2 V1 |
| Nsight Systems | 2024.6.2 / 2025.6.3 | 2024.6.2 |
| Nsight Compute | 2025.1.1 | 2025.1.1 |

Nsight Systems 2024.6.2에서는 CUDA API는 수집되었으나 GPU Kernel 기록이 누락되었다. 2025.6.3 추가 설치 후 별도의 CUPTI 설정 변경 없이 GPU Kernel 기록을 수집하였다. 다른 구성 요소는 변경하지 않았다.

## 소스 빌드 설정

| 항목 | 값 |
|---|---|
| Repository | `https://github.com/vllm-project/vllm` |
| Tag | `v0.10.2` |
| Commit | `01efc7ef781391e744ed08c3292817a773d654e6` |
| 설치 방식 | Editable source build (`pip install -e .`) |
| 빌드 옵션 | `--no-build-isolation --no-deps` |
| CMake Build Type | `RelWithDebInfo` |
| CUDA_HOME | `/usr/local/cuda-12.8` |
| CUDA Architecture | `8.6` |
| MAX_JOBS | RTX 3080 Ti: 3 / RTX 3060 Ti: 2 |
| NVCC_THREADS | 1 |

두 환경에서 소스 빌드 후 Python 모듈과 native extension import 및 텍스트 생성을 확인하였다. 소스 빌드에 사용한 원본 패키지 및 실행 환경은 위의 버전으로 고정하였다.

## 추론 설정

| 항목 | 값 |
|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Architecture | `Qwen2ForCausalLM` |
| Decoder Layers / Hidden Size | 28 / 1536 |
| dtype | FP16 (`float16`) |
| Quantization | None |
| Attention Backend | FlashAttention |
| Tensor / Pipeline / Data Parallel Size | 1 / 1 / 1 |
| GPU Memory Utilization | 0.7 |
| Max Model Length | 2048 |
| Chunked Prefill | Enabled (`max_num_batched_tokens=8192`) |
| Prefix Cache | Disabled |
| CUDA Graph | Disabled (`enforce_eager=True`) |
| Speculative Decoding | None |
| Temperature | 0.0 |
| Max Output Tokens | 5 |
| Ignore EOS | True |
| VLLM_USE_V1 | 1 |
| VLLM_ENABLE_V1_MULTIPROCESSING | 0 |
| Prompt | `The capital of South Korea is` |

## GPU 메모리 할당 (RTX 3080 Ti)

| 항목 | 측정값 |
|---|---:|
| 모델 가중치 | 2.8876 GiB |
| Peak Activation | 1.41 GiB |
| KV Cache | 4.09 GiB |
| KV Cache Token Capacity | 153,024 |
| CUDA Graph 메모리 | 0.0 GiB |
| 최대 이론적 동시 요청 수 (2048 tokens/request) | 74.72 |

## 프로파일링 설정

| 항목 | 값 |
|---|---|
| Nsight Systems 실행 파일 | `/opt/nvidia/nsight-systems/2025.6.3/bin/nsys` |
| Trace | `cuda,nvtx,osrt` |
| CPU Sampling / Context Switch | `none` / `none` |
| 전체 실행 수집 | 초기화, 워밍업, 추론 포함 |
| 추론 구간 수집 | `--capture-range=cudaProfilerApi --capture-range-end=stop` |
| 단계별 구간 | NVTX `Prefill`, `Decode` |
| 통계 | `cuda_gpu_kern_sum`, `cuda_api_sum`, `cuda_gpu_mem_time_sum`, `cuda_gpu_mem_size_sum`, `nvtx_gpu_proj_sum`, `nvtx_kern_sum` |

WSL 환경에서 `pin_memory=False`가 적용되었으며 FlashInfer가 설치되지 않아 관련 Sampling은 PyTorch 기본 구현으로 대체된다. 본 측정은 Eager Mode에서 수행한 단회 프로파일링으로, 서비스 환경의 성능 벤치마크와 구분한다.
