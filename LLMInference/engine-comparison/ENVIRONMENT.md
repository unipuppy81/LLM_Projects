# 실험 환경

## 하드웨어 및 시스템

| 항목 | 실제 환경 |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti, 단일 GPU |
| VRAM | 12,288 MiB (`nvidia-smi`) |
| Compute Capability | 8.6 (Ampere) |
| GPU 전력 제한 | 200 W |
| Linux 메모리 | 16,250,948 kB (약 15.50 GiB) |
| Swap | 4,194,304 kB (4 GiB) |
| 플랫폼 | WSL2, x86_64, glibc 2.35 |
| Linux 커널 | 6.18.58.1-microsoft-standard-WSL2 |
| Windows GPU 드라이버 | 610.88 (KMD) |
| WSL NVIDIA-SMI | 610.57.01 |
| 드라이버 CUDA UMD | 13.3 |
| PyTorch CUDA 런타임 | 12.8 |
| Python | 3.10.12 |

근거: [environment.json](results/environment.json), [nvidia-smi.txt](results/nvidia-smi.txt), [SGLang CUDA 검증](results/sglang_setup/cuda_check.log). CPU 모델과 물리 디스크 전체 용량은 원본 환경 인벤토리에서 확인되지 않는다. WSL 내부 논리 디스크 여유량은 Windows 물리 디스크 여유량과 다르므로 실제 물리 디스크 여유량으로 사용하지 않는다.

## 소프트웨어

| 항목 | 공용 환경 / vLLM | SGLang 전용 환경 |
|---|---|---|
| 가상환경 | `~/llm-workspace/.venv` | 프로젝트 내부 `.venv-sglang` |
| PyTorch | 2.8.0+cu128 | 2.8.0+cu128 |
| Transformers | 4.57.3 | 4.56.1 |
| Triton | 3.4.0 | 3.4.0 |
| NumPy | 2.2.6 | 2.2.6 |
| Hugging Face Hub | 0.36.2 | 0.36.2 |
| vLLM | 0.10.2 | 사용하지 않음 |
| SGLang | 사용하지 않음 | 0.5.2 |
| sgl-kernel | 사용하지 않음 | 0.3.9.post2 |
| FlashInfer | 설치 기록 없음 | 0.3.1 (설치 패키지, attention backend는 Triton) |

vLLM editable 설치 commit: `01efc7ef781391e744ed08c3292817a773d654e6`.
llama.cpp는 별도 CUDA 빌드 바이너리를 실행한다. 버전 `1 (c49daff)`, GCC 11.4.0, CUDA device 0 (SM 8.6). 전체 40자리 commit과 CMake 설정은 원본 자료에 없다.

- [공용 환경 freeze](constraints.txt)
- [SGLang 환경 freeze](results/sglang_setup/constraints.txt), [설치 제약](results/sglang_setup/install_constraints.txt), [pip check](results/sglang_setup/pip_check.log): 의존성 오류 없음.
- [llama.cpp 버전](results/server_check/llama.cpp/version.txt), [vLLM 버전](results/server_check/vllm/version.txt)
- Docker는 사용하지 않았다. 환경 인벤토리의 Docker daemon 연결 시도가 실패한 것으로 기록되어 있다.

## 모델

| 항목 | vLLM / SGLang | llama.cpp |
|---|---|---|
| 모델 | Qwen/Qwen2.5-1.5B-Instruct | qwen2.5-1.5b-f16.gguf |
| 가중치 형식 | safetensors, 저장 BF16 → 실행 FP16 | GGUF F16 |
| 가중치 파일 크기 | 3,087,467,144 bytes | 3,093,668,864 bytes |
| 양자화 | 없음 | F16 파일 |
| 원본 모델 최대 컨텍스트 | 32,768 | 32,768 |

HF snapshot revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. GGUF 변환에 사용한 원본 revision 및 변환 방식은 기록되지 않았으므로 가중치의 bitwise 동일성을 보장하지 않는다. llama.cpp의 서버 모델 메타데이터에는 1,543,714,304 parameters가 기록되어 있다.

모델·바이너리 위치는 [benchmark metadata](results/benchmark/metadata.json), [local inventory](results/local_inventory.json)에 기록되어 있다.

## 실제 벤치마크 설정

| 설정 | vLLM | llama.cpp | SGLang |
|---|---|---|---|
| 실행 정밀도 | FP16 | F16 | FP16 |
| 요청별 컨텍스트 | 4,352 | 4,352 | 4,352 |
| 최대 동시 요청/슬롯 | 32 | 32 | 32 |
| 전체 컨텍스트 예약 | 엔진 KV 풀 | 139,264 (`-c`) | 엔진 KV 풀 |
| 메모리 설정 | `--gpu-memory-utilization 0.85` | `-ngl 99 -ctk f16 -ctv f16` | `--mem-fraction-static 0.75` |
| Attention backend | Flash Attention (V1 로그) | Flash Attention auto → enabled | Triton |
| CUDA Graph | `--enforce-eager` | 별도 명시 설정 없음 | `--disable-cuda-graph` |
| Prefix Cache OFF | `--no-enable-prefix-caching` | 요청 `cache_prompt=false` | `--disable-radix-cache` |
| Prefix Cache ON | `--enable-prefix-caching` | 요청 `cache_prompt=true` | `--disable-radix-cache` 제거 |
| 캐시 보고 | `--enable-prompt-tokens-details` | 서버 로그 | `--enable-cache-report` |

성능 비교는 32개 동시 요청 가능 설정으로 서버를 구동한다. 캐시 비교는 최대 동시 요청/슬롯을 1로 줄이며, llama.cpp의 전체 컨텍스트도 4,352로 줄인다. 캐시 비교의 ON/OFF는 그 외 동일 설정을 사용한다. SGLang 샘플링 backend는 `pytorch`, vLLM generation config는 `vllm`이다.

성능 비교 서버 로그에서 확인된 메모리 설정 결과: vLLM KV 풀 264,096토큰 (7.05 GiB 가용 KV 메모리), llama.cpp GPU offload 29/29 layers 및 CUDA KV 버퍼 3,808 MiB, SGLang KV 풀 188,653토큰. 엔진별 풀 크기가 다르므로 VRAM 사용량을 동일한 캐시 용량에서 비교한 값으로 해석하지 않는다.

실제 실행 명령과 초기·종료 GPU 스냅샷: [benchmark status](results/benchmark/status.json), [prefix cache status](results/prefix_cache/status.json). 실제 backend 근거: [vLLM 로그](results/benchmark/vllm/server.log), [llama.cpp 로그](results/benchmark/llama.cpp/server.log), [SGLang 로그](results/benchmark/sglang/server.log).
