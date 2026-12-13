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

[환경 원본](results/environment.json), [GPU 기록](results/nvidia-smi.txt), [SGLang CUDA 검증](results/sglang_setup/cuda_check.log).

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

llama.cpp는 별도 CUDA 빌드 바이너리(버전 1, c49daff), GCC 11.4.0, CUDA device 0(SM 8.6)을 사용한다.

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

HF 가중치와 GGUF는 별도 포맷이다. GGUF 원본 revision 및 변환 방식은 기록되지 않았다. llama.cpp 모델 메타데이터의 파라미터 수는 1,543,714,304개다.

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

메모리 설정: vLLM KV 풀 264,096토큰(가용 KV 메모리 7.05 GiB), llama.cpp GPU offload 29/29 layers 및 CUDA KV 버퍼 3,808 MiB, SGLang KV 풀 188,653토큰.

실제 실행 명령과 초기·종료 GPU 스냅샷: [benchmark status](results/benchmark/status.json), [prefix cache status](results/prefix_cache/status.json). 실제 backend 근거: [vLLM 로그](results/benchmark/vllm/server.log), [llama.cpp 로그](results/benchmark/llama.cpp/server.log), [SGLang 로그](results/benchmark/sglang/server.log).

## 실행 및 재현

[실험 환경](ENVIRONMENT.md)에 기록된 공용 가상환경, 모델 캐시, llama.cpp 바이너리와 SGLang 전용 환경이 필요하다. 기존 환경을 사용하는 WSL 작업 디렉터리에서 아래 명령을 실행한다. `setup_sglang.py`는 전용 환경이 필요한 경우에만 사용한다. 스크립트는 로컬 인벤토리와 서버 검증 입력을 참조한다. 재실험은 원본 기록과 분리한 복사본에서 수행한다.

```bash
python scripts/inspect_engines.py
python scripts/check_engine_servers.py
python scripts/setup_sglang.py
python scripts/benchmark_engines.py --smoke
python scripts/benchmark_engines.py
python scripts/benchmark_prefix_cache.py --smoke
python scripts/benchmark_prefix_cache.py
```

GPU 없이 원본 집계를 검증하고 그래프를 재생성할 수 있다. 분석 의존성은 `analysis/requirements.txt`에 기록하였다.

```bash
python analysis/analyze.py
```

## 재현성 메타데이터

[모델·데이터 리비전 및 체크섬](document_metadata.json)

[실험 개요](README.md) · [측정 결과](RESULTS.md)
