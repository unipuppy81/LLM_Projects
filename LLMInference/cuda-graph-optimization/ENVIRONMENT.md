# 실험 환경

## 하드웨어 및 시스템

| 항목 | 환경 |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti, 단일 GPU |
| VRAM | 12,288 MiB (`nvidia-smi`) |
| Compute Capability | 8.6 (Ampere) |
| GPU 전력 제한 | 200 W |
| 플랫폼 | WSL2, x86_64, glibc 2.35 |
| Linux 커널 | 6.18.58.1-microsoft-standard-WSL2 |
| Windows GPU 드라이버 | 610.88 |
| WSL NVIDIA-SMI | 610.57.01 |
| CUDA 드라이버 UMD | 13.3 |
| PyTorch CUDA 런타임 | 12.8 |
| Python | 3.10.12 |
| Nsight Systems | 2025.6.3.541-256337736014v0 |

GPU 명칭, 메모리, 전력 제한은 이번 [서버 상태 기록](results/cuda_graph/status.json)에서도 확인된다. OS/Python/패키지 세부 정보는 기존 엔진 비교에서 수집한 [환경 인벤토리](results/environment.json)와 [nvidia-smi 원본](results/environment_reference/nvidia-smi.txt), [SGLang CUDA 검증](results/environment_reference/sglang_setup/cuda_check.log)을 근거로 한다. 새로운 전체 환경 freeze는 수집되지 않았으며 CPU 모델 및 GUI 버전은 확정하지 않는다.

## 소프트웨어

| 항목 | vLLM 공용 환경 | SGLang 전용 환경 |
|---|---|---|
| 엔진 | 0.10.2 | 0.5.2 |
| PyTorch | 2.8.0+cu128 | 2.8.0+cu128 |
| Transformers | 4.57.3 | 4.56.1 |
| Triton | 3.4.0 | 3.4.0 |
| sgl-kernel | 해당 없음 | 0.3.9.post2 |
| FlashInfer | 해당 없음 | 0.3.1 (설치, attention은 Triton 사용) |
| 가상환경 | `~/llm-workspace/.venv` | `engine-comparison/.venv-sglang` |

[공용 freeze](constraints.txt), [SGLang freeze](results/environment_reference/sglang_setup/constraints.txt), [vLLM 버전 기록](results/environment_reference/server_check/vllm/version.txt). 소프트웨어 버전은 기존 환경 자료와 이번 서버 로그를 근거로 기록한다.

## 모델 및 서버 설정

Qwen/Qwen2.5-1.5B-Instruct, HF revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. 저장 BF16 safetensors 3,087,467,144 bytes, 실행 FP16, 양자화 없음. 모델 최대 컨텍스트 32,768, 이번 서버 컨텍스트 한도 4,352.

| 설정 | vLLM | SGLang |
|---|---|---|
| Graph OFF | `cudagraph_mode=NONE` | `--disable-cuda-graph` |
| Graph ON | `cudagraph_mode=PIECEWISE` | disable 옵션 제거 |
| 컴파일 | level 3 (양쪽 동일) | torch.compile 비활성 |
| Capture batch sizes | 1,2,4,8,16,32 | 1,2,4,8,16,24,32 (ON 로그) |
| 메모리 예산 | `--gpu-memory-utilization 0.75` | `--mem-fraction-static 0.65` |
| 최대 동시 요청 | 32 | 32 |
| Prefix Cache | OFF | OFF (Radix Cache 비활성) |
| Attention backend | FlashAttention | Triton |
| Sampling | temperature=0 | PyTorch, seed 42, temperature=0 |
| 출력 토큰 | 128 | 128 |

[vLLM ON 로그](results/cuda_graph/vllm_on/server.log)에서 CUDA Graph 메모리 0.61 GiB, [SGLang ON 로그](results/cuda_graph/sglang_on/server.log)에서 Capture 0.91초 및 추가 메모리 0.09 GB가 기록됐다. 해당 로그값은 서로 다른 메모리 측정 정의로 엔진 간 직접 비교하지 않는다. 실제 명령 및 GPU 스냅샷은 [status.json](results/cuda_graph/status.json)에 있다. Graph ON/OFF에서 같은 설정값을 유지했더라도 실제 KV 풀과 임시 버퍼 할당량까지 완전히 동일하다는 의미는 아니다.

## 프로파일러 설정

`--trace=cuda,nvtx --cuda-graph-trace=node`, 수집 시작 시 `--sample=none --cpuctxsw=none`. CPU 샘플링 및 context-switch trace는 비활성화됐으므로 CPU 전체 사용률이나 OS 스케줄링 지연을 직접 측정한 실험은 아니다. 서버 시작과 워밍업 이후 동시 요청 1개를 수집한다. 원본 실행 명령은 각 [프로파일 폴더](results/cuda_graph_profile_c1_4/)의 `commands.json`으로 확인할 수 있다.
