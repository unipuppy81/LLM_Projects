# 실험 환경

## 하드웨어 및 실행 환경

| 항목 | 실측 또는 기록값 |
|---|---|
| 실행 환경 | WSL (vLLM 서버 로그의 WSL 감지 기록) |
| GPU | NVIDIA GeForce RTX 3080 Ti, 1장 |
| Compute Capability | 8.6 |
| GPU 총 메모리 | 12 GiB (12,884,377,600 bytes; CUDA 조회) |
| 초기 GPU 가용 메모리 | 11,607,736,320 bytes (약 10.81 GiB) |
| GPU 전력 제한 | 200 W |
| NVIDIA-SMI | 610.57.01 |
| KMD 드라이버 | 610.88 |
| 드라이버 CUDA UMD 표시 | 13.3 (PyTorch CUDA runtime과 구분) |
| PyTorch CUDA runtime | 12.8 |
| BF16 지원 | True |
| Python | 3.10.12, GCC 11.4.0 |
| 가상환경 | `~/llm-workspace/.venv` |
| Nsight Systems | 2025.6.3 |

근거: [environment.json](results/environment.json), [nvidia-smi.txt](results/nvidia-smi.txt), [프로파일 명령](results/profile/commands.json), 서버 로그 (`results/serving/server.log`). CPU 모델, 시스템 RAM 및 CUDA Toolkit 별도 설치 버전은 이번 원본 기록에서 확인하지 않았다.

## 라이브러리

| 패키지 | 실제 기록 버전 |
|---|---|
| torch | 2.8.0 (실행 시 `2.8.0+cu128`) |
| transformers | 4.57.3 |
| vLLM | 0.10.2 |
| triton | 3.4.0 |
| torchvision | 0.23.0 |
| Pillow | 12.3.0 |
| huggingface-hub | 0.36.2 |
| safetensors | 0.8.0 |
| xformers | 0.0.32.post1 |
| accelerate | 미설치 |
| qwen-vl-utils | 미설치 |

[constraints.txt](constraints.txt)는 실제 `pip freeze` 출력이다. 전체 의존성 잠금이나 CUDA wheel 설치 인덱스를 제공하는 파일은 아니므로 환경을 완전히 재구축하려면 동일 CUDA 빌드와 vLLM 호환성을 별도 확인해야 한다.

## 모델

| 설정 | 값 |
|---|---|
| 모델 ID | `Qwen/Qwen2.5-VL-3B-Instruct` |
| 전체 파라미터 수 | 3,754,622,976 (실제 모델 적재 결과) |
| 가중치 정밀도 | BF16 |
| Transformers Attention | SDPA |
| Vision processor (벤치마크) | Qwen2VLImageProcessorFast (`use_fast=True`) |
| 모델 캐시 | `~/.cache/huggingface/hub` |
| 공간 패치 / Spatial merge | 14 / 2 |
| 배치 / 동시 요청 | 1 |
| 생성 방식 | Greedy, 성능 요청당 16개 토큰 고정 |
| EOS ID (Transformers) | 151645, 151643 |

근거: [Smoke 결과](results/smoke/result.json), [벤치마크 설정](results/benchmark/metadata.json), [품질 설정](results/quality_check/metadata.json). 모델 가중치와 가상환경 자체는 패키지에 포함되지 않는다.

## vLLM 서버 설정

| 항목 | 실제 설정 |
|---|---|
| 엔진 | V1, 0.10.2 |
| 서버 | loopback `127.0.0.1:18080`, OpenAI 호환 Chat Completions |
| GPU Memory Utilization | 0.85 |
| Max Model Length | 2048 |
| Max Num Seqs / Max Num Batched Tokens | 1 / 2048 |
| 이미지 / 비디오 제한 | 이미지 4, 비디오 0 |
| MM processor max_pixels | 802816 |
| MM processor cache / Prefix cache | 0 GiB / 비활성화 |
| Eager / CUDA Graph | 활성 / 비활성 |
| Chunked Prefill | 활성 (서버 로그) |
| Vision Attention | xFormers (서버가 vllm-flash-attn Vision 모듈 문제로 전환했다는 로그) |
| Language Attention | Flash Attention (V1 backend 로그) |
| KV cache 용량 | 79,440 토큰, 2.73 GiB 가용 (서버 초기화 로그) |
| 서버 초기화 시 가중치 메모리 | 7.16 GiB (서버 로그) |
| 오프라인 모델 재사용 | 활성 |

[실제 서버 명령 및 측정 범위](results/serving/metadata.json), 서버 초기화 및 종료 로그 (`results/serving/server.log`)를 보존한다. KV cache 용량은 실제 최대 동시 요청 측정값이 아니며, PyTorch allocator peak와 직접 비교할 수 없다.

## 프로파일러

`nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --kill=none`을 사용한다. 워밍업은 수집 범위 밖에 있다. `cuda_gpu_kern_sum`, `cuda_api_sum`, `nvtx_gpu_proj_sum` 통계를 추출한다. [명령 원문](results/profile/commands.json), 수집 로그 (`results/profile/profile.log`), 통계 로그 (`results/profile/stats.log`)를 참조한다.

## 오프라인 분석 환경

GPU 실험과 분리된 분석 환경에서 Python 표준 라이브러리, NumPy 2.3.5, Matplotlib 3.10.8을 사용하여 원시 기록을 검증하고 그래프를 작성했다. [분석 요구사항](analysis/requirements.txt)은 원본 GPU 환경을 변경하지 않는다.

## 재현성 메타데이터

[모델·데이터 리비전 및 체크섬](document_metadata.json)

## 실행 및 재현

[환경 및 설정](ENVIRONMENT.md), [실측 결과](RESULTS.md)를 참조한다. GPU 실험은 기존 가상환경과 모델 캐시를 사용한다. 분석에는 GPU나 모델 가중치가 필요 없다.

원본 결과가 있는 이 패키지에서는 다음 명령으로 분석 통계와 PNG를 다시 생성한다. 분석용 `matplotlib`, `numpy`는 [별도 요구사항](analysis/requirements.txt)에 기록한다.

```bash
python analysis/analyze.py
```

기존 결과와 분리된 작업공간에서 아래 스크립트를 실행한다. 모델 캐시가 없으면 `inspect_vlm.py --download`를 사용하고 [재현성 메타데이터](document_metadata.json)의 모델 revision을 확인한다.

```bash
python scripts/inspect_vlm.py
python scripts/benchmark_vlm.py
python scripts/check_vlm_quality.py
python scripts/profile_vlm.py
python scripts/benchmark_vlm_serving.py
```

원본 Nsight 리포트만 재집계할 경우 `python scripts/profile_vlm.py --stats-only`를 사용한다. 이 옵션은 추가 통계 로그를 생성한다. 측정 명령과 원본 리포트는 [프로파일 설정](results/profile/commands.json)과 [프로파일 결과](results/profile/)에 보존한다.

[실험 개요](README.md) · [측정 결과](RESULTS.md)
