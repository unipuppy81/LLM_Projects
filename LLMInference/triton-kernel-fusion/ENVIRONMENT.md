# 실험 환경

## 하드웨어 및 운영체제

| 항목 | 실제 확인값 |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti |
| GPU Architecture / Compute Capability | Ampere / 8.6 |
| VRAM | 12,288 MiB (12 GiB) |
| L2 Cache | 6 MiB (NCU device attribute) |
| SM 수 | 80 (NCU device attribute) |
| GPU Power Limit | 200 W |
| GPU Index | 0 |
| Host OS | Windows, PowerShell 5.1 |
| Guest OS | Ubuntu 22.04.5 LTS, WSL2 x86_64 |
| Linux Kernel | 6.18.58.1-microsoft-standard-WSL2 |
| Windows NVIDIA Driver | 610.88 |
| WSL nvidia-smi | 610.57.01 |
| 드라이버 표시 CUDA UMD | 13.3 |
| CUDA Toolkit / nvcc | 12.8 / 12.8.93 |
| CUDA Runtime (PyTorch) | 12.8 |
| Nsight Systems | 2025.6.3.541 |
| Nsight Compute | 2025.1.1.0 |

드라이버 표시 CUDA 버전과 Toolkit 및 PyTorch Runtime 버전은 별개의 항목이다. GPU 전력 제한 200 W는 실험 전 Windows/WSL의 `nvidia-smi`로 확인했다. 보존된 [nvidia-smi 원본](results/nvidia-smi.txt)은 54°C, 32W, 1,575 MiB 사용 및 GPU 사용률 3%인 단일 스냅샷이다. 이 값은 벤치마크의 최대 메모리, 평균 전력 또는 GPU 사용률이 아니다. CPU 모델, 호스트 RAM 용량, 실험 중 GPU 클럭과 온도 시계열은 기록되지 않았다.

## 소프트웨어 환경

기존 공유 가상환경 `~/llm-workspace/.venv`를 재사용했다. 독립 가상환경 추가 생성 또는 실험용 라이브러리 재설치는 하지 않았다.

| 항목 | 실제 버전 |
|---|---|
| Python | 3.10.12 |
| PyTorch | 2.8.0+cu128 |
| Triton | 3.4.0 |
| Transformers | 4.57.3 |
| NumPy | 2.2.6 |
| CUDA Runtime 패키지 | nvidia-cuda-runtime-cu12 12.8.90 |

[constraints.txt](constraints.txt)는 기존 가상환경 전체의 `pip freeze` 기록이며, 최소 의존성 목록이 아니다. PyTorch의 freeze 표기는 `2.8.0`이나 실행 로그 및 메타데이터에는 `2.8.0+cu128`이 기록되어 있다. vLLM editable 설치 항목 등 공유 환경의 다른 실험 의존성도 그대로 포함되어 있다. 분석 및 그래프 생성은 GPU 실험 환경과 별도로 Matplotlib 3.10.8을 사용했으며 [analysis/requirements.txt](analysis/requirements.txt)에 기록했다.

## 측정 설정

| 변수 | Residual Add + RMSNorm | Q/K RMSNorm + RoPE |
|---|---|---|
| Precision | FP32, FP16, BF16 | FP32, FP16, BF16 |
| Token Rows M | 1, 16, 128, 512, 2048, 4096 | 동일 |
| 차원 | Hidden Size 1536, 4096, 8192 | Head Dim 128 |
| Q/KV Heads | 해당 없음 | 16 / 8 |
| RoPE Theta | 해당 없음 | 1000000 |
| 입력 | 연속 메모리 난수 X/R/W | 연속 token-major Q/K, batch=1, 합성 weight, cos/sin 사전 계산 |
| Random Seed | 42 | 42 |
| RMSNorm Epsilon | 1e-6 | 1e-6 |
| Warm-up | 50 | 50 |
| 측정 반복 | 200/구현/조건 | 200/구현/조건 |
| 교차 측정 묶음 | 20 | 20 |
| 측정 도구 | CUDA Event | CUDA Event |
| CUDA Graphs | 미사용 | 미사용 |
| TorchInductor | fullgraph=True, dynamic=False | 동일 |
| Precision Cast 보존 | 별도 활성화 기록 없음 | TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1 (최종 측정) |
| Triton FMA | 명시적 제한 없음 | enable_fp_fusion=False |
| Nsight Systems | BF16, H=1536, M=1·4096, 20회 | BF16, D=128, M=1·4096, 20회 |
| Nsight Compute | BF16, M=1·4096, 사전 할당, 3회 | 동일 |

Nsight Compute는 GPU 성능 카운터 접근 권한이 필요하다. WSL2 호스트 NVIDIA 제어판에서 접근 권한을 허용한 뒤 측정에 성공했다. 초기 권한 오류는 대화에 기록되었으나 원본 압축의 해당 로그는 성공 실행 로그로 교체되어 있다. NCU는 기본 캐시 및 클럭 제어 조건을 사용하므로 일반 벤치마크와 환경이 완전히 동일하지 않다. 실제 전력 소비량은 별도 측정하지 않았다.

## 원본 환경 기록

- [Triton 환경 검증 로그](results/environment_check.log)
- [nvidia-smi 스냅샷](results/nvidia-smi.txt)
- [잔차 벤치마크 메타데이터](results/benchmark/metadata.json)
- [Q/K 벤치마크 메타데이터](results/norm_rope_benchmark/metadata.json)
- [TorchInductor 정밀도 보존 설정](results/norm_rope_benchmark/inductor_config.txt)
