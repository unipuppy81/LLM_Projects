# 실험 환경

## 하드웨어 및 소프트웨어

| 항목 | 실제 설정 |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti 1장 |
| VRAM | 12 GiB (CUDA 보고 12,884,377,600 B, nvidia-smi 12,288 MiB) |
| Compute Capability | 8.6 |
| 전력 제한 | 200 W (환경 확인 시점의 nvidia-smi 값) |
| 실행 플랫폼 | WSL2, Linux 6.18.58.1-microsoft-standard-WSL2, glibc 2.35 |
| Python | 3.10.12, GCC 11.4.0 |
| 가상환경 | `~/llm-workspace/.venv` |
| PyTorch | 2.8.0+cu128 |
| PyTorch CUDA 런타임 | 12.8 |
| NVIDIA-SMI / KMD | 610.57.01 / 610.88 |
| 드라이버 보고 CUDA UMD | 13.3 (PyTorch 런타임과 구분) |
| Transformers | 4.57.3 |
| Triton | 3.4.0 |
| vLLM | 0.10.2 (설치 확인, 본 추론에는 미사용) |
| bitsandbytes | 0.46.1 (설치 확인, 양자화 미사용) |
| huggingface-hub | 0.36.2 |
| safetensors | 0.8.0 |
| datasets | 3.6.0 |
| accelerate | 미설치 |
| Nsight Systems | 2025.6.3 |

[환경 원본 JSON](results/environment.json), [패키지 목록](constraints.txt), [프로파일 명령](results/topk_profile/commands.json).

## 모델 설정

| 항목 | 실제 설정 |
|---|---|
| 모델 | `ibm-granite/granite-3.0-1b-a400m-instruct` |
| 전체 파라미터 수 | 1,334,628,352 (실제 로딩 모델의 numel 합) |
| 정밀도 | BF16, 양자화 없음 |
| 레이어 | 24 |
| Hidden Size / Expert Intermediate Size | 1024 / 512 |
| 레이어당 Expert / 기본 Top-K | 32 / 8 |
| 토큰당 Expert 활성 비율 | 25% (모델 전체 파라미터 활성 비율과 다름) |
| Attention | SDPA |
| 추론 | `eval`, `inference_mode`, Greedy, EOS 종료, KV cache |
| 최대 생성 토큰 | 16 |
| Batch Size | 1 |

근거: [라우팅 메타데이터](results/routing/metadata.json), [Top-K 메타데이터](results/topk/metadata.json), [입력 및 생성 토큰](results/routing/inputs.json). 모델 파일은 패키지에 포함하지 않고 Hugging Face 캐시를 재사용한다.

## 실험별 설정

| 실험 | 조건 | 반복 |
|---|---|---|
| 기본/결정적 Router | 실제 입력 6개, 실제 dispatch Hook | 입력별 1회씩 |
| 기본/결정적 전체 모델 벤치마크 | 같은 입력 6개, Hook 없음 | 워밍업 3 / 측정 10 |
| Top-K | Layer ID 1, M=1/16/128/512, K=1/2/4/8/16/32, seed 42 | 워밍업 10 / 측정 30, 구현별 |
| Nsight Systems | Layer ID 1, M=1/512, K=1/8/32, seed 42 | 워밍업 10 / 수집 10, 구현별 |

Top-K 및 프로파일링의 합성 입력은 원래 벤치마크의 CPU 난수 생성 순서를 유지한다. Top-K 수치 검증은 결정적 알고리즘 활성화, 성능 측정은 비활성화 상태에서 실행했다. 허용 오차는 atol=0.01, rtol=0.02이다. 두 단계 모두 `CUBLAS_WORKSPACE_CONFIG=:4096:8`을 설정했다.

결정적 전체 모델 및 Router 실험은 `torch.use_deterministic_algorithms(True, warn_only=False)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.benchmark=False`, `cudnn.deterministic=True`를 적용했다. 기본 전체 모델 실험은 스크립트에서 이 설정들을 별도로 강제하지 않았으며 외부 환경변수의 기존 값은 기록되지 않았다.

Nsight 실제 수집 옵션은 `--trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi`이다. 원본 리포트의 SQLite 변환 및 통계 추출을 수행했다. 수집 종료 상태와 스크립트 변경 이력은 [README.md](README.md)에 명시한다.

## 분석 환경

CPU 분석 환경의 NumPy, pandas, Matplotlib 버전은 [analysis/requirements.txt](analysis/requirements.txt)에 기록한다.

## 재현성 메타데이터

[모델·데이터 리비전 및 체크섬](document_metadata.json)

## 실행 및 재현

기존 CUDA BF16 환경 및 모델 캐시를 사용한다. 재현 환경은 [ENVIRONMENT.md](ENVIRONMENT.md), 측정값은 [RESULTS.md](RESULTS.md)를 참조한다. 아래 명령은 프로젝트 루트에서 실행하며 기존 결과와 분리된 작업공간을 사용한다.

```bash
python scripts/inspect_moe.py
python scripts/measure_moe_routing.py --revision ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445
python scripts/benchmark_moe.py
python scripts/check_moe_determinism.py
python scripts/check_routing_determinism.py
python scripts/benchmark_moe_topk.py
python scripts/profile_moe_topk.py
```

수집된 원본 데이터를 분석하는 데 GPU나 모델 다운로드는 필요하지 않다. 분석 환경의 NumPy, pandas, Matplotlib 요구 버전은 [analysis/requirements.txt](analysis/requirements.txt)에 분리하였다. 원본 패키지에서 아래 명령으로 그래프와 파생 통계를 다시 생성할 수 있다.

```bash
python analysis/analyze.py
```

초기 Nsight 수집은 종료 코드 143이 발생했다. 기존 리포트에서 통계를 복구하고 수집 옵션에 `--capture-range-end=stop`, `--kill=none`을 추가했다.
