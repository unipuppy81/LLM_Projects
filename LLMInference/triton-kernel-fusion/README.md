# Triton Kernel Fusion

## 실험 목적

LLM 추론에서 인접한 GPU 연산을 하나의 Triton 커널로 융합했을 때 수치적 동등성, 실행 지연, 커널 호출 수 및 DRAM 트래픽의 변화를 검증한다. RTX 3080 Ti에서 두 연산 조합을 독립적인 마이크로벤치마크로 측정한다. 실제 모델 가중치 로딩, 전체 모델 서빙 및 정확도 벤치마크는 이 실험의 측정 범위가 아니다.

| 실험 | 연산 | 참조 구조 |
|---|---|---|
| Residual Add + RMSNorm | 잔차 덧셈 후 정규화 | Qwen2.5 Decoder의 Attention 이후 잔차 경로 |
| Q/K RMSNorm + RoPE | 헤드 단위 정규화 후 회전 위치 임베딩 | Qwen3-0.6B의 Q/K Projection 이후 경로 |

두 실험은 동일한 모델의 속도 비교가 아니다. 각 실험에서 같은 입력과 출력 규약을 갖는 분리·융합 구현을 비교한다.

## 이론 및 구현 원리

### Residual Add + RMSNorm

입력 `X`, 잔차 `R`은 `[M, H]`, 가중치 `W`는 `[H]`이다. `M`은 토큰 행 수, `H`는 은닉 차원이다.

$$Z=X+R,\qquad Y_i=\frac{Z_i}{\sqrt{\frac{1}{H}\sum_j Z_j^2+\epsilon}}W_i$$

`Z`는 입력 dtype으로 반올림하며, RMS 계산과 가중치 곱셈은 FP32로 수행하고 `Y`를 입력 dtype으로 저장한다. 두 구현 모두 `(Z, Y)`를 반환한다. 분리 커널은 `Z`를 글로벌 메모리에 기록하고 다시 읽는다. 융합 커널은 `Z`를 같은 dtype으로 반올림한 뒤 저장하면서 커널 내부에서 재사용한다. 이로써 잔차 결과의 저장은 유지하고 재로드만 없앤다.

```mermaid
flowchart LR
  X[Input X, R] --> A[Residual Add]
  A --> Z[Global Z]
  Z --> N[RMSNorm]
  N --> Y[Output Y]
  X --> F[Residual Add + RMSNorm]
  F --> Z2[Output Z]
  F --> Y2[Output Y]
```

행당 하나의 Triton 프로그램을 배치한다. `next_power_of_2(H)`를 블록 크기로 선택하고 마스킹으로 패딩 영역을 제외한다. 블록 크기 4096 이하에서는 4 warps, 그보다 크면 8 warps를 사용한다. `_normalize()`를 분리·융합 커널에서 재사용한다.

원소 수 `N=M×H`, 원소 크기 `b`를 기준으로 가중치 접근을 제외한 논리적 글로벌 메모리 접근량은 분리 구현 `5Nb`, 융합 구현 `4Nb`이다. 이론적 감소율은 20%이다. 이는 DRAM 카운터 실측값이 아니며 캐시, 접근 정렬 및 실제 하드웨어 트래픽에 따라 달라진다.

### Q/K RMSNorm + RoPE

Qwen2.5는 RMSNorm과 RoPE 사이에 Q/K Projection이 존재한다. Qwen3는 Q/K Projection 직후 각 헤드에 RMSNorm을 적용한 후 RoPE를 수행하므로 인접 연산을 직접 융합할 수 있다. 이 실험은 Qwen3의 실제 `Qwen3RMSNorm` 및 `apply_rotary_pos_emb`를 PyTorch Eager 기준 구현으로 사용한다. 모델 체크포인트는 사용하지 않는다.

```mermaid
flowchart LR
  H[Hidden states] --> Q[Q projection]
  H --> K[K projection]
  Q --> QN[Q RMSNorm + RoPE]
  K --> KN[K RMSNorm + RoPE]
  QN --> A[Attention]
  KN --> A
```

Q와 K의 합성 텐서 형상은 각각 `[M,16,128]`, `[M,8,128]`이다. 위치별 cos/sin은 `[M,128]`이며 `theta=1000000`을 사용해 측정 전에 생성한다. 가중치는 1에 가까운 합성 난수다.

$$n=\operatorname{cast}_d\left(x\left(\operatorname{mean}(x^2)+\epsilon\right)^{-1/2}\right)$$

$$u=\operatorname{cast}_d(nw),\qquad y=u\cos\theta_p+\operatorname{rotate\_half}(u)\sin\theta_p$$

RMS 계산은 FP32, 가중치 곱셈과 RoPE의 두 곱셈·덧셈은 Eager의 dtype 반올림 순서를 보존한다. Triton에서 각 곱셈 결과를 입력 dtype으로 명시적으로 변환하며 `enable_fp_fusion=False`로 FMA 결합을 제한한다. `rotate_half`는 벡터를 두 절반으로 나누어 `[-후반, 전반]`으로 회전한다. `_normalize()`는 기존 모듈에서 가져오며 `_qwen_norm()`과 `_rotate()`는 두 구현이 공유한다.

토큰·헤드마다 하나의 프로그램을 배치하고 4 warps를 사용한다. Q와 K 각각 분리 방식은 RMSNorm, RoPE 두 커널을 호출하고 융합 방식은 한 커널을 호출한다. 중간 정규화 버퍼는 융합 방식에서 필요 없다. 가중치와 cos/sin 접근을 제외하면 논리적 텐서 접근량은 입력 읽기·정규화 저장·재로드·출력 저장의 `4Nb`에서 입력 읽기·출력 저장의 `2Nb`로 감소한다. 이는 논리적 접근량이며 실제 DRAM 트래픽은 별도로 측정한다.

## 비교 및 측정 방법

| 구현 | 설명 |
|---|---|
| `torch_eager` | 각 실험의 PyTorch 기준 연산 |
| `torch_native_fp32` | `F.rms_norm`의 FP32 정규화 경로 |
| `torch_compiled` | 동일 기준 연산을 TorchInductor로 컴파일 |
| `triton_unfused_alloc` | 분리 커널, 매 호출 버퍼 할당 |
| `triton_fused_alloc` | 융합 커널, 매 호출 버퍼 할당 |
| `triton_unfused_prealloc` | 분리 커널, 버퍼 사전 할당 |
| `triton_fused_prealloc` | 융합 커널, 버퍼 사전 할당 |

입력 조건별 동일 난수 텐서를 공유한다. JIT 컴파일과 50회 워밍업은 본 측정에서 제외하고, 20회씩 10라운드로 나누어 구현 순서를 무작위로 교차 측정한다. 각 호출의 CUDA Event 경과 시간을 μs 단위로 수집한다. `P50`은 중앙값, `P95`는 정렬 표본에서 선형 보간한 95백분위수이다. Speedup은 `P50(Unfused)/P50(Fused)`이다. CUDA Graphs는 사용하지 않으며 호스트 제출 간격의 영향을 포함할 수 있다.

수치 검증은 `torch.allclose`의 `|actual-reference| ≤ atol + rtol×|reference|` 및 최대 절대 오차, RMSE를 사용한다. 잔차 출력과 분리·융합 출력은 `torch.equal`로 직접 비교한다. 이는 수치적 원소 일치 검사이며 비트 패턴을 비교하는 검사는 아니다. FP32/FP16/BF16의 `rtol=atol`은 각각 `2e-6`, `2e-3`, `1e-2`이다.

Nsight Systems는 CUDA Profiler API와 NVTX를 통해 워밍업 이후의 커널 호출 수 및 실행 시간을 추적한다. Nsight Compute는 대표 BF16 입력 두 크기에서 `dram__bytes_read.sum`, `dram__bytes_write.sum`, `gpu__time_duration.sum`을 측정한다. Nsight Compute의 커널별 값을 연산 단위로 합산하고 3회 반복으로 평균한다.

## 프로젝트 구성

| 경로 | 내용 |
|---|---|
| [ENVIRONMENT.md](ENVIRONMENT.md) | 실측 환경 및 설정 |
| [RESULTS.md](RESULTS.md) | 결과, 그래프 및 기술적 분석 |
| [constraints.txt](constraints.txt) | 실제 공유 가상환경의 pip freeze |
| [scripts/check_environment.py](scripts/check_environment.py) | Triton 실행 검증 |
| [scripts/kernel_fusion.py](scripts/kernel_fusion.py) | 잔차 연산, Triton 커널, 수치 검증 |
| [scripts/benchmark_fusion.py](scripts/benchmark_fusion.py) | 잔차 벤치마크 및 공통 측정·저장 함수 |
| [scripts/profile_fusion.py](scripts/profile_fusion.py) | 잔차 연산 프로파일링 |
| [scripts/benchmark_norm_rope.py](scripts/benchmark_norm_rope.py) | Q/K 커널, 수치 검증, 벤치마크 및 프로파일링 |
| [scripts/profile_norm_rope_ncu.sh](scripts/profile_norm_rope_ncu.sh) | Q/K Nsight Compute 실행 및 CSV 추출 보조 스크립트 |
| [analysis/analyze.py](analysis/analyze.py) | CSV·JSON 검증, 집계 재계산 및 PNG 생성 |
| `results/` | 원본 로그, CSV, JSON, NCU/NSYS 리포트 및 SQLite |
| `results/derived/` | 분석 스크립트가 생성한 집계 데이터 |
| `images/` | 실측 데이터 기반 PNG |

## 재현 방법

VS Code + WSL2의 프로젝트 루트에서 기존 PyTorch/Triton 환경을 활성화한다. 원본 측정 파일을 보호하려면 별도 복사본에서 `results/`를 새로 구성한다. 벤치마크 스크립트는 기존 출력 디렉터리가 있으면 중단하며, 수치 검증 스크립트는 같은 이름의 파일을 덮어쓸 수 있다. 전력 제한 및 라이브러리 버전은 [ENVIRONMENT.md](ENVIRONMENT.md)를 참고한다.

```bash
python scripts/check_environment.py
python scripts/kernel_fusion.py
python scripts/benchmark_fusion.py
```

Q/K 실험에서 기본 TorchInductor 설정의 수치 실패를 재현할 때는 `--mode check`를 실행한다. 기본 설정의 실패 기록은 별도로 보존한다. 최종 수치 검증 및 성능 측정에는 중간 정밀도 변환 보존 옵션을 적용한다.

```bash
TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1 python scripts/benchmark_norm_rope.py --mode check
TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1 python scripts/benchmark_norm_rope.py --mode benchmark
```

Nsight Systems 프로파일링은 BF16, M=1·4096, 20회 반복을 사용한다.

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi -o results/fusion_profile python scripts/profile_fusion.py
TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi -o results/norm_rope_profile python scripts/benchmark_norm_rope.py --mode profile --dtype bfloat16 --rows 1 4096 --repeats 20
```

잔차 실험의 Nsight Compute는 `profile_fusion.py`에 `--dtype bfloat16 --hidden-size 1536 --rows 1 --method triton_fused_prealloc --repeats 3`을 전달한다. `--rows`는 1·4096, `--method`는 `triton_unfused_prealloc`·`triton_fused_prealloc`을 각각 사용한다. NCU 옵션은 `--profile-from-start off --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum --export <출력 경로>`이며, 리포트에서 `ncu --import <리포트> --page raw --csv --print-units base`로 CSV를 추출한다.

Q/K 실험은 동일한 NCU 조건을 자동화한 보조 스크립트를 사용할 수 있다. 기존 리포트가 있으면 재사용한다. 보존된 GPU 원본 결과는 개별 CLI 명령으로 측정한 것이며, 이 보조 스크립트로 재실행한 결과는 아니다.

```bash
bash scripts/profile_norm_rope_ncu.sh
```

원본 결과에서 집계 및 그래프를 재생성하려면 Matplotlib이 설치된 분석 환경에서 실행한다. GPU 실행은 필요 없다.

```bash
python analysis/analyze.py
```

## 참고 자료

- [Triton 공식 튜토리얼](https://triton-lang.org/main/getting-started/tutorials/index.html)
- [PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html)
- [Qwen3-0.6B config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)
- [Transformers v4.57.3 Qwen3 구현](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py)
- [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/)
- [NVIDIA Nsight Compute](https://docs.nvidia.com/nsight-compute/)
