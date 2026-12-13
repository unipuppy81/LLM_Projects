# 실측 결과 및 기술적 분석

## 1. 실제 Router 분포

| 항목 | 기본 | 결정적 |
|---|---:|---:|
| 입력 토큰 | 139 | 139 |
| 생성 토큰 | 96 | 95 |
| Router 호출 | 2,304 | 2,280 |
| Expert 할당 | 43,968 | 43,776 |

기본 설정은 Prefill 139토큰, Decode 90토큰이며 결정적 설정은 Prefill 139토큰, Decode 89토큰이다. Language 입력의 EOS 종료가 한 토큰 앞당겨져 결정적 설정의 할당이 192건 감소했다. 총 4,584개 Router 기록에서 Expert ID, 가중치, 토큰별 중복 및 집계의 정합성을 검증했다.

| 설정 | 구간 | 할당 | 평균 CV | 중앙 CV | 최대 CV | 미사용 Layer-Expert |
|---|---|---:|---:|---:|---:|---:|
| 기본 | prefill | 26,688 | 0.6763 | 0.6159 | 1.2194 | 3/768 |
| 기본 | decode | 17,280 | 0.5601 | 0.5164 | 1.1148 | 8/768 |
| 결정적 | prefill | 26,688 | 0.6760 | 0.6141 | 1.2175 | 3/768 |
| 결정적 | decode | 17,088 | 0.5563 | 0.5123 | 1.1128 | 9/768 |

![기본 Expert 부하 분포](images/expert_load_heatmap.png)

![기본 레이어별 불균형](images/layer_imbalance.png)

![기본 Prefill/Decode 분포 차이](images/phase_distribution_distance.png)

기본 설정에서 Prefill 평균 CV는 Decode보다 20.76% 높다. Layer ID 1과 2에서 가장 큰 CV가 관찰되고 최대 부하/평균 부하 비율은 4.0이다. 이 값은 해당 Expert가 레이어의 모든 입력 토큰에서 선택되었음을 의미한다. 기본 설정의 평균 TV distance는 0.1822, 최대 0.2293(Layer 19)이며 결정적 설정은 평균 0.1782, 최대 0.2229(Layer 8)이다. 두 구간의 토큰 집합과 토큰 수가 다르므로 분포 차이를 구간 자체의 인과 효과로 단정할 수 없다.

![결정적 Expert 부하 분포](images/deterministic/expert_load_heatmap.png)

![결정적 레이어별 불균형](images/deterministic/layer_imbalance.png)

![결정적 Prefill/Decode 분포 차이](images/deterministic/phase_distribution_distance.png)

원본: [기본 Expert 집계](results/routing/expert_counts.csv), [기본 레이어 집계](results/routing/layer_summary.csv), [결정적 Expert 집계](results/routing_deterministic/expert_counts.csv), [결정적 레이어 집계](results/routing_deterministic/layer_summary.csv).

## 2. 전체 모델 추론 성능

각 설정 60회 요청을 측정했다. 아래 값은 입력별 P50이며 PyTorch peak allocated memory는 전체 GPU 사용량과 다르다.

| 설정 | 입력 | TTFT (ms) | TPOT (ms) | 요청 (ms) | 출력 tok/s | Peak allocated (MiB) |
|---|---|---:|---:|---:|---:|---:|
| 기본 | code | 50.154 | 34.076 | 560.888 | 28.526 | 2556.87 |
| 기본 | math | 48.705 | 32.948 | 543.386 | 29.445 | 2557.24 |
| 기본 | science | 48.241 | 33.097 | 545.562 | 29.328 | 2556.24 |
| 기본 | language | 50.274 | 32.599 | 538.976 | 29.686 | 2556.99 |
| 기본 | history | 49.275 | 33.066 | 544.881 | 29.364 | 2556.37 |
| 기본 | general | 47.546 | 33.031 | 542.676 | 29.484 | 2556.11 |
| 결정적 | code | 96.189 | 53.371 | 894.941 | 17.878 | 2580.85 |
| 결정적 | math | 97.512 | 53.964 | 906.373 | 17.653 | 2581.24 |
| 결정적 | science | 98.782 | 55.751 | 934.592 | 17.120 | 2580.20 |
| 결정적 | language | 100.712 | 56.481 | 891.687 | 16.822 | 2580.98 |
| 결정적 | history | 103.715 | 57.242 | 968.548 | 16.520 | 2580.33 |
| 결정적 | general | 97.453 | 56.032 | 939.251 | 17.036 | 2580.07 |

![추론 성능 비교](images/inference_performance.png)

| 항목 (입력별 P50의 산술평균) | 기본 | 결정적 | 변화율 |
|---|---:|---:|---:|
| TTFT (ms) | 49.033 | 99.060 | +102.03% |
| TPOT (ms) | 33.136 | 55.473 | +67.41% |
| 출력 tok/s | 29.305 | 17.172 | -41.40% |

기본 설정은 생성 단계 959개, 결정적 설정은 950개를 기록했다. 60회 전체의 최대 peak allocated memory는 각각 2557.24, 2581.24 MiB이다. 결정적 설정은 처리량을 감소시키고 최초 및 후속 생성 단계 지연시간을 증가시켰다. 이 비교는 여러 결정성 설정을 함께 변경한 결과이며 특정 연산 단독 비용이 아니다.

## 3. 생성 재현성

| 입력 | 기본 고유 시퀀스 / 10회 | 결정적 고유 시퀀스 / 10회 | 기본 Router 기준 기본 일치 | 기본 Router 기준 결정적 일치 | 결정적 Router 기준 결정적 일치 |
|---|---:|---:|---:|---:|---:|
| code | 3 | 1 | 7/10 | 10/10 | 10/10 |
| math | 2 | 1 | 9/10 | 10/10 | 10/10 |
| science | 1 | 1 | 10/10 | 10/10 | 10/10 |
| language | 4 | 1 | 4/10 | 0/10 | 10/10 |
| history | 6 | 1 | 3/10 | 10/10 | 10/10 |
| general | 2 | 1 | 9/10 | 10/10 | 10/10 |

기본 설정은 1/6 입력에서 반복 생성 결과가 동일했으나 결정적 설정은 6/6에서 동일했다. 기본 Router 출력과 기본 벤치마크 일치는 42/60, 기본 Router와 결정적 벤치마크 일치는 50/60, 결정적 Router와 결정적 벤치마크 일치는 60/60이다. Hook 유무에도 동일 설정에서 생성 결과가 일치했지만, 기본 설정의 불일치가 Hook 때문인지 개별 CUDA 연산 때문인지 분리 검증한 것은 아니다.

원본: [기본 요청 집계](results/benchmark/summary.csv), [결정적 요청 집계](results/benchmark_deterministic/summary.csv), [생성 비교](results/benchmark_deterministic/sequence_comparison.json), [결정적 Router 비교](results/routing_deterministic/sequence_comparison.json). 요청별 원본과 단계별 시간 및 토큰은 각 디렉터리에 포함한다.

## 4. Top-K 단일 블록 실험

결정적 수치 검증 24/24 조건에서 logits와 블록 출력이 정확히 일치했다. 최대 절대 오차와 RMSE는 모두 0이다. 성능 측정은 결정성 비활성화 상태에서 1,440개 표본을 수집했다.

| M | K | 활성 Expert | Transformers P50 (ms) | 직접 구현 P50 (ms) | 직접 구현 Speedup | Transformers peak 증가 (KiB) | 직접 구현 peak 증가 (KiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 0.738 | 0.577 | 1.279x | 13.0 | 15.5 |
| 1 | 2 | 2 | 0.836 | 0.713 | 1.172x | 20.0 | 22.0 |
| 1 | 4 | 4 | 0.980 | 0.937 | 1.046x | 38.0 | 38.0 |
| 1 | 8 | 8 | 1.287 | 1.350 | 0.954x | 74.0 | 70.0 |
| 1 | 16 | 16 | 1.925 | 2.271 | 0.848x | 146.0 | 134.0 |
| 1 | 32 | 32 | 3.138 | 3.987 | 0.787x | 290.0 | 262.0 |
| 16 | 1 | 11 | 1.578 | 1.772 | 0.891x | 179.5 | 167.0 |
| 16 | 2 | 20 | 2.266 | 2.815 | 0.805x | 291.5 | 265.5 |
| 16 | 4 | 30 | 3.042 | 4.004 | 0.760x | 579.5 | 521.5 |
| 16 | 8 | 32 | 3.264 | 4.262 | 0.766x | 1156.5 | 1043.5 |
| 16 | 16 | 32 | 3.306 | 4.330 | 0.763x | 2310.5 | 2084.0 |
| 16 | 32 | 32 | 3.346 | 4.376 | 0.765x | 4619.0 | 4150.0 |
| 128 | 1 | 30 | 3.136 | 4.074 | 0.770x | 1426.5 | 1307.0 |
| 128 | 2 | 32 | 3.244 | 4.279 | 0.758x | 2324.5 | 2090.0 |
| 128 | 4 | 32 | 3.320 | 4.311 | 0.770x | 4633.0 | 4176.0 |
| 128 | 8 | 32 | 3.372 | 4.316 | 0.781x | 9250.0 | 8330.0 |
| 128 | 16 | 32 | 3.320 | 4.265 | 0.778x | 18484.0 | 16620.0 |
| 128 | 32 | 32 | 3.352 | 4.354 | 0.770x | 36952.0 | 33200.0 |
| 512 | 1 | 32 | 3.331 | 4.365 | 0.763x | 5705.0 | 5233.0 |
| 512 | 2 | 32 | 3.220 | 4.182 | 0.770x | 9298.0 | 8362.0 |
| 512 | 4 | 32 | 3.175 | 4.163 | 0.763x | 18532.0 | 16664.0 |
| 512 | 8 | 32 | 3.243 | 4.262 | 0.761x | 37000.0 | 33250.0 |
| 512 | 16 | 32 | 3.362 | 4.429 | 0.759x | 73936.0 | 66402.0 |
| 512 | 32 | 32 | 3.710 | 4.697 | 0.790x | 147808.0 | 132800.0 |

Speedup = Transformers P50 / 직접 구현 P50. 직접 구현은 3/24 조건(M=1, K=1·2·4)에서 더 빨랐으며 전체 범위는 0.758~1.279x이다. M=1은 K에 따라 활성 Expert와 지연시간이 함께 증가한다. M=16은 K=8, M=128은 K=2, M=512는 K=1에서 이미 32개 Expert가 모두 사용된다(측정한 K 중 최소값). 이후에도 총 할당 MK와 실제 연산량은 증가할 수 있으므로 활성 Expert 수만으로 실행 시간을 설명할 수 없다.

![Top-K 지연시간 및 활성 Expert](images/topk_latency_active.png)

![구현 비교](images/topk_implementation.png)

원본: [Top-K 집계](results/topk/summary.csv), [수치 검증](results/topk/validation.csv), [Expert 할당](results/topk/expert_counts.csv), [반복 측정](results/topk/samples.csv).

## 5. Nsight Systems GPU 프로파일링

12개 NVTX 조건에서 10회씩 총 120회 MoE 블록 호출을 수집했다. SQLite에서 원시 커널 실행 구간을 NVTX 조건 구간에 배정한 결과 11,290개 커널이 모두 포함되었다. 커널 이름 45종의 총 실행 시간 합계는 98.584649 ms이다.

| M | K | 구현 | 순수 커널/호출 | 커널 실행 시간 합계/호출 (µs) |
|---:|---:|---|---:|---:|
| 1 | 1 | transformers | 22 | 60.977 |
| 1 | 1 | direct_sparse | 20 | 56.496 |
| 1 | 8 | transformers | 38 | 150.549 |
| 1 | 8 | direct_sparse | 51 | 171.653 |
| 1 | 32 | transformers | 86 | 424.460 |
| 1 | 32 | direct_sparse | 147 | 534.786 |
| 512 | 1 | transformers | 103 | 623.471 |
| 512 | 1 | direct_sparse | 164 | 783.420 |
| 512 | 8 | transformers | 92 | 1074.659 |
| 512 | 8 | direct_sparse | 153 | 1192.313 |
| 512 | 32 | transformers | 96 | 2390.227 |
| 512 | 32 | direct_sparse | 157 | 2395.456 |

![조건별 순수 커널 호출 및 실행 시간](images/profile_kernels.png)

| 커널 이름 기반 분류 | 총 실행 시간 (ms) | 비중 |
|---|---:|---:|
| GEMM/GEMV + split-K | 63.267 | 64.17% |
| Index accumulation | 10.417 | 10.57% |
| Other | 24.901 | 25.26% |

GEMM/GEMV 및 split-K 관련 커널이 합산 시간의 가장 큰 부분을 차지한다. Index accumulation도 유의미한 비중을 차지한다. CUDA API 합산 통계에서는 `cudaLaunchKernel` 9,210회, `cuLaunchKernel` 2,080회, `cudaMemcpyAsync` 750회, `cudaStreamSynchronize` 240회, `cudaDeviceSynchronize` 12회가 기록되었다. 두 launch API의 시간 합계는 약 90.053 ms이며 CPU API 누적 시간이다. GPU 커널 시간에 더하여 전체 지연시간으로 해석해서는 안 된다.

직접 구현은 M=1,K=1에서 순수 커널 수가 더 적으며 나머지 5개 조건에서는 더 많다. NVTX `Total GPU Ops`에는 커널 이외 작업이 포함된다. 예를 들어 M=512,K=8에서 NVTX GPU Ops는 호출당 113/175개(Transformers/직접 구현)이지만 순수 커널은 92/153개이다. 일반 성능 측정은 CPU 벽시계 기준, Nsight는 계측된 GPU 실행 구간 합산이므로 절대값이 직접 일치하지 않는다.

원본: 프로파일 통계 로그 (`results/topk_profile/stats.log`), [실제 명령](results/topk_profile/commands.json), [SQLite](results/topk_profile/moe_topk.sqlite), [원본 리포트](results/topk_profile/moe_topk.nsys-rep). 재산출: [조건별 커널 집계](results/derived/profile_cases.csv), [커널별 통계](results/derived/profile_kernels.csv).

## 6. 기술적 결론

- 입력 6개의 Expert 할당 분포에서 불균형을 관측했다.
- 토큰당 Top-K와 요청 전체의 활성 Expert 수는 별개 지표다. Top-K 성능은 합성 입력의 단일 블록에서 측정했다.
- 결정적 알고리즘 설정은 반복 생성 재현성을 높였고 지연시간도 증가시켰다.
- 직접 구현은 모든 조건에서 수치 검증을 통과했지만 대부분의 조건에서 Transformers보다 느렸다.
- 메모리 지표는 PyTorch allocator의 allocated/reserved 값이다.
- Nsight 수집 종료 코드 143 이후 기존 리포트에서 12개 조건의 커널 통계를 복구했다.

원본 집계: [summary.json](results/derived/summary.json).

[실험 개요](README.md) · [실험 환경](ENVIRONMENT.md)
