# 실험 결과

## 수치 정확도 및 성능 표본

| 항목 | Residual Add + RMSNorm | Q/K RMSNorm + RoPE |
|---|---:|---:|
| 초기 수치 검증 | 108/108 | 40/42 (기본 Inductor) |
| 최종 독립 수치 검증 | 108/108 | 42/42 |
| 벤치마크 수치 검증 | 378/378 | 126/126 |
| 분리·융합 출력 원소 일치 조건 | 54/54 | 18/18 |
| 성능 측정 표본 | 75,600 | 25,200 |
| Nsight Systems GPU 커널 이벤트 | 1,080 | 2,640 |
| Nsight Compute GPU 커널 표본 | 18 | 36 |

총 100,800개 성능 측정 표본, 504개 벤치마크 검증 기록, 54개 NCU 커널 표본을 보존한다. 독립 수치 검증과 벤치마크 검증은 다른 기록이다. `torch.equal`은 출력의 원소별 수치 일치를 의미하며 비트 패턴 비교를 수행한 것은 아니다.

### 정밀도별 최대 오차

다음 값은 최종 벤치마크의 Triton 네 구현에서 PyTorch Eager 기준 출력 대비 최댓값을 구한 결과이다. Q/K는 Q와 K 중 큰 값을 사용한다. RMSE 최댓값과 절대 오차 최댓값은 동일 조건에서 발생할 필요가 없다.

| Precision | Residual Max Error | Residual Max RMSE | Norm+RoPE Max Error | Norm+RoPE Max RMSE |
|---|---:|---:|---:|---:|
| float32 | 1.9073486e-06 | 9.9937807e-08 | 1.4305115e-06 | 4.5343011e-08 |
| float16 | 0.0078125 | 4.8277352e-06 | 0.00390625 | 4.8096599e-06 |
| bfloat16 | 0.03125 | 2.1747121e-05 | 0.015625 | 2.1663316e-05 |

### TorchInductor 정밀도 변환

기본 설정의 Q/K 실험에서 FP16·BF16의 M=4096 조건에 한해 `torch_compiled`의 `allclose` 검증이 실패했다. `TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1`을 적용한 후 동일 허용 오차로 42/42를 통과했다.

| Precision | 기본 Q Max Error | 기본 K Max Error | 기본 | Cast 보존 |
|---|---:|---:|---|---|
| float16 | 0.005859375 | 0.00390625 | FAIL | PASS |
| bfloat16 | 0.03125 | 0.0625 | FAIL | PASS |

실패와 성공의 원본은 각각 [기본 설정 검증](results/norm_rope_default_check/norm_rope_check.json), [Cast 보존 검증](results/norm_rope_check.json)에 남아 있다. 옵션 적용이 오차 감소에 영향을 주었다는 실험적 근거는 확보했으나, 생성된 Inductor 커널을 별도로 비교하지 않았으므로 세부 반올림 경로의 원인은 확정하지 않는다. 기본 설정의 성능은 측정하지 않았으므로 옵션의 속도 비용도 비교할 수 없다.

## CUDA Event 성능 비교

Speedup은 동일 조건의 Unfused P50 / Fused P50이다. 아래 중앙값은 조건별 Speedup의 중앙값이며 전체 표본을 합친 Speedup이 아니다.

| 실험 | 할당 방식 | 최소 | 중앙값 | 최대 | 향상 조건 |
|---|---|---:|---:|---:|---:|
| residual | prealloc | 1.0244x | 1.3027x | 1.9108x | 54/54 |
| residual | alloc | 0.9809x | 1.3026x | 1.6798x | 53/54 |
| norm_rope | prealloc | 1.2944x | 1.6313x | 2.0227x | 18/18 |
| norm_rope | alloc | 0.9629x | 1.5401x | 1.9250x | 17/18 |

![Residual Fusion Speedup](images/residual_speedup.png)

![Norm RoPE Fusion Speedup](images/norm_rope_speedup.png)

두 실험 모두 사전 할당 조건 전체에서 P50이 감소했다. 동적 할당에서는 Residual FP32 M=512 H=1536 (0.9809x, 지연 약 1.95% 증가)과 Q/K FP16 M=16 (0.9629x, 지연 약 3.85% 증가)에서 성능이 저하되었다. 메모리 할당, 호스트 제출, GPU 상태 등이 영향을 미쳤을 수 있으나 개별 원인을 분리 측정하지 않았다. 실패 조건을 제외한 재집계는 하지 않았다.

### 7개 구현의 대표 지연 비교

BF16, M=1 및 4096, Residual H=1536 / Q/K D=128 기준이다. 표의 단위는 μs이며 각 칸은 P50 / P95이다.

| 구현 | Residual M=1 | Residual M=4096 | Q/K M=1 | Q/K M=4096 |
|---|---:|---:|---:|---:|
| `torch_eager` | 96.064 / 194.330 | 402.432 / 707.584 | 260.752 / 366.234 | 1207.296 / 1809.459 |
| `torch_native_fp32` | 92.160 / 211.333 | 399.360 / 709.632 | 241.648 / 287.512 | 1311.232 / 1610.803 |
| `torch_compiled` | 52.224 / 93.520 | 68.608 / 214.016 | 77.824 / 134.246 | 84.992 / 242.400 |
| `triton_unfused_alloc` | 50.176 / 85.870 | 86.016 / 154.350 | 94.800 / 118.784 | 297.472 / 468.992 |
| `triton_fused_alloc` | 35.744 / 69.706 | 66.560 / 119.859 | 62.464 / 110.562 | 246.784 / 362.496 |
| `triton_unfused_prealloc` | 45.840 / 119.048 | 84.992 / 153.651 | 91.136 / 120.589 | 328.704 / 431.102 |
| `triton_fused_prealloc` | 31.744 / 56.413 | 66.560 / 125.235 | 45.056 / 75.707 | 253.952 / 886.784 |

![Residual BF16 Latency](images/residual_latency.png)

![QK BF16 Latency](images/norm_rope_latency.png)

TorchInductor는 Q/K M=4096에서 수동 Triton Fusion보다 낮은 P50을 보였다. 수동 커널이 항상 가장 빠른 것은 아니다. Q/K M=4096 사전 할당 Fused의 P95는 886.784 μs로 Unfused의 431.102 μs보다 높다. 중앙값 개선을 모든 요청의 지연 개선으로 일반화하지 않는다.

전체 504개 조건별 집계와 200회씩의 원본 측정값은 다음 파일에서 확인할 수 있다.

| 실험 | 원본 표본 | 전체 집계 | 수치 검증 |
|---|---|---|---|
| Residual | [CSV](results/benchmark/samples.csv) / [JSON](results/benchmark/samples.json) | [CSV](results/benchmark/summary.csv) / [JSON](results/benchmark/summary.json) | [CSV](results/benchmark/validation.csv) |
| Q/K | [CSV](results/norm_rope_benchmark/samples.csv) / [JSON](results/norm_rope_benchmark/samples.json) | [CSV](results/norm_rope_benchmark/summary.csv) / [JSON](results/norm_rope_benchmark/summary.json) | [CSV](results/norm_rope_benchmark/validation.csv) |

조건별 전체 Speedup: [CSV](results/derived/speedup.csv) / [JSON](results/derived/speedup.json).

## Nsight Systems: 커널 호출 및 실행 시간

BF16, M=1·4096, 각 구현 20회 실행의 NVTX 구간을 사용했다. 두 입력 크기에서 동일한 호출 수를 확인했다.

| 구현 | Residual 호출/연산 | Q/K 호출/연산 |
|---|---:|---:|
| PyTorch Eager | 10 | 26 |
| PyTorch Native | 10 | 26 |
| TorchInductor | 1 | 2 |
| Triton Unfused (alloc/prealloc) | 2 | 4 |
| Triton Fused (alloc/prealloc) | 1 | 2 |

![Kernel Counts](images/kernel_counts.png)

수동 Triton Fusion은 분리 구현 대비 커널 호출을 50% 감소시켰다. TorchInductor도 동일한 개수의 융합 커널을 생성했다. CUDA 커널 이벤트 합계는 NVTX 보고서의 GPU Ops 합계와 일치한다.

| 실험 | Unfused 평균 커널 시간 합 (μs/연산) | Fused 평균 커널 시간 합 (μs/연산) | 감소율 |
|---|---:|---:|---:|
| Residual | 45.131 | 34.997 | 22.45% |
| Q/K | 148.252 | 108.712 | 26.67% |

위 시간은 서로 다른 입력 크기 및 할당 조건을 동일 가중치로 포함한 커널 실행 시간 합계이다. Q/K는 Q와 K의 두 경로를 합산했다. NVTX projection 시간은 첫 GPU 작업 시작부터 마지막 작업 종료까지의 경과 시간이며 커널 간 간격을 포함하므로 순수 커널 시간 합과 다르다. 프로파일러 오버헤드와 큰 이상치가 존재한다(예: Q/K Eager 개별 커널 최대 1,020.126 μs). CUDA Event 일반 벤치마크와 직접 혼용하지 않는다.

원본 [Residual Nsight 로그](results/fusion_profile_stats.log), [Q/K Nsight 로그](results/norm_rope_profile_stats.log), [NVTX 구간 집계](results/derived/nsys_ranges.csv), [커널별 집계](results/derived/nsys_kernels.csv).

## Nsight Compute: 실제 DRAM 트래픽

BF16, 사전 할당, M=1·4096, 3회 반복의 커널 측정값을 연산 1회당 합산 평균으로 계산했다. M=1은 B, M=4096은 MiB(1 MiB=1,048,576 B)로 표시한다. 실행 시간은 각 연산의 커널 실행 시간 합계이다.

| 실험 | M | 지표 | Unfused | Fused | 감소율 |
|---|---:|---|---:|---:|---:|
| residual | 1 | Read (B) | 33,109.333 | 20,906.667 | 36.86% |
| residual | 1 | Write (B) | 0.000 | 1,493.333 | 기준 0, 계산 불가 |
| residual | 1 | Total (B) | 33,109.333 | 22,400.000 | 32.35% |
| residual | 1 | Kernel time (μs) | 5.643 | 3.253 | 42.34% |
| residual | 1 | Speedup | 1.000x | 1.734x | — |
| residual | 4096 | Read (MiB) | 36.068 | 24.055 | 33.31% |
| residual | 4096 | Write (MiB) | 18.493 | 20.942 | -13.25% |
| residual | 4096 | Total (MiB) | 54.561 | 44.997 | 17.53% |
| residual | 4096 | Kernel time (μs) | 75.136 | 59.573 | 20.71% |
| residual | 4096 | Speedup | 1.000x | 1.261x | — |
| norm_rope | 1 | Read (B) | 37,717.333 | 20,778.667 | 44.91% |
| norm_rope | 1 | Write (B) | 341.333 | 0.000 | 100.00% |
| norm_rope | 1 | Total (B) | 38,058.667 | 20,778.667 | 45.40% |
| norm_rope | 1 | Kernel time (μs) | 10.603 | 6.080 | 42.66% |
| norm_rope | 1 | Speedup | 1.000x | 1.744x | — |
| norm_rope | 4096 | Read (MiB) | 52.556 | 28.202 | 46.34% |
| norm_rope | 4096 | Write (MiB) | 38.761 | 19.626 | 49.37% |
| norm_rope | 4096 | Total (MiB) | 91.317 | 47.827 | 47.63% |
| norm_rope | 4096 | Kernel time (μs) | 221.419 | 157.728 | 28.76% |
| norm_rope | 4096 | Speedup | 1.000x | 1.404x | — |

![DRAM Traffic](images/dram_traffic.png)

![NCU Kernel Time](images/ncu_kernel_time.png)

잔차 실험의 M=4096에서 Read는 33.31% 감소했으나 Write는 13.25% 증가했다. 전체 트래픽은 17.53% 감소했다. Q/K에서는 정규화 중간 결과의 저장과 재로드가 모두 사라지며 M=4096의 전체 트래픽은 47.63% 감소했다. 이 결과는 커널의 논리적 접근 감소와 일관되지만, 캐시 히트·writeback·트래픽 분포 등 개별 요인을 분리하지는 않았다. M=1의 일부 Write 0은 DRAM 카운터 값이며 글로벌 메모리 저장 명령이 없다는 뜻이 아니다.

전체 NCU 원본 CSV 및 리포트는 `results/ncu/`, `results/ncu_norm_rope/`에 포함되어 있다. [커널별 추출 데이터](results/derived/ncu_launches.csv), [연산별 집계 CSV](results/derived/ncu_summary.csv), [집계 JSON](results/derived/ncu_summary.json)을 제공한다.

## 기술적 결론 및 실험 한계

- Residual Add + RMSNorm은 사전 할당 기준 1.0244–1.9108x, Q/K RMSNorm + RoPE는 1.2944–2.0227x의 P50 Speedup을 보였다. 두 연산의 성능은 각 기준 구현과 독립적으로 비교해야 한다.
- 두 실험에서 융합 전후 출력의 원소별 일치와 PyTorch 기준 허용 오차 검증을 통과했다. 이는 테스트한 입력 분포 및 dtype에 국한된다.
- 실제 커널 호출 수는 50% 감소했고, BF16 대표 두 형상에서 전체 DRAM 트래픽 감소를 확인했다. 따라서 성능 개선에 기여하는 두 메커니즘을 직접 관찰했다. 각 기여율을 정량적으로 분리한 것은 아니다.
- 자동 Kernel Fusion도 경쟁력 있는 결과를 보여준다. 수동 Triton 구현이 항상 우월하지 않으며, 정밀도 변환 보존과 성능의 균형을 별도로 고려해야 한다.
- 200회 반복은 한 실행의 표본이다. 독립 실행 간 분산, 신뢰구간, GPU 클럭·온도 시계열 및 전력 소비량은 측정하지 않았다. WSL2 및 디스플레이 GPU 공유, 호스트 제출 지연의 영향이 남는다.
- NCU 측정은 BF16의 두 대표 형상에서 각 3회 수행했으며 기본 프로파일러 제어 조건을 사용한다. 전체 72개 입력 조건에 동일한 트래픽 감소율을 적용할 수 없다.
- 전체 LLM의 TTFT, TPOT, tok/s, 모델 정확도, 최대 VRAM 및 학습된 가중치를 적용한 결과는 이 마이크로벤치마크에서 측정하지 않았다.

## 데이터 정합성 검증

[분석 코드](analysis/analyze.py)로 원본 CSV/JSON 9쌍의 필드별 일치, 100,800개 지연 표본의 조건·반복 번호, 504개 집계의 평균·P50·P95·최솟값·최댓값, 수치 검증 상태, NCU 단위 및 커널 수를 확인했다. 두 Nsight SQLite 파일의 `PRAGMA integrity_check` 및 GPU 커널 이벤트 개수도 검증했다. [검증 결과](results/derived/verification.json)와 원본 데이터는 함께 보존한다.

그래프 및 집계는 보존된 측정값에서 생성했으며, GPU 자체를 다시 실행하여 재현한 결과는 아니다.
