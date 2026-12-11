# 실험 결과 — 200 W FP16·BF16 추론 비교

## 1. 측정 데이터 검증

| 조건 | 전체 표본 | 부하 표본 | Power Limit (W) | 인접 표본 간격 중앙값 (ms) | Timestamp 역행 |
|---|---:|---:|---:|---:|---:|
| FP16 Prefill | 256 | 198 | 200.00 | 111 | 1회 (-2.511 s) |
| BF16 Prefill | 255 | 203 | 200.00 | 111 | 1회 (-2.515 s) |
| FP16 Decode | 222 | 185 | 200.00 | 112 | 1회 (-2.513 s) |
| BF16 Decode | 224 | 184 | 200.00 | 112 | 0회 |
| 합계 | 957 | 770 | — | — | 3회 |

원본 CSV 전체 957행의 Power Limit는 200.00 W였다. 벤치마크 로그 4개에서 CUDA Backend, 모델 타입 및 대상 테스트를 확인했다. Timestamp 역행으로 정확한 경과 시간 및 소비 에너지 적분을 수행하지 않았다. 아래 집계는 원본 행 순서와 표본 단위 산술 통계를 이용한다. 부하 표본 기준과 Idle 기준은 [ENVIRONMENT.md](ENVIRONMENT.md)에 명시했다.

## 2. 처리량 및 반복 측정 편차

| 조건 | 반복 수 | 평균 (tok/s) | 표준편차 (tok/s) | CV (%) |
|---|---:|---:|---:|---:|
| FP16 Prefill | 400 | 9,158.89 | 605.69 | 6.61 |
| BF16 Prefill | 400 | 8,917.29 | 252.43 | 2.83 |
| FP16 Decode | 20 | 121.43 | 1.74 | 1.43 |
| BF16 Decode | 20 | 122.28 | 1.55 | 1.27 |

![Prefill throughput](results/figures/prefill_throughput.png)

![Decode throughput](results/figures/decode_throughput.png)

그래프 오차 막대는 벤치마크 반복 측정의 표준편차이며 신뢰구간이 아니다. FP16 대비 BF16의 Prefill 처리량은 2.64% 낮았으며 Decode 처리량은 0.70% 높았다. Decode는 두 조건 모두 CV가 2% 미만이었다. 측정은 조건별 한 번의 벤치마크 실행 내 반복이므로 독립 실험의 통계적 유의성을 검증한 결과는 아니다.

## 3. VRAM 사용량

| 항목 (MiB) | FP16 Prefill | BF16 Prefill | FP16 Decode | BF16 Decode |
|---|---:|---:|---:|---:|
| Idle VRAM | 1,234 | 1,246 | 1,266 | 1,244 |
| Peak VRAM | 4,812 | 4,789 | 4,547 | 4,528 |
| Idle 대비 순증가량 | 3,578 | 3,543 | 3,281 | 3,284 |

![VRAM delta](results/figures/vram_delta.png)

FP16 대비 BF16의 VRAM 순증가량 차이는 Prefill에서 -35 MiB(-0.98%), Decode에서 +3 MiB(+0.09%)였다. 두 형식은 가중치당 16비트를 사용하고 KV Cache 형식이 동일하므로 유사한 점유량은 이론과 일치한다. GPU 전체의 Idle 차감량은 모델 프로세스의 정확한 할당량과 동일하지 않다. Prefill의 더 큰 순증가량은 배치 처리 시의 임시 연산 버퍼 등과 관련될 수 있으나 개별 버퍼 할당은 분리 측정하지 않았다.

## 4. 전력·클럭·활용률

| 측정 항목 | FP16 Prefill | BF16 Prefill | FP16 Decode | BF16 Decode |
|---|---:|---:|---:|---:|
| 부하 평균 전력 (W) | 199.02 | 199.05 | 198.87 | 198.84 |
| 전체 최대 전력 (W) | 201.48 | 200.22 | 204.03 | 202.70 |
| 부하 평균 GPU 활용률 (%) | 97.06 | 97.00 | 93.43 | 93.68 |
| 부하 평균 SM Clock (MHz) | 948.79 | 1,289.19 | 904.95 | 922.58 |
| 부하 평균 Memory Clock (MHz) | 9,251 | 9,251 | 9,251 | 9,251 |
| 전체 최고 온도 (°C) | 68 | 70 | 67 | 68 |

![FP16 prefill power](results/figures/f16_pp512_power.png)

![BF16 prefill power](results/figures/bf16_pp512_power.png)

![FP16 decode power](results/figures/f16_tg128_power.png)

![BF16 decode power](results/figures/bf16_tg128_power.png)

전력 그래프의 가로축은 원본 CSV의 표본 순번이며 경과 시간이 아니다. 네 조건 모두 부하 평균 전력이 설정값에 근접했다. 일부 전력 센서 표본은 200 W를 소폭 초과하지만 해당 행의 Power Limit 값은 계속 200 W였다. 평균 SM Clock은 FP16 Prefill에서 더 낮았는데도 처리량은 높았다. 같은 전력 제한이 같은 SM Clock을 의미하지 않으며, 실제 커널 종류·연산 및 전력 관리 특성은 이 결과만으로 분리할 수 없다. GPU Utilization은 SM 연산 처리율이나 DRAM 대역폭을 직접 나타내는 지표가 아니다.

## 5. 추정 에너지 효율

`estimated_tok_per_j = mean_tok_s / active_mean_w`

| 조건 | 처리량 (tok/s) | 부하 평균 전력 (W) | 추정 효율 (tok/J) |
|---|---:|---:|---:|
| FP16 Prefill | 9,158.89 | 199.02 | 46.019 |
| BF16 Prefill | 8,917.29 | 199.05 | 44.799 |
| FP16 Decode | 121.43 | 198.87 | 0.611 |
| BF16 Decode | 122.28 | 198.84 | 0.615 |

Prefill의 추정 효율은 FP16이 높고, Decode에서는 두 형식이 유사하다. 서로 다른 Prefill·Decode workload의 토큰을 동일한 연산량으로 해석하면 안 된다. 처리량과 부하 평균 전력은 완전히 같은 시간 구간에 대한 동기화 측정값이 아니므로, 이 지표는 GPU 단위의 근사 효율이며 실제 에너지 소비량 또는 시스템 전체 전력 효율이 아니다.

## 6. 기술적 결론

- 200 W 전력 제한이 네 조건 전체에서 확인됐고, 부하 평균 전력은 198.84~199.05 W였다.
- FP16의 Prefill 처리량이 약간 높았지만 Decode의 처리량 차이는 1% 미만이었다. 이 실험만으로 정밀도 자체의 우위를 확정할 수 없다.
- FP16·BF16은 동일한 16비트 저장 폭과 동일한 KV Cache 형식으로 인해 VRAM 점유량이 유사했다.
- Prefill과 Decode의 연산 구조 차이는 관측된 처리량 특성을 설명하는 이론적 근거다. 직접 측정한 DRAM bandwidth 또는 SM throughput 데이터가 없으므로 Compute-bound/Memory-bound 판정은 수행하지 않았다.
- 수치 정확도, 출력 품질, 실제 요청 지연시간은 본 측정의 범위가 아니다.

## 7. 원본 데이터 및 집계

| Workload | GPU 원본 CSV | 벤치마크 로그 |
|---|---|---|
| FP16 Prefill | [CSV](results/telemetry/f16_pp512_gpu.csv) | [LOG](results/telemetry/f16_pp512_bench.log) |
| BF16 Prefill | [CSV](results/telemetry/bf16_pp512_gpu.csv) | [LOG](results/telemetry/bf16_pp512_bench.log) |
| FP16 Decode | [CSV](results/telemetry/f16_tg128_gpu.csv) | [LOG](results/telemetry/f16_tg128_bench.log) |
| BF16 Decode | [CSV](results/telemetry/bf16_tg128_gpu.csv) | [LOG](results/telemetry/bf16_tg128_bench.log) |

[전체 집계 CSV](results/summary_200w.csv) · [집계 및 그래프 생성 코드](scripts/analyze_telemetry.py)
