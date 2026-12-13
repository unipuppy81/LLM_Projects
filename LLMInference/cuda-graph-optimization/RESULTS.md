# CUDA Graph 최적화 실험 결과

## 실험 조건

Qwen2.5-1.5B-Instruct(FP16), RTX 3080 Ti, 입력 512토큰, 출력 128토큰, Prefix Cache OFF. 동시 요청 1/2/4/8/16/32에서 조건당 워밍업 1회 및 본 측정 5회를 수행했다. 유효 본 측정 요청은 1,260/1,260개, 워밍업 252개다. 스모크 및 프로파일링은 각각 본 측정 4개와 워밍업 4개다. 기본 산술 검증은 본 측정 12/12, 스모크 12/12를 통과했다.

## 처리량 및 지연

단위 tok/s, 요청 묶음 처리량 중앙값.

| 동시 요청 | vLLM OFF | vLLM ON | 변화 | SGLang OFF | SGLang ON | 변화 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 90.46 | 129.07 | +42.68% | 77.72 | 134.49 | +73.05% |
| 2 | 159.15 | 233.46 | +46.69% | 145.99 | 257.63 | +76.47% |
| 4 | 302.05 | 415.41 | +37.53% | 273.91 | 463.51 | +69.22% |
| 8 | 547.42 | 709.05 | +29.53% | 512.09 | 792.27 | +54.71% |
| 16 | 948.93 | 1152.62 | +21.47% | 877.76 | 1267.66 | +44.42% |
| 32 | 1539.70 | 1674.59 | +8.76% | 1417.32 | 1824.01 | +28.69% |

![동시성별 처리량](images/throughput.png)

12개 비교 조건 모두 처리량이 증가했다. 개선율은 vLLM +8.76~46.69%, SGLang +28.69~76.47%이며 C2에서 가장 높았다.

| 엔진 / 동시성 | First text P50 OFF → ON (ms) | TPOT P50 OFF → ON (ms/token) | E2E P95 OFF → ON (ms) | Peak VRAM OFF → ON (MiB) |
|---|---:|---:|---:|---:|
| sglang / 1 | 32.58 → 38.14 | 12.69 → 7.19 | 1789.89 → 988.38 | 9143.00 → 9269.00 |
| sglang / 32 | 655.74 → 579.39 | 17.70 → 13.01 | 3157.90 → 2336.13 | 9170.00 → 9372.00 |
| vllm / 1 | 33.16 → 36.71 | 10.88 → 7.51 | 1609.38 → 1091.01 | 11041.00 → 11293.00 |
| vllm / 32 | 650.29 → 647.47 | 16.28 → 13.88 | 3084.22 → 2466.98 | 11042.00 → 11244.00 |

![TPOT](images/tpot.png)

![첫 텍스트 지연](images/first_text.png)

![P95 응답 지연](images/latency_p95.png)

![관측 VRAM](images/vram.png)

단일 요청 First text는 vLLM 10.71%, SGLang 17.08% 증가했고 TPOT 추정치는 각각 31.04%, 43.36% 감소했다. C32에서도 TPOT가 감소했다. Peak VRAM은 `nvidia-smi`로 수집한 GPU 전체 사용량 표본의 최댓값이다.

서버 준비 시간은 vLLM 20.06→21.09초, SGLang 16.05→16.03초였다. 기존 컴파일 캐시와 워밍업을 포함한 서버 시작 측정값이다. vLLM의 [Graph ON 로그](results/cuda_graph/vllm_on/server.log)는 Graph 메모리 0.61 GiB, SGLang의 [Graph ON 로그](results/cuda_graph/sglang_on/server.log)는 Capture 0.91초와 추가 메모리 0.09 GB를 기록했다. 두 로그의 메모리 정의는 다르다.

## 출력 일관성

| 엔진 | 텍스트 일치 | 불일치 | 일치율 |
|---|---:|---:|---:|
| sglang | 310/315 | 5 | 98.41% |
| vllm | 298/315 | 17 | 94.60% |
| 합계 | 608/630 | 22 | 96.51% |

C1은 두 엔진 모두 5/5쌍 일치했고, 프로파일링 요청의 ON/OFF 텍스트도 각각 일치했다. 고동시성에서 발생한 22개 불일치 쌍은 [output_mismatches.csv](analysis/derived/output_mismatches.csv)에 기록했다. 배치 및 부동소수점 실행 경로 차이는 가능한 원인이다. 일치율은 텍스트 비교 결과다.

## CUDA API 및 GPU 커널 프로파일링

C1, 조건당 1회, 워밍업 제외. `cudaLaunchKernel*`, `cuLaunchKernel*` 계열의 API 레코드를 합산하고 `cudaGraphLaunch*`, `cuGraphLaunch*`는 별도 집계했다. Runtime/Driver API 레코드는 중첩될 수 있으며 GPU 커널 수는 GPU trace에서 계산했다.

| 엔진 / Graph | HTTP 경과 (ms) | 개별 실행 API | Graph 실행 API | GPU 커널 수 | 커널 duration 합 (ms) |
|---|---:|---:|---:|---:|---:|
| vllm OFF | 1596.406 | 47,872 | 0 | 47,872 | 654.208 |
| vllm ON | 918.241 | 12,185 | 3,683 | 47,872 | 714.982 |
| sglang OFF | 1813.901 | 45,604 | 0 | 45,604 | 651.240 |
| sglang ON | 932.649 | 2,468 | 128 | 45,988 | 777.853 |

![실행 API 호출](images/launch_api.png)

![프로파일링 시간](images/profile_time.png)

vLLM의 개별 실행 API는 74.55% 감소했고 GPU 커널 수는 동일했다. SGLang은 개별 실행 API 94.59% 감소, GPU 커널 수 0.84% 증가를 기록했다. Graph 실행 API는 ON에서만 관측됐으며 vLLM의 3,683회 Graph API는 PIECEWISE 실행 구조와 부합한다.

| 엔진 / Graph | 개별 launch API 누적 (ms) | Graph launch API 누적 (ms) | 전체 CUDA API 누적 (ms) |
|---|---:|---:|---:|
| vllm OFF | 310.577 | 0.000 | 452.435 |
| vllm ON | 82.205 | 86.122 | 476.637 |
| sglang OFF | 323.794 | 0.000 | 383.750 |
| sglang ON | 35.184 | 65.642 | 782.295 |

개별 실행 API 누적 시간은 감소했지만 전체 CUDA API duration 합은 증가했다. 특히 `cudaMemcpyAsync` 누적 시간이 증가했다. API duration 합에는 중첩 및 대기 시간이 포함된다.

vLLM GPU 커널 duration 합은 9.29%, SGLang은 19.44% 증가했다. HTTP 경과 시간은 각각 약 42.48%, 48.58% 감소했다. 개별 커널 자체의 실행 시간 감소가 아니라 실행 API 수와 커널 미실행 시간 감소가 함께 관측됐다.

## 커널 미실행 시간 정량화

SQLite의 GPU 커널 `[start,end]` interval을 시간순으로 병합하고, 첫 커널 시작~마지막 커널 종료 범위에서 합집합 길이를 뺀다. 메모리 복사·초기화까지 합집합에 포함한 값도 별도로 계산했다. 커널 미실행 시간은 하드웨어 Idle과 구별되는 GPU trace 지표다.

| 엔진 / Graph | 커널 관측 범위 (ms) | 커널 합집합 (ms) | 커널 미실행 (ms) | 미실행 비율 | 커널·복사·초기화 미기록 (ms) |
|---|---:|---:|---:|---:|---:|
| vllm OFF | 1589.817 | 654.208 | 935.608 | 58.85% | 928.991 |
| vllm ON | 911.549 | 714.560 | 196.989 | 21.61% | 189.229 |
| sglang OFF | 1811.136 | 650.791 | 1160.345 | 64.07% | 1158.352 |
| sglang ON | 932.997 | 768.413 | 164.584 | 17.64% | 160.444 |

![커널 시간축 합집합](images/kernel_timeline.png)

SGLang의 커널 미실행 시간은 85.82% 감소했고, 겹치지 않는 커널 실행 구간 사이 평균 간격은 25.608→4.479µs로 감소했다. vLLM의 커널 미실행 시간은 78.95%, 평균 간격은 19.544→4.994µs(74.45% 감소)로 감소했다.

### Decode 범위별 정량 분석

vLLM ON/OFF 각각 127개의 NVTX `Decode` 범위와 GPU 커널 interval의 교집합을 구했다. 겹치는 interval을 병합하여 미실행 시간을 계산했다. 각 지표는 독립적인 중앙값이다.

| 지표 | Graph OFF | Graph ON | 변화 |
|---|---:|---:|---:|
| Decode duration (ms) | 12.082 | 6.594 | -45.42% |
| 커널 합집합 (ms) | 4.941 | 5.257 | +6.40% |
| 커널 미실행 (ms) | 7.153 | 1.360 | -80.99% |
| 커널 미실행 비율 | 59.02% | 20.06% | -38.96%p |
| 범위 내 커널 사이 평균 간격 (µs) | 17.567 | 2.727 | -84.48% |

![Decode 범위별 시간](images/decode_timeline.png)

커널 합집합 시간 중앙값이 증가했지만 Decode duration은 감소했다. 개별 실행 API 및 커널 미실행 시간 감소는 작업 제출 오버헤드 감소 가설을 뒷받침한다. NVTX는 호스트 측 범위 표식이며 SGLang에는 동일한 `Decode` 범위 이름이 없어 단계별 분석은 vLLM에서 수행했다.

vLLM ON의 SQLite 커널 레코드 47,872개와 duration 합 714,981,928ns는 `stats.log`의 집계와 일치했다.

## 서버 초기화 및 Graph 메모리

- vLLM ON: Graph 메모리 0.61 GiB ([서버 로그](results/cuda_graph/vllm_on/server.log)).
- SGLang ON: Capture 0.91초, 추가 메모리 0.09 GB ([서버 로그](results/cuda_graph/sglang_on/server.log)).
- 위 로그의 메모리 정의는 엔진별로 다르다.

## 기술적 결론

CUDA Graph ON은 12개 처리량 비교 조건에서 개선을 보였다. 두 엔진의 개별 실행 API 수가 감소하고 GPU 커널 수는 동일하거나 소폭 증가했다. 커널 미실행 시간은 vLLM 78.95%, SGLang 85.82% 감소했으며, vLLM의 Decode 범위 중앙값은 80.99% 감소했다.

단일 요청 First text 지연 및 Peak VRAM 증가, 서버 초기화 비용과 ON/OFF 텍스트 불일치 22쌍이 관측됐다.

## 원본 자료

- [벤치마크 전체 비교](analysis/derived/benchmark_comparison.csv)
- [Decode 범위별 집계](analysis/derived/decode_nvtx.csv), [Decode 중앙값](analysis/derived/decode_medians.csv)
- [프로파일 결과](results/cuda_graph_profile_c1_4/)
- [검증 데이터](analysis/derived/validation.json)

[실험 개요](README.md) · [실험 환경](ENVIRONMENT.md)
