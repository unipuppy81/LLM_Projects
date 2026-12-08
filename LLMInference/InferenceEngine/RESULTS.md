# vLLM 추론 실행 및 서빙 성능 측정 결과

## 1. 오프라인 추론 실행 및 GPU 프로파일링

RTX 3080 Ti, WSL2 Ubuntu 22.04, CUDA 12.8, PyTorch 2.8.0+cu128, vLLM 0.10.2 V1 소스 빌드 환경에서 Qwen2.5-1.5B-Instruct FP16, FlashAttention, Eager, 단일 GPU로 측정하였다. 상세 설정은 [ENVIRONMENT.md](ENVIRONMENT.md)에 수록하였다.

| 항목 | 실제 결과 |
|---|---|
| 입력 문자열 | `The capital of South Korea is` |
| 입력 토큰 수 | 6 |
| 생성 문자열 | ` Seoul. The capital of` |
| 생성 Token IDs | `[50189, 13, 576, 6722, 315]` |
| Prefill / Decode 실행 횟수 | 1 / 4 |
| 모델 가중치 | 2.8876 GiB |
| KV Cache | 4.09 GiB, 153,024 tokens |

실행 경로: `EngineCore.step()` → `Executor` → `GPUWorker` → `GPUModelRunner` → Model Forward → Logits → Sampling → `Scheduler.update_from_output()`.

Prefill과 Decode는 공통 모델 실행 경로를 사용한다. Prefill로 6개 입력 토큰을 처리하여 첫 토큰을 생성하고 Decode 4회로 나머지 토큰을 생성하였다.

### Nsight Systems 버전 비교

| 측정 대상 | 2024.6.2 | 2025.6.3 |
|---|---|---|
| PyTorch CUDA 행렬 곱셈 실행 | 성공 | 성공 |
| PyTorch GPU Kernel 수집 | 실패 | 성공 |
| vLLM 추론 실행 | 성공 | 성공 |
| vLLM CUDA API 수집 | 성공 | 성공 |
| vLLM GPU Kernel 수집 | 실패 | 성공 |

동일한 CUDA·PyTorch·vLLM 환경에서 Nsight Systems 버전 변경 후 GPU Kernel 데이터가 수집되었다. 구버전의 실패 원인은 확인되지 않았다. FP32 2,048 × 2,048 행렬 곱셈 100회에서 CUTLASS `cutlass_80_simt_sgemm_256x128_8x4_nn_align1` Kernel이 100회 실행되었다.

| 누적 시간 | 평균 | 최소 | 최대 |
|---:|---:|---:|---:|
| 83.433 ms | 0.834 ms | 0.792 ms | 0.865 ms |

### 초기화 포함 여부에 따른 GPU 실행 비교

CUDA Profiler API로 초기화 및 워밍업을 제외한 `llm.generate()` 구간을 별도로 수집하였다.

| 항목 | 초기화 포함 | 추론 구간만 |
|---|---:|---:|
| GPU Kernel 누적 시간 (ms) | 460.614 | 26.530 |
| SiLU + Multiply 실행 횟수 | 196 | 140 |
| Fused Add RMSNorm | 392 | 280 |
| RoPE | 196 | 140 |
| 최종 RMSNorm | 7 | 5 |
| ArgMax | 9 | 5 |

초기화 포함 Kernel 누적 시간은 추론 구간만 측정한 결과의 약 17.36배였다. 서로 다른 실행에서 수집한 값으로, 추론 최적화 효과 또는 응답 시간 개선을 의미하지 않는다.

| 메모리 작업 | 횟수 | 전송량 (MB) | 누적 시간 (ms) |
|---|---:|---:|---:|
| Host → Device | 573 | 3,112.716 | 391.300 |
| Device → Device | 116 | 622.674 | 1.795 |
| Device → Host | 5 | 표시 정밀도 미만 | 0.006 |
| Memset | 173 | 0.111 | 0.111 |

| CUDA API | 호출 횟수 | CPU 측 누적 시간 (ms) |
|---|---:|---:|
| cudaLaunchKernel | 2,144 | 621.821 |
| cudaStreamSynchronize | 543 | 436.919 |
| cudaMemcpyAsync | 694 | 432.860 |
| cudaMalloc | 130 | 239.331 |

메모리 전송 및 API 통계에는 가중치 로딩과 초기화 작업이 포함된다. CPU API 호출 시간과 GPU Kernel 실행 시간은 서로 다른 지표다.

### 순수 추론 GPU Kernel 분포

![순수 추론 구간 GPU Kernel 시간 분포](figures/kernel_distribution.png)

| Kernel 분류 | 실행 횟수 | 누적 시간 (ms) | 비율 |
|---|---:|---:|---:|
| GEMV | 117 | 10.903 | 41.1% |
| FP16 GEMM | 112 | 4.843 | 18.3% |
| FP16 GEMM (Sliced) | 56 | 3.628 | 13.7% |
| GEMVX | 224 | 2.329 | 8.8% |
| FlashAttention (2종 합산) | 140 | 1.380 | 5.2% |
| SiLU + Multiply | 140 | 0.821 | 3.1% |
| Fused Add RMSNorm | 280 | 0.724 | 2.7% |
| RoPE | 140 | 0.349 | 1.3% |
| KV Cache 저장 | 140 | 0.332 | 1.3% |
| ArgMax | 5 | 0.041 | 0.2% |

상위 4개 행렬 연산 Kernel은 전체 Kernel 누적 시간의 81.8%를 차지하였다(반올림 전 수치 기준). 전체 누적 시간은 26.530 ms이다.

### Prefill / Decode 비교

NVTX로 `EngineCore.step()`의 모델 실행 위임 구간을 구분하였다. 단일 요청·6토큰 Prompt·Speculative Decoding 미사용 조건에 한정하여 스케줄링 토큰 수로 구분하였다.

![Prefill과 Decode 실행 시간 비교](figures/prefill_decode.png)

| 측정 항목 | Prefill (1회) | Decode (4회) |
|---|---:|---:|
| GPU Projection 누적 (ms) | 88.831 | 115.214 |
| GPU Projection 회당 평균 (ms) | 88.831 | 28.803 |
| GPU Projection 중앙값 (ms) | 88.831 | 16.875 |
| GPU Projection 최솟값 (ms) | 88.831 | 16.036 |
| GPU Projection 최댓값 (ms) | 88.831 | 65.428 |
| NVTX CPU 구간 회당 평균 (ms) | 89.574 | 29.155 |
| GPU 작업 수 (회당) | 384 | 384 |
| GPU Kernel 실행 횟수 (전체) | 376 | 1,280 |
| GPU Kernel 실행 횟수 (회당) | 376 | 320 |
| GPU Kernel 누적 시간 (ms) | 5.911 | 20.599 |
| GPU Kernel 회당 누적 시간 (ms) | 5.911 | 5.150 |

GPU Projection 기준 Prefill은 Decode 평균의 약 3.08배, Kernel 누적 시간 기준 약 1.15배이다. GPU Projection은 연결된 GPU 작업의 실행 범위로 작업 사이의 간격을 포함할 수 있다. Kernel 누적 시간과 전체 서비스 Latency는 동일하지 않다.

| Kernel | Prefill | Decode 전체 | Decode 회당 |
|---|---:|---:|---:|
| FlashAttention | 28 | 112 | 28 |
| SiLU + Multiply | 28 | 112 | 28 |
| RoPE | 28 | 112 | 28 |
| KV Cache 저장 | 28 | 112 | 28 |
| Fused Add RMSNorm | 56 | 224 | 56 |
| 최종 RMSNorm | 1 | 4 | 1 |
| ArgMax | 1 | 4 | 1 |

28개 Decoder Layer의 5회 실행으로 예상되는 140회 Layer 단위 연산과 실제 주요 Kernel 횟수가 일치하였다. Prefill에는 GEMM, Decode에는 GEMV·GEMM 계열이 주요 Kernel로 관찰되었다. 구간의 차이를 특정 CPU 병목 또는 GPU 유휴 시간으로 단정하지 않는다. 일부 로그의 음수 초기화 시간(-0.32초)은 측정 이상으로 제외하였다.

## 2. 온라인 서빙 측정 지표 및 방법

HTTP/SSE 클라이언트가 요청을 시작한 시점을 $t_0$, 첫 생성 토큰 수신 시점을 $t_1$, 마지막 생성 토큰 수신 시점을 $t_N$, 스트림 종료 시점을 $t_{end}$로 정의한다. 시간 단위는 ms이다.

| 지표 | 정의 |
|---|---|
| TTFT | $t_1-t_0$ |
| TPOT | $(t_N-t_1)/(N-1)$, $N>1$ |
| Decode Throughput | $1000/TPOT$ (tokens/s) |
| E2E Latency | $t_{end}-t_0$ |
| 전체 출력 처리량 | 성공 요청의 출력 토큰 합계 / 본 측정 wall time (초) |
| 요청 처리량 | 성공 요청 수 / 본 측정 wall time (초) |
| 최대 VRAM | `nvidia-smi` 샘플 중 전체 GPU 사용량 최댓값 |

IBM SSE의 첫 상태 이벤트는 `queued`이며 생성 토큰이 아니다. 검증 통과 이벤트는 요청 시작부터 `verification_completed(passed=true)` 수신까지의 시간이다. 검증 자체의 시간은 `verification_started`부터 통과 이벤트 수신까지의 간격과 구분한다. 평균 Decode Throughput은 각 호출의 역수값을 평균한 값이며 평균 TPOT의 역수와 반드시 일치하지 않는다.

## 3. vLLM 출력 길이별 예비 측정

동일한 6토큰 Prompt로 출력 5개 및 128개를 각각 10회 요청하였다. 첫 요청에서 상대적으로 큰 지연이 나타나므로 전체 결과와 첫 요청을 제외한 후속 9회 평균을 구분한다. 첫 요청 제외는 사후 분석이며, 사전 정의된 워밍업을 가진 정식 기준선과 구분한다.

| 항목 | 5토큰 | 128토큰 |
|---|---:|---:|
| 첫 요청 TTFT (ms) | 174.214 | 182.403 |
| 첫 요청 TPOT (ms/token) | 58.212 | 11.283 |
| 첫 요청 E2E (ms) | 407.099 | 1,615.402 |
| 후속 9회 평균 TTFT (ms) | 18.746 | 17.120 |
| 후속 9회 평균 TPOT (ms/token) | 10.799 | 9.734 |
| 후속 9회 평균 E2E (ms) | 61.977 | 1,253.324 |

입력 길이가 같아도 요청 간 변동이 있으며, 128토큰의 후속 9회 TTFT는 5토큰과 비슷한 수준이다. 출력 토큰 수가 증가함에 따라 누적 Decode 시간이 증가하였다. TPOT는 토큰당 평균으로, 누적 Decode 시간은 $TPOT\times(N-1)$이다. Sampling 설정 전체와 GPU 상태가 동일하게 고정되었다고 입증할 자료는 없으므로 출력 길이만의 인과 효과로 단정하지 않는다.

## 4. vLLM 정식 서빙 기준선

동시 요청 1개, 워밍업 5회, 본 측정 30회, 입력 6토큰, 출력 128토큰으로 측정하였다. 30회 모두 성공했으며 모든 본 측정의 출력 Token IDs 배열이 동일하였다. 다중 토큰 SSE 프레임이 포함된 요청은 0개였다.

| 지표 | 평균 | p50 | p95 |
|---|---:|---:|---:|
| TTFT (ms) | 16.390 | 16.074 | 19.213 |
| TPOT (ms/token) | 11.006 | 10.887 | 12.223 |
| Decode Throughput (tokens/s) | 91.210 | 91.852 | 99.732 |
| E2E (ms) | 1,414.375 | 1,399.246 | 1,567.726 |

| 집계 항목 | 값 |
|---|---:|
| 본 측정 wall time | 42.431496 s |
| 성공 / 오류 | 30 / 0 |
| 전체 출력 토큰 | 3,840 |
| 전체 출력 처리량 | 90.498813 tokens/s |
| 요청 처리량 | 0.707022 req/s |

![vLLM request-level TTFT and TPOT](figures/vllm_request_latency.png)

첫 워밍업 TTFT는 169.464ms, 이후 4회는 14.442–15.495ms였다. 초기 요청을 제외하고 기준선을 측정하는 이유를 보여준다. 다만 초기 지연의 정확한 원인은 별도 계측되지 않았다.

## 5. IBMTechSupport V1 서빙 기준선

질문: `Does StoredIQ support TLS 1.2?`

응답: `Yes, StoredIQ 7.6.0.5 and above support TLS 1.2. TLS 1.2 is supported both on Application Stack and Dataserver.`

응답의 근거로 `swg21998312.txt`의 `doc_24594_chunk_0000`이 반환되었다. 이는 서비스의 검증 통과 기록이며 외부 자료를 통한 독립 사실 검증은 아니다.

| 지표 | 평균 (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|
| 첫 상태 이벤트 | 2.709 | 2.376 | 5.162 |
| 검증 통과 이벤트 | 12,043.177 | 12,219.122 | 12,498.334 |
| 검증된 답변 수신 | 12,043.362 | 12,219.410 | 12,498.376 |
| E2E | 12,043.598 | 12,219.536 | 12,498.495 |

| 집계 항목 | 값 |
|---|---:|
| 본 측정 wall time | 361.308093 s |
| 성공 / 오류 | 30 / 0 |
| answered / refused | 30 / 0 |
| 요청 처리량 | 0.083032 req/s |

모든 본 측정에서 20개 SSE 이벤트가 동일한 순서로 수신되었으며, 동일 답변과 검증 통과를 기록하였다. 첫 상태 이벤트를 모델 TTFT로 해석해서는 안 된다. 검증 통과부터 최종 답변 수신까지 평균 0.185ms로, 이 구간은 전체 지연에서 매우 작았다.

![IBM request-level service latency](figures/ibm_request_latency.png)

### SSE 기반 구간 분석 (30회 평균)

| 구간 | 평균 (ms) |
|---|---:|
| Planning: 검색 결정 | 1,087.640 |
| Planning: 문서 읽기 결정 | 1,401.418 |
| Planning: 중복 읽기 1 | 1,556.697 |
| Planning: 중복 읽기 2 | 1,607.336 |
| Planning: 중복 읽기 3 | 1,652.292 |
| Planning: 중복 읽기 4 | 1,664.852 |
| Planning: 최종 답변 결정 | 2,803.838 |
| 문서 검색 | 52.814 |
| 문서 읽기 | 0.081 |
| 검증 | 212.492 |
| 나머지 | 4.138 |
| 전체 E2E | 12,043.598 |

Planning 구간 합계는 약 11.774초(97.76%)이며, 중복 도구 호출로 이어진 Planning은 약 6.481초(53.81%)이다. 이 값은 SSE 수신 시각 간격에 근거하며 순수 GPU 모델 연산 시간은 아니다.

| 실행 통계 | 요청당 | 전체 30회 |
|---|---:|---:|
| Controller 호출 | 7 | 210 |
| 도구 요청 | 6 | 180 |
| 실제 도구 실행 | 2 | 60 |
| 중복 도구 요청 | 4 | 120 |
| 검증 호출 | 1 | 30 |

![IBM service phase breakdown](figures/ibm_service_breakdown.png)

## 6. 기준선 간 비교 및 GPU 메모리

| 항목 | vLLM | IBM V1 |
|---|---:|---:|
| 본 측정 요청 | 30 | 30 |
| 평균 E2E (s) | 1.414 | 12.044 |
| p95 E2E (s) | 1.568 | 12.498 |
| 요청 처리량 (req/s) | 0.7070 | 0.0830 |
| 워밍업 후 기준 GPU 사용량 (MiB) | 10,803 | 6,782 |
| 샘플 중 최소 사용량 (MiB) | 10,767 | 6,714 |
| 샘플 중 최대 사용량 (MiB) | 10,862 | 6,790 |
| 샘플 수 | 177 | 1,096 |
| 실제 평균 샘플링 간격 (ms) | 241.245 | 330.054 |
| GPU 측정 오류 | 0 | 0 |

![GPU memory baseline and sampled peak](figures/serving_gpu_memory.png)

vLLM 실행 전 전체 GPU 사용량은 1,651MiB, 종료 후 1,799MiB로 관측되었다. IBM 최초 대기 상태는 5,965MiB였고 워밍업 후 기준 사용량은 6,782MiB였다. 모든 값은 전체 GPU의 사용량이며 다른 프로세스 및 메모리 할당·예약 정책이 포함된다. 샘플 사이에 발생하는 순간 최대값은 놓칠 수 있다. IBM의 평균 E2E는 vLLM의 약 8.52배였으나 워크로드·입출력 길이·엔진·OS·전력 조건 등이 서로 다르므로 순수 엔진 성능의 비교가 아니다.

## 7. IBM 내부 모델 생성 계측

### 구현 및 측정 범위

`IBMTechSupport/scripts/agent/agent_tool_calling.py`의 `LocalModels.plan()` 내부 `infer()`에서 각 `model.generate()` 호출을 Streamer로 계측한다. Prompt 전달 프레임은 제외하며 생성 토큰의 CPU 수신 시각을 기록한다. 출력 Token IDs와 수신 토큰의 일치 여부, 다중 토큰 프레임 및 EOS를 확인한다. TTFT와 TPOT의 시작점은 서비스 요청이 아니라 개별 `generate()` 호출이다.

`generation_timing.py`가 계측 및 JSONL 기록, `summarize_generation_timing.py`가 요청별·필드별 집계를 수행한다. `test_generation_timing.py`의 단위 테스트 7개가 실제 Windows 환경에서 통과하였다. 모델 생성 정책·답변 검증을 변경하지 않는 관측용 계측이며 실제 내부 모델 첫 토큰을 사용자에게 노출하지 않는다.

두 서비스 요청을 실행하여 첫 요청(8.516초)을 워밍업으로 제외하였다. 두 번째 요청(7.500초)의 생성 레코드 21개를 분석한다. 전체 JSONL은 42개 레코드이다.

| 항목 | 본 측정 결과 |
|---|---:|
| 서비스 요청 | 1 |
| Controller 호출 | 7 |
| `model.generate()` 호출 | 21 |
| 유효 / 무효 계측 | 21 / 0 |
| 누적 입력 토큰 | 17,831 |
| 누적 출력 토큰 (EOS 포함) | 181 |
| 평균 입력 / 출력 토큰 (호출당) | 849.095 / 8.619 |
| 모델 생성 누적 시간 (ms) | 7,030.7811 |

| 지표 | 평균 | p50 | p95 |
|---|---:|---:|---:|
| TTFT (ms) | 103.491 | 115.207 | 135.727 |
| TPOT (ms/token) | 30.448 | 30.375 | 37.567 |
| Decode Throughput (tokens/s) | 33.765 | 32.922 | 41.846 |
| generate() 시간 (ms) | 334.799 | 262.449 | 620.325 |

위 통계의 표본은 서비스 요청 21회가 아니라 동일 서비스 요청 안의 생성 호출 21회이다. 입력 토큰 누계에는 반복 처리된 토큰이 중복 포함된다.

### Controller별 모델 생성 시간

| Controller | 필드 | 입력 토큰 합계 | 출력 토큰 합계 | generate() 합계 (ms) |
|---|---|---:|---:|---:|
| 1 | action, query, search_parameters | 1,038 | 18 | 577.972 |
| 2 | action, chunk_id, read_range | 1,830 | 24 | 710.124 |
| 3 | action, chunk_id, read_range | 2,574 | 24 | 945.519 |
| 4 | action, chunk_id, read_range | 2,823 | 24 | 983.863 |
| 5 | action, chunk_id, read_range | 3,072 | 24 | 1,000.125 |
| 6 | action, chunk_id, read_range | 3,321 | 24 | 1,184.665 |
| 7 | action, evidence_ids, answer | 3,173 | 43 | 1,628.513 |

Controller 3–6에서 입력 토큰 합계가 증가하였으며 출력 토큰 합계는 24개로 동일하였다. 이력이 누적되는 과정에서 입력이 길어졌고, 해당 구간의 누적 생성 시간도 증가하였다. 입력 길이 이외의 요인이 통제되지 않았으므로 관계를 일반화하지 않는다.

![Controller-level generation time](figures/ibm_controller_generation.png)

### 생성 필드별 성능

| 필드 | 호출 수 | 평균 TTFT (ms) | 평균 TPOT (ms/token) | 누적 생성 시간 (ms) |
|---|---:|---:|---:|---:|
| action | 7 | 102.990 | 31.946 | 1,106.041 |
| chunk_id | 5 | 105.760 | 30.278 | 2,497.510 |
| read_range | 5 | 113.495 | 29.613 | 1,456.450 |
| query | 1 | 39.065 | 30.075 | 340.004 |
| search_parameters | 1 | 47.348 | 30.375 | 168.986 |
| evidence_ids | 1 | 133.957 | 25.032 | 184.145 |
| answer | 1 | 135.727 | 30.855 | 1,277.645 |

### 최종 답변 생성 호출

| 항목 | 측정값 |
|---|---:|
| 입력 토큰 | 1,061 |
| 출력 토큰 (EOS 포함) | 38 |
| 첫 토큰 수신 | 135.7274 ms |
| 마지막 토큰 수신 | 1,277.3722 ms |
| TTFT | 135.7274 ms |
| TPOT | 30.855265 ms/token |
| Decode Throughput | 32.409380 tokens/s |
| generate() 전체 | 1,277.6454 ms |

TPOT = (1,277.3722 − 135.7274) / (38 − 1) = 30.855265 ms/token.

![Final answer token arrival times](figures/ibm_answer_token_arrival.png)

### 전체 서비스 시간에서 생성 비용의 비중

| 구분 | 시간 (ms) | 전체 대비 |
|---|---:|---:|
| 정상 진행 관련 generate() (Controller 1, 2, 7) | 2,916.6094 | 38.89% |
| 중복 호출 관련 generate() (Controller 3–6) | 4,114.1717 | 54.86% |
| 나머지 (통신, 검색, 검증, 토크나이징 등) | 469.2189 | 6.26% |
| 전체 E2E | 7,500.0000 | 100% |

![Measured generation share of instrumented request](figures/ibm_generation_breakdown.png)

계측 요청의 전체 응답 시간 중 `generate()`가 차지한 비중은 약 93.74%였다. 중복 도구 요청은 실행 단계에서 차단되었으나, 해당 결정을 생성하는 모델 호출 12회는 실제 발생하였다. 중복 관련 시간 전체를 제거할 수 있다는 가정은 실측되지 않은 최적화 시나리오이며 실제 성능 개선으로 해석하지 않는다.

## 8. 기술적 결론 및 측정 한계

- GPU Kernel 누적 시간, GPU Projection, 온라인 TTFT·TPOT, 서비스 E2E는 서로 다른 계층의 시간 지표다.
- vLLM 단일 요청의 반복 기준선에서 TTFT 16.390ms, TPOT 11.006ms/token, 전체 출력 처리량 90.499 tokens/s를 확보하였다.
- IBM V1에서는 첫 상태 이벤트가 평균 2.709ms에 도착하지만 검증된 답변은 약 12.043초 후 도착한다. 상태 이벤트를 TTFT로 간주하면 안 된다.
- 30회 IBM 기준선에서 반복 Planning이 주요 지연 구간이었으며, 내부 계측 1회에서 Controller 7회가 생성 21회로 연결되는 것을 확인하였다. 12회는 중복 도구 요청으로 이어진 생성 호출이다.
- TTFT·TPOT 개선은 개별 모델 호출을 가속하고, Agent 정책 개선은 호출 횟수를 줄이는 별도 최적화 영역이다. 실제 Agent 최적화 효과는 측정하지 않았다.
- 내부 계측은 Streamer의 CPU 전달 비용을 포함하며 순수 GPU 실행 시간이 아니다. 검증 분류 모델의 시간은 생성 계측에 포함되지 않는다. 서비스 요청 시작부터 첫 내부 생성 토큰까지의 공통 시계 기준 지연은 확인되지 않았다.
- 내부 계측 실행의 E2E가 기준선보다 짧았으나 계측 패치의 가속 효과로 해석하지 않는다. 전력 제한·클럭·백그라운드 부하·표본 수가 통제된 전후 비교가 아니다.
- 온라인 서빙 두 기준선은 워크로드 및 실행 환경이 서로 다르며, 동시 요청 1개로 고정하였다. 관측된 요청 처리량은 최대 서버 용량이나 배칭 효과를 나타내지 않는다.
- GPU 사용량은 전체 장치의 샘플링 기반 최대이며 모델 전용 메모리 또는 실제 연속 시간 최대가 아니다. 실제 샘플링 간격은 설정값보다 길었다.

## 측정 원본

| 파일 | 내용 |
|---|---|
| [vllm_serving_baseline.json](data/vllm_serving_baseline.json) | vLLM 워밍업·본 측정·GPU 샘플·토큰 수신 원본 |
| [streaming_128_tokens.txt](data/streaming_128_tokens.txt) | 128토큰 예비 반복 측정 |
| [ibm_serving_baseline.json](data/ibm_serving_baseline.json) | IBM 워밍업·본 측정·SSE 이벤트·GPU 샘플 |
| [ibm_generation_timing.jsonl](data/ibm_generation_timing.jsonl) | 내부 생성 호출별 토큰 수신 원본 |
| [ibm_generation_summary.json](data/ibm_generation_summary.json) | 내부 생성 통계 집계 |

5토큰 예비 반복 측정 및 서버 초기화 설정은 제공된 터미널 출력에 근거한다. 오프라인 결과는 기존 저장소의 `RESULTS.md`에 기록된 `vllm_inference.nsys-rep`, `cuda_test.nsys-rep`, `cuda_test_new.nsys-rep`, `vllm_inference_new.nsys-rep`, `inference_only.nsys-rep`, `prefill_decode.nsys-rep`의 `nsys stats` 요약에 근거한다. 해당 `.nsys-rep` 파일은 이 결과 묶음에 포함되지 않는다.
