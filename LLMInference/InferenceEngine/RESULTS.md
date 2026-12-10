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

## 8. Continuous Batching

### 8.1 구현 원리

Static Batching은 한 배치의 요청들이 종료될 때까지 배치 구성원을 유지하는 방식이다. 반면 Continuous Batching은 추론 iteration마다 실행 대상과 처리할 토큰 수를 갱신한다. 완료된 요청의 자원을 반환하고 신규 요청을 편입할 수 있어, 요청별 입력 길이와 생성 길이가 다른 경우에도 GPU 작업을 계속 공급할 수 있다.

여러 요청을 함께 처리하면 모델 Weight를 여러 토큰의 연산에 활용할 수 있고, 행렬 연산의 병렬성을 높일 수 있다. 다만 동시 요청이 늘면 iteration당 작업량과 대기 시간이 증가할 수 있으므로 전체 처리량과 개별 요청 지연시간 사이에 trade-off가 존재한다.

### 8.2 Scheduler 코드

파일: `vllm/v1/core/sched/scheduler.py` — `schedule()`

스케줄러는 Prefill과 Decode를 별개의 고정된 배치로 관리하는 대신, 요청별 계산 완료 토큰 수와 처리해야 할 토큰 수의 차이를 기준으로 iteration을 구성한다.

```python
# 핵심 코드 발췌
token_budget = self.max_num_scheduled_tokens
```

```python
num_new_tokens = (request.num_tokens_with_spec +
                  request.num_output_placeholders -
                  request.num_computed_tokens)
num_new_tokens = min(num_new_tokens, token_budget)
```

실행 흐름:

1. iteration의 토큰 예산을 초기화한다.
2. RUNNING 요청을 우선 순회하여 아직 계산되지 않은 토큰 수를 구하고 남은 토큰 예산 및 모델 길이 제한을 적용한다.
3. `kv_cache_manager.allocate_slots()`로 필요한 KV Cache 공간을 확보한다. 실패한 경우 실행 중인 요청을 preempt하여 공간을 반환하는 경로가 존재한다.
4. 배정된 토큰 수를 예산에서 차감한다.
5. preemption이 없고 예산 및 실행 요청 수 제한에 여유가 있으면 WAITING 요청을 편입한다. 긴 Prefill은 Chunked Prefill을 통해 여러 iteration에 나누어 실행할 수 있다.
6. 요청별 스케줄링 토큰 수, 블록 ID 및 종료 요청 ID 등을 `SchedulerOutput`으로 반환한다. 실제 GPU 모델 연산은 스케줄러 외부에서 실행된다.

```mermaid
flowchart TD
    A[Initialize token budget] --> B[Schedule RUNNING requests]
    B --> C[Check KV allocation and preemption]
    C --> D{Budget remains and no preemption?}
    D -- Yes --> E[Schedule WAITING requests within limits]
    D -- No --> F[SchedulerOutput]
    E --> F
    F --> G[GPU Model Runner]
```

`num_requests_running`은 RUNNING 상태의 요청 수이며, 매 iteration에서 실제 연산에 포함된 요청 수와 반드시 일치하지 않는다.

### 8.3 동시 요청 수 실험

입력 목표 1,024 tokens, 출력 128 tokens, 조건별 요청 128개, seed 42, EOS 무시. 서버 구성은 [ENVIRONMENT.md](ENVIRONMENT.md)의 동시 요청 설정을 사용한다. 기존 6토큰 입력·30회 순차 기준선과 다른 워크로드다. `--request-rate inf`로 제출 가능한 요청을 즉시 제출하고 `--max-concurrency`로 클라이언트의 동시 진행 요청 수를 제한했다. 이는 실제 사용자 수나 서버의 최대 배치 크기를 설정하는 옵션이 아니다.

```bash
for C in 1 2 4 8 16 32; do
    vllm bench serve --backend vllm \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --dataset-name random --random-input-len 1024 \
        --random-output-len 128 --random-range-ratio 0 \
        --num-prompts 128 --request-rate inf --max-concurrency "$C" \
        --ignore-eos --seed 42 --metric-percentiles 50,95,99 \
        --save-result --result-dir data \
        --result-filename "vllm_concurrency_${C}.json"
done
```

모든 조건에서 128/128 요청 성공, 총 입력 130,885 tokens(요청당 평균 1,022.54), 총 출력 16,384 tokens.

| 동시 요청 상한 | 시간(s) | Output tok/s | 평균 TTFT(ms) | P95 TTFT(ms) | 평균 TPOT(ms) | P95 TPOT(ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 174.79 | 93.74 | 80.98 | 85.68 | 10.11 | 10.90 |
| 2 | 99.60 | 164.50 | 125.55 | 167.82 | 11.26 | 12.16 |
| 4 | 58.60 | 279.59 | 165.76 | 255.54 | 13.11 | 16.28 |
| 8 | 31.95 | 512.81 | 198.77 | 369.81 | 14.14 | 15.70 |
| 16 | 21.03 | 779.20 | 343.87 | 729.98 | 17.93 | 20.01 |
| 32 | 16.17 | 1,013.44 | 612.77 | 2,024.92 | 26.81 | 30.16 |

![동시 요청 상한별 출력 처리량](figures/concurrency_throughput.png)

![동시 요청 상한별 평균 및 P95 TTFT](figures/concurrency_ttft.png)

![동시 요청 상한별 평균 및 P95 TPOT](figures/concurrency_tpot.png)

TTFT(Time to First Token)는 요청부터 첫 출력 토큰 수신까지의 시간이며, TPOT(Time per Output Token)는 첫 토큰을 제외한 출력 토큰당 평균 생성 시간이다. Output Throughput은 모든 요청의 출력 토큰 수를 전체 측정 시간으로 나눈 시스템 처리량이다.

동시 요청 1→32에서 출력 처리량은 10.81배 증가하고 전체 실행 시간은 약 90.75% 감소했다. 반면 평균 TTFT는 7.57배, 평균 TPOT는 2.65배, P95 TTFT는 23.63배 증가했다. 시스템 전체의 처리 효율은 개선되었지만 각 요청의 응답 지연은 증가했다. GPU 프로파일링이나 Static Batching 대조 실험은 수행하지 않았으므로, 처리량 개선분 전체를 Continuous Batching에만 귀속하거나 정확한 하드웨어 병목을 단정할 수 없다.

### 8.4 요청 상태와 KV Cache 사용률

동일한 동시 요청 조건에서 `/metrics`의 `num_requests_running`, `num_requests_waiting`, `kv_cache_usage_perc`를 주기적으로 샘플링한 별도 실행의 요약값이다. 각 지표의 최대값은 서로 다른 시점에 발생할 수 있다.

| 동시 요청 상한 | 최대 Running | 최대 Waiting | 최대 KV 사용률 | 역산 사용 블록 | 이론 최대 블록 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0.75% | 72 | 72 |
| 2 | 2 | 0 | 1.50% | 144 | 144 |
| 4 | 4 | 0 | 3.00% | 288 | 288 |
| 8 | 8 | 4 | 6.00% | 576 | 576 |
| 16 | 16 | 13 | 11.99% | 1,152 | 1,152 |
| 32 | 32 | 28 | 23.79% | 2,285 | 2,304 |

![동시 요청 상한별 최대 Running 및 Waiting](figures/concurrency_request_states.png)

![동시 요청 상한별 사용 블록 역산값과 이론 상한](figures/concurrency_kv_blocks.png)

이론 최대치는 요청당 목표 토큰 예산 1,152 / 16 = 72블록을 모든 동시 요청에 적용한 상한이다. 실제 입력 길이와 요청별 진행 상태, 샘플링 시점 때문에 실측 역산값은 이론 상한보다 작을 수 있다.

동시 요청 8부터 Waiting이 관측되었다. 동시 요청 32의 종료 직전 샘플에서는 Running과 KV 사용률이 함께 감소하고 마지막에 0으로 돌아갔다. 이 관측은 요청 종료 시 Block 반환 구조와 일치한다. 동시 요청 32에서도 KV Cache의 최대 사용률은 약 24%에 불과했다. 따라서 KV Pool 전체 부족이 대기의 원인이라는 증거는 없다. `max_num_batched_tokens=2048`에 의한 iteration당 토큰 예산 및 Chunked Prefill의 스케줄링 제약이 가능한 원인이다. 실제 iteration별 배치 크기와 대기의 인과관계는 이 지표만으로 확정할 수 없다.

## 9. PagedAttention 및 KV Cache

### 9.1 KV 데이터 구조와 메모리 용량

KV Cache는 Hash Table이나 Dictionary가 아니다. 각 Transformer Layer에서 계산된 이전 토큰의 Key와 Value 벡터를 GPU 메모리에 저장하여 이후 Decode에서 재사용한다. Query는 현재 연산에 사용되며 일반적인 KV Cache의 저장 대상은 아니다.

Qwen2.5-1.5B는 GQA를 사용한다. Query Head 12개를 유지하고 6개씩 하나의 KV Head 쌍을 공유한다. Query 벡터를 합치는 것이 아니라 K와 V만 공유하는 구조다. 동일한 12개 Query Head를 가진 MHA 대비 KV 저장량은 1/6이다.

```text
Layer당 토큰 하나: [K/V=2][KV Head=2][Head Dimension=128]
원소 수: 2 × 2 × 128 = 512
FP16: 512 × 2 bytes = 1,024 bytes / Layer
전체 28 Layers: 28,672 bytes = 28 KiB / token
Block: 16 × 28 KiB = 448 KiB
전체 Pool: 9,606 × 448 KiB ≈ 4.10 GiB
```

일반적인 full-attention 모델에서 토큰당 이론 KV 용량은 `2 × Layers × KV Heads × Head Dimension × bytes_per_element`로 계산한다.

### 9.2 Block Pool과 할당

생성 길이는 종료 조건에 도달하기 전까지 확정할 수 없다. 요청마다 최대 컨텍스트 전체를 별도로 예약하면 사용하지 않는 공간이 커진다. vLLM은 서버 시작 시 KV Cache Pool을 확보하고 고정 크기 블록을 요청별로 배정하거나 반환한다.

파일: `vllm/v1/core/kv_cache_manager.py` — `allocate_slots()`

요청마다 전체 계산 진행 토큰 수와 블록 목록을 관리한다. 블록마다 별도의 채움 인덱스를 저장하는 방식이 아니라, 요청의 토큰 진행 상태를 기준으로 필요한 총 블록 수와 추가 블록 수를 계산한다.

```text
필요 토큰 수 = min(계산 완료 토큰 + 이번에 계산할 토큰 + lookahead, max_model_len)
필요 블록 수 = ceil(필요 토큰 수 / block_size)
추가 블록 수 = max(0, 필요한 블록 수 - 이미 확보한 블록 수)
```

위 식은 prefix 공유, sliding window, 외부 KV 전송 등이 없는 본 실험의 단순화된 full-attention 조건이다. 실제 `allocate_slots()`는 cache coordinator에 필요한 추가 블록 수 계산 및 할당을 위임하며, 여유 블록이 부족하면 `None`을 반환한다. 요청이 완료되면 사용 블록을 Pool로 반환한다.

마지막으로 생성된 토큰은 다음 iteration에서 모델 입력으로 처리될 때 K, V가 계산되므로, 출력 토큰 수와 실제 계산 완료 토큰 수는 순간적으로 다를 수 있다.

### 9.3 Block Table 및 Slot Mapping

파일: `vllm/v1/worker/block_table.py` — `compute_slot_mapping()`

Block Table은 요청별 논리 블록 번호를 KV Cache Pool의 물리 블록 ID로 연결한다. 물리 블록이 연속될 필요는 없다. Slot Mapping은 이번 iteration에서 계산된 각 토큰을 KV Cache 어디에 저장할지 나타낸다.

예: 요청 A의 Block Table이 `[4, 1, 5]`, 토큰 위치가 35(0-based), 블록 크기가 16인 경우.

```text
논리 블록 = 35 // 16 = 2
물리 블록 = block_table[2] = 5
블록 내부 offset = 35 % 16 = 3
slot index = 5 × 16 + 3 = 83
```

![Block Table에서 물리 블록 및 Slot Index를 찾는 예시](figures/kv_slot_mapping.png)

Slot Index는 요청의 토큰 수 또는 여러 요청의 토큰 수 합계가 아니라 KV Cache Pool에서의 평탄화된 저장 위치다. 그림은 주소 매핑을 설명하기 위한 개념도이며 실제 요청의 블록 배치를 캡처한 것이 아니다. NHD/HND의 실제 바이트 주소는 stride에 따라 달라진다.

### 9.4 KV Cache 쓰기 및 Attention 읽기

파일: `vllm/v1/attention/backends/flash_attn.py` — `FlashAttentionImpl.forward()`

Layer별 KV Cache의 논리적 shape는 다음과 같다.

```python
(2, num_blocks, block_size, num_kv_heads, head_size)
# 본 실험: (2, 9606, 16, 2, 128)
```

```python
key_cache, value_cache = kv_cache.unbind(0)
reshape_and_cache_flash(
    key, value, key_cache, value_cache,
    attn_metadata.slot_mapping,
    self.kv_cache_dtype, layer._k_scale, layer._v_scale,
)
```

GPU에서 이미 계산된 새 K, V를 Slot Mapping으로 지정한 위치에 저장한다. CPU에서 계산된 KV를 전송하는 작업이 아니라 GPU 메모리 내 K/V 저장 작업이다. 캐시 dtype에 따라 변환이 포함될 수 있으며, 여기서는 FP16을 사용한다.

```python
# 핵심 인자만 발췌
flash_attn_varlen_func(
    q=query[:num_actual_tokens],
    k=key_cache, v=value_cache,
    cu_seqlens_q=attn_metadata.query_start_loc,
    seqused_k=attn_metadata.seq_lens,
    block_table=attn_metadata.block_table,
    # 기타 인자 생략
)
```

Block Table과 요청별 유효 길이를 Attention 연산에 전달하여 분산된 물리 블록을 참조한다. Python 호출부에서는 전체 KV를 연속 배열로 재배치하는 작업이 없다. Attention 커널 내부의 상세 메모리 접근 및 타일링은 분석 범위에 포함하지 않았다.

### 9.5 CUDA 저장 커널

파일: `csrc/cache_kernels.cu` — `reshape_and_cache_flash_kernel()`

```cpp
const int64_t token_idx = blockIdx.x;
const int64_t slot_idx = slot_mapping[token_idx];
if (slot_idx < 0) return;
const int64_t block_idx = slot_idx / block_size;
const int64_t block_offset = slot_idx % block_size;
```

CUDA Block은 스레드 실행 그룹이며, KV Cache Block은 메모리 공간이다. 이 커널에서는 CUDA Block 하나가 이번 iteration의 토큰 하나를 담당한다. Slot Index에서 물리 블록 및 offset을 복원하고 stride를 적용하여 원본과 목적지 주소를 계산한다.

```cpp
key_dst = key_cache + block_idx * block_stride
                    + block_offset * page_stride;
```

| Layout | 물리 저장 순서 | 복사 방식 |
|---|---|---|
| NHD | `[Block][Token][Head][Dimension]` | 한 토큰의 Head 데이터가 연속되어 Thread에 분배 |
| HND | `[Block][Head][Token][Dimension]` | Head별 주소를 계산하고 Warp 단위로 작업 분배 |

NVIDIA GPU는 Block을 SM에 배정하며 Block 내부 스레드를 32개씩 Warp로 구성한다. HND 경로는 `threadIdx.x & 31`로 Warp 내부 lane을, `threadIdx.x >> 5`로 Warp ID를 구해 Head별 복사를 분배한다. 같은 Warp에 동일한 복사 명령을 수행하는 작업을 배정하여 서로 다른 데이터에 병렬 접근하도록 구현한다.

FP16에서 `VEC_SIZE = 8`이므로 정렬 조건을 만족하는 구간은 8개 원소(16 bytes)씩 벡터화하여 복사할 수 있다. 이는 여러 Thread에 작업을 분배하는 병렬화와 구별된다. 실제 런치의 Thread 수, 활성 Layout, 메모리 트랜잭션 및 GPU 자원 활용률은 별도로 측정하지 않았다.

## 10. Long Context 성능 실험

### 10.1 측정 방법

동시 요청 수를 1로 고정하고 입력 길이만 증가시켰다. [ENVIRONMENT.md](ENVIRONMENT.md)의 32,768 최대 길이 서버 설정을 사용한다. 최대 컨텍스트 예산에서 출력 128 tokens를 뺀 값을 목표 입력 길이로 설정했다. 조건별 요청 16개, seed 42, EOS 무시. 최대 모델 길이 32,768, iteration당 토큰 예산 2,048로 설정했다.

```bash
for L in 2048 4096 8192 16384 32768; do
    vllm bench serve --backend vllm \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --dataset-name random --random-input-len "$((L - 128))" \
        --random-output-len 128 --random-range-ratio 0 \
        --num-prompts 16 --request-rate inf --max-concurrency 1 \
        --ignore-eos --seed 42 --metric-percentiles 50,95,99 \
        --save-result --result-dir data \
        --result-filename "vllm_context_${L}.json"
done
```

### 10.2 측정 결과

5개 조건에서 각각 16/16 요청 성공, 총 80/80 요청 성공. 각 조건의 총 출력은 2,048 tokens.

| Context 예산 | 총 실제 입력 | 시간(s) | Output tok/s | 평균 TTFT(ms) | P95 TTFT(ms) | 평균 TPOT(ms) | P95 TPOT(ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 30,671 | 23.34 | 87.74 | 149.84 | 157.07 | 10.31 | 10.90 |
| 4,096 | 63,324 | 25.77 | 79.48 | 319.42 | 333.52 | 10.16 | 10.50 |
| 8,192 | 128,942 | 31.73 | 64.54 | 710.24 | 719.89 | 10.02 | 10.35 |
| 16,384 | 260,096 | 48.12 | 42.56 | 1,723.06 | 1,746.57 | 10.11 | 10.22 |
| 32,768 | 522,240 | 97.16 | 21.08 | 4,668.14 | 4,739.97 | 11.06 | 11.18 |

![컨텍스트 예산별 평균 및 P95 TTFT](figures/context_ttft.png)

![컨텍스트 예산별 평균 및 P95 TPOT](figures/context_tpot.png)

![컨텍스트 예산별 출력 처리량](figures/context_throughput.png)

### 10.3 분석

Context 예산 2K→32K에서 평균 TTFT는 149.84→4,668.14 ms(31.15배), 평균 TPOT는 10.31→11.06 ms(약 7.3% 증가)로 변화했다. 출력 처리량은 87.74→21.08 tok/s(약 76.0% 감소)였다.

표준 Full Attention에서 Prefill의 Attention 연산량은 입력 길이 N에 대해 O(N²), KV Cache 저장량은 O(N)이다. Decode에서는 이전 토큰의 K, V를 재계산하지 않지만, 현재 Query가 기존 K, V를 참조하는 비용은 문맥 길이와 함께 증가한다. 따라서 KV Cache가 Decode의 문맥 길이 의존성을 제거하는 것은 아니다.

이번 측정에서는 입력 길이 증가의 영향이 주로 TTFT에 나타났다. 32K의 목표 입력 32,640 tokens는 2,048 token budget보다 크므로, 단일 요청이라도 Prefill이 여러 iteration에 나뉘는 구성이다. TPOT 변화가 상대적으로 작았던 정확한 이유는 GPU 프로파일링을 하지 않았으므로 특정 연산이나 메모리 대역폭에 귀속할 수 없다. TTFT에는 순수 Prefill 연산 외의 스케줄링 및 클라이언트 응답 수신 비용도 포함된다.

## 11. Long Context 메모리 실험

### 11.1 측정 방법

위 성능 실험과 동일한 조건으로 별도 실행하면서 `/metrics` 및 `nvidia-smi`를 수집했다. 각 측정 반복에서 0.2초 대기하도록 구성했으며 명령 실행 시간 때문에 실제 샘플 간격은 더 길 수 있다.

```bash
curl -fsS http://127.0.0.1:8000/metrics
nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits
```

KV Cache 사용률은 `vllm:kv_cache_usage_perc`에서 읽는다. 사용 블록 수는 `round(사용률 × (9606 - 1))`로 역산하고, 사용 용량은 블록 수에 448 KiB를 곱해 계산한다. 예약된 Null Block 하나는 사용 가능한 블록에서 제외한다.

### 11.2 KV Cache와 VRAM 측정 결과

| Context 예산 | 샘플 수 | 최대 KV 사용률 | 역산 Block | 이론 Block | 역산 KV(MiB) | VRAM 최소(MiB) | VRAM 최대(MiB) | 변동(MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 135 | 1.333% | 128 | 128 | 56 | 10,827 | 10,865 | 38 |
| 4,096 | 136 | 2.665% | 256 | 256 | 112 | 10,825 | 10,827 | 2 |
| 8,192 | 166 | 5.331% | 512 | 512 | 224 | 10,825 | 10,825 | 0 |
| 16,384 | 234 | 10.661% | 1,024 | 1,024 | 448 | 10,820 | 10,857 | 37 |
| 32,768 | 437 | 21.322% | 2,048 | 2,048 | 896 | 10,817 | 10,823 | 6 |

모든 조건의 최대 Running은 1, 최대 Waiting은 0이었다.

![컨텍스트 예산별 최대 KV Pool 사용률](figures/context_kv_usage.png)

![사용 중인 KV Cache와 전체 GPU VRAM 비교](figures/context_vram_vs_kv.png)

동일한 MiB 축을 사용했다. 전체 GPU VRAM은 샘플의 최대값이며, KV 사용량은 해당 조건의 사용률 기반 역산값이다. 두 값은 별도로 합산할 수 있는 메모리 항목이 아니다.

### 11.3 모니터링 동시 실행 시 성능

| Context | 시간(s) | Output tok/s | 평균 TTFT(ms) | P95 TTFT(ms) | 평균 TPOT(ms) | P95 TPOT(ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 22.95 | 89.25 | 147.45 | 151.77 | 10.13 | 10.37 |
| 4K | 26.46 | 77.41 | 321.37 | 329.41 | 10.49 | 10.73 |
| 8K | 33.61 | 60.93 | 713.13 | 724.37 | 10.93 | 11.64 |
| 16K | 49.75 | 41.16 | 1,741.48 | 1,772.58 | 10.77 | 11.52 |
| 32K | 98.87 | 20.71 | 4,750.71 | 4,823.76 | 11.25 | 11.37 |

모든 조건에서 16/16 요청 성공. 두 번의 독립 실행에서 TTFT 증가와 출력 처리량 감소 경향이 반복되었다. 모니터링으로 인한 오버헤드만을 분리한 실험은 아니다.

### 11.4 분석

역산된 최대 사용 블록 수는 모든 조건에서 이론 상한과 일치했다. Context 예산 2K→32K에서 KV Pool 내부 사용량은 56→896 MiB(16배) 증가했지만 GPU 전체 점유량의 관측 범위는 10,817~10,865 MiB로, 차이는 48 MiB였다.

이는 서버 시작 시 KV Pool을 사전 할당하고 요청마다 그 내부의 블록만 재배정하는 코드 구조와 일치한다. 개별 요청이 종료될 때 반환되는 것은 KV Pool 내부의 사용 권한이며, Pool 자체가 GPU 메모리에서 매번 해제되는 것은 아니다.

`nvidia-smi`는 vLLM 프로세스만이 아니라 GPU 전체 메모리 점유량을 측정한다. KV 블록 수 또한 직접 계수한 값이 아니라 샘플링된 사용률에서 역산한 값이므로 측정 범위를 구분해야 한다.

## 12. Needle-in-a-Haystack 정보 회상 실험

### 12.1 구현 및 측정 방법

합성 배경 문서에 하나의 정답 근거를 삽입하고 문서 마지막에 질문을 배치했다. 근거는 `The access code for Project Orion is 583729.`와 같은 형식이며 숫자 코드는 반복 번호마다 변경한다. 배경 문서 및 정답 코드는 동일 trial에서 길이와 위치 조건 간에 재사용한다.

| 조건 | 설정 |
|---|---|
| Context 예산 | 2K, 4K, 8K, 16K, 32K |
| 실제 입력 토큰 | 각각 1,920 / 3,968 / 8,064 / 16,256 / 32,640 |
| 근거 위치 | 배경 토큰 기준 10%, 50%, 90% |
| 반복 | 조건별 5회, 총 75회 |
| 출력 한도 | 128 tokens (EOS 허용) |
| Temperature / Seed | 0 / 42 |
| 동시 요청 | 1 |
| 채점 | 출력 양끝 공백 제거 후 정답 문자열과 Exact Match |

실제 로컬 실행 코드: `~/llm-workspace/scripts/needle_test.py` (원본 스크립트는 이 압축본에 미포함)

```python
filler_length = length - MAX_OUTPUT - len(prefix_ids) - len(suffix_ids) - len(needle_ids)
start = int(filler_length * position)
filler = filler_ids[:filler_length]
prompt = prefix_ids + filler[:start] + needle_ids + filler[start:] + suffix_ids
assert len(prompt) == length - MAX_OUTPUT
```

모델의 Chat Template을 적용한 입력을 Token ID 배열로 구성하고 `/v1/completions`의 Streaming API에 전달한다. 응답의 `usage.prompt_tokens`와 입력 배열 길이의 일치 여부를 검사한다. 첫 번째 비어 있지 않은 출력 수신 시점을 TTFT로 기록한다.

```python
correct = int(result["response"] == answer)
```

### 12.2 측정 결과

| Context | 실제 입력 | 10% 정답 | 50% 정답 | 90% 정답 | 전체 정답률 |
|---:|---:|---:|---:|---:|---:|
| 2K | 1,920 | 5/5 | 5/5 | 5/5 | 100% |
| 4K | 3,968 | 5/5 | 5/5 | 5/5 | 100% |
| 8K | 8,064 | 5/5 | 5/5 | 5/5 | 100% |
| 16K | 16,256 | 5/5 | 5/5 | 5/5 | 100% |
| 32K | 32,640 | 5/5 | 5/5 | 5/5 | 100% |
| 전체 | — | 25/25 | 25/25 | 25/25 | 75/75 (100%) |

![컨텍스트 예산 및 정답 위치별 Exact Match](figures/needle_accuracy.png)

| Context | 10% TTFT(ms) | 50% TTFT(ms) | 90% TTFT(ms) | 전체 평균(ms) |
|---:|---:|---:|---:|---:|
| 2K | 184.34 | 156.13 | 154.36 | 164.94 |
| 4K | 371.48 | 369.32 | 363.07 | 367.96 |
| 8K | 902.18 | 910.13 | 903.03 | 905.11 |
| 16K | 2,503.88 | 2,515.85 | 2,508.85 | 2,509.53 |
| 32K | 7,721.94 | 7,663.34 | 7,614.16 | 7,666.48 |

![정답 삽입 위치별 평균 TTFT](figures/needle_ttft.png)

![Random Token Benchmark와 Needle Test의 평균 TTFT](figures/context_workload_ttft.png)

### 12.3 분석

32K까지 모든 위치에서 정답을 반환했다. 본 실험에서는 길이 증가에 따른 회상 정확도 저하나 중간 위치에서의 정확도 저하(Lost in the Middle)가 관측되지 않았다.

다만 정답과 유사한 혼동 정보가 없고, 단일 문장에서 6자리 숫자를 추출하는 문제이며 반복도 조건당 5회에 불과하다. 이 결과는 해당 합성 데이터에서의 단일 정보 회상 능력을 보여주며, 일반적인 장문 이해·추론 능력이나 위치 편향이 없음을 입증하지 않는다.

평균 TTFT는 2K에서 약 0.165초, 32K에서 약 7.666초로 증가했다. 각 길이에서의 위치별 차이보다 길이 간 차이가 크게 나타났다. 32K의 Needle Test TTFT는 Random Token Benchmark의 4.668초보다 약 64.2% 높다. 입력 토큰 배열 및 클라이언트 측정 구현이 다르고 별도 실행이므로 그 차이의 원인을 특정 연산에 귀속할 수 없다. 첫 요청의 초기 실행 비용도 별도로 분리하지 않았다.

## 13. 기술적 결론 및 측정 한계

- GPU Kernel 누적 시간, GPU Projection, 온라인 TTFT·TPOT, 서비스 E2E는 서로 다른 계층의 시간 지표다.
- vLLM 단일 요청의 반복 기준선에서 TTFT 16.390ms, TPOT 11.006ms/token, 전체 출력 처리량 90.499 tokens/s를 확보하였다.
- IBM V1에서는 첫 상태 이벤트가 평균 2.709ms에 도착하지만 검증된 답변은 약 12.043초 후 도착한다. 상태 이벤트를 TTFT로 간주하면 안 된다.
- 30회 IBM 기준선에서 반복 Planning이 주요 지연 구간이었으며, 내부 계측 1회에서 Controller 7회가 생성 21회로 연결되는 것을 확인하였다. 12회는 중복 도구 요청으로 이어진 생성 호출이다.
- TTFT·TPOT 개선은 개별 모델 호출을 가속하고, Agent 정책 개선은 호출 횟수를 줄이는 별도 최적화 영역이다. 실제 Agent 최적화 효과는 측정하지 않았다.
- 내부 계측은 Streamer의 CPU 전달 비용을 포함하며 순수 GPU 실행 시간이 아니다. 검증 분류 모델의 시간은 생성 계측에 포함되지 않는다. 서비스 요청 시작부터 첫 내부 생성 토큰까지의 공통 시계 기준 지연은 확인되지 않았다.
- 내부 계측 실행의 E2E가 기준선보다 짧았으나 계측 패치의 가속 효과로 해석하지 않는다. 전력 제한·클럭·백그라운드 부하·표본 수가 통제된 전후 비교가 아니다.
- 온라인 서빙 두 기준선은 워크로드 및 실행 환경이 서로 다르며, 동시 요청 1개로 고정하였다. 관측된 요청 처리량은 최대 서버 용량이나 배칭 효과를 나타내지 않는다.
- GPU 사용량은 전체 장치의 샘플링 기반 최대이며 모델 전용 메모리 또는 실제 연속 시간 최대가 아니다. 실제 샘플링 간격은 설정값보다 길었다.

### 동시 요청, KV Cache 및 장문 처리

| 관측 결과 | 코드 및 이론에 따른 판단 |
|---|---|
| 동시 요청 1→32에서 출력 처리량 10.81배 증가 | 여러 요청의 토큰을 함께 처리하는 batching 구조와 일치하며, 개별 응답 지연과의 trade-off가 존재한다. |
| 동시 요청 증가 시 Waiting 발생 | KV Pool 사용률이 낮은 상태에서도 대기가 관측되었다. 토큰 예산 등 스케줄링 제약이 가능한 원인이지만 인과는 확정되지 않았다. |
| Context 증가에 따라 KV 사용 블록이 선형 증가 | 토큰당 KV 크기가 고정되어 있고, 요청별 진행 토큰 수에 따라 블록을 할당하는 구조와 일치한다. |
| KV 사용량 16배 증가에도 VRAM 변동 폭 48 MiB | 사전 확보된 KV Pool 내부에서 블록을 재사용하는 구조와 일치한다. |
| Context 2K→32K에서 TTFT 31.15배, TPOT 약 7.3% 증가 | 장문 비용이 이번 워크로드에서는 첫 토큰 지연에 집중되었다. Full Attention의 Prefill 비용 증가 및 KV 재사용 특성과 일치한다. |
| Needle Test 75/75 성공 | 최대 32K 예산에서 단일 명시 정보 회상을 검증했다. 일반 장문 추론이나 모델 간 품질 우위를 검증한 결과는 아니다. |

## 측정 원본

| 파일 | 내용 |
|---|---|
| [vllm_serving_baseline.json](data/vllm_serving_baseline.json) | vLLM 워밍업·본 측정·GPU 샘플·토큰 수신 원본 |
| [streaming_128_tokens.txt](data/streaming_128_tokens.txt) | 128토큰 예비 반복 측정 |
| [ibm_serving_baseline.json](data/ibm_serving_baseline.json) | IBM 워밍업·본 측정·SSE 이벤트·GPU 샘플 |
| [ibm_generation_timing.jsonl](data/ibm_generation_timing.jsonl) | 내부 생성 호출별 토큰 수신 원본 |
| [ibm_generation_summary.json](data/ibm_generation_summary.json) | 내부 생성 통계 집계 |

5토큰 예비 반복 측정 및 서버 초기화 설정은 제공된 터미널 출력에 근거한다. 오프라인 결과는 기존 저장소의 `RESULTS.md`에 기록된 `vllm_inference.nsys-rep`, `cuda_test.nsys-rep`, `cuda_test_new.nsys-rep`, `vllm_inference_new.nsys-rep`, `inference_only.nsys-rep`, `prefill_decode.nsys-rep`의 `nsys stats` 요약에 근거한다. 해당 `.nsys-rep` 파일은 이 결과 묶음에 포함되지 않는다.

### 동시 요청 및 Long Context의 추가 측정 자료

아래는 실제 실행 명령에서 사용한 `~/llm-workspace/` 기준 경로다. 이 압축본에는 해당 원본이 없으므로 존재하지 않는 로컬 링크를 만들지 않는다. 수치는 제공된 실행 로그 및 집계 출력의 정밀도를 유지하였다.

| 로컬 경로 | 내용 |
|---|---|
| `data/vllm_concurrency_{1,2,4,8,16,32}.json` | 동시 요청별 성능 결과 |
| `data/vllm_concurrency_*_metrics.csv` | 동시 요청별 Running/Waiting 및 KV 사용률 |
| `data/vllm_concurrency_*_metrics_run.json` | 동시 요청 모니터링 실행 결과 |
| `data/vllm_context_{2048,4096,8192,16384,32768}.json` | 입력 길이별 성능 결과 |
| `data/vllm_context_*_metrics.csv` | KV 사용률, VRAM 및 요청 상태 |
| `data/vllm_context_*_metrics_run.json` | 입력 길이별 모니터링 실행 결과 |
| `data/vllm_context_server_metrics.txt` | 서버 KV Cache 설정 |
| `scripts/needle_test.py` | 로컬 정보 회상 실험 코드 |
| `data/needle_results.csv` | 정보 회상 요청별 결과 |

동시 요청 성능과 장문 성능은 벤치마크 출력, 동시 요청 상태 및 KV 사용률은 기록된 집계값, 장문 메모리는 샘플 집계 출력, Needle은 75개 응답 및 위치별 집계 로그에 근거한다. 블록 용량은 모델 구조를 바탕으로 계산하였으며 블록 수는 사용률 기반 역산값이다. 해당 원본 CSV·JSON을 전수 재집계하거나 GPU 실험을 재실행한 것은 아니다.

추가 그래프는 [scripts/plot_batching_context.py](scripts/plot_batching_context.py)의 기록된 수치로 재생성할 수 있다. NumPy와 Matplotlib을 사용하는 시각화 스크립트로, 모델 추론이나 원본 데이터 재집계를 수행하지 않는다. Slot Mapping 그림은 실제 GPU 주소 캡처가 아닌 계산 예제에 따른 구조도이며 [Graphviz 원본](figures/kv_slot_mapping.dot)을 함께 보존한다.

## FP16 공통 범용 품질 기준선

고정 90문항의 원본 ID, 프롬프트, 정답 및 순서를 동결 데이터와 대조하고, 정오답과 저장된 지연시간을 재집계했다. HumanEval은 저장된 Docker 채점 결과를 사용했으며 코드 재실행은 하지 않았다. Runner 오류는 없었다.

| 조건 | MMLU-Pro Accuracy | HumanEval pass@1 |
|---|---:|---:|
| Ollama FP16 (기존 ModelEvaluation) | 19/70 (27.14%) | 10/20 (50%) |
| vLLM FP16 | 19/70 (27.14%) | 10/20 (50%) |
| vLLM AWQ 1.5B (Model Routing) | 15/70 (21.43%) | 7/20 (35%) |

![FP16 and AWQ quality](figures/common_quality_fp16.png)

FP16의 MMLU-Pro 파싱 실패 및 길이 제한 도달은 0건이고 HumanEval은 10건 통과, 10건 실패(파싱 실패·길이 제한 0건)였다. Ollama와 vLLM의 집계 결과가 같지만 Ollama 원본과 문항별 비교는 수행하지 않았다. AWQ 대비 FP16은 MMLU-Pro 5.71%p, HumanEval 15%p 높다. 엔진 설정 차이 및 표본 크기, FP16 snapshot revision 미고정으로 양자화의 독립 효과를 확정하지 않는다.

| 모델 | Task | TTFT p50/p95 (ms) | TPOT p50/p95 (ms) | E2E p50/p95 (ms) | 평균 E2E (ms) | 평균 출력 tokens |
|---|---|---:|---:|---:|---:|---:|
| base-fp16 | mmlu_pro | 29.19 / 123.30 | 5.77 / 20.98 | 71.99 / 318.06 | 110.42 | 6.80 |
| base-fp16 | humaneval | 29.55 / 88.02 | 7.50 / 11.39 | 484.86 / 1944.51 | 746.56 | 89.35 |

성능 지표는 자연 종료를 허용한 가변 출력 품질 평가의 관측값이며 기존 128-token 고정 출력 성능 기준선의 대체 지표가 아니다. 원본과 환경은 [ENVIRONMENT.md](ENVIRONMENT.md) 및 [공통 평가 결과](../model-routing/results/supplemental_quality/stage4/)에 기록한다.
