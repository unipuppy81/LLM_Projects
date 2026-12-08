# vLLM 추론 실행 및 GPU 프로파일링 결과

## 1. 실험 환경 및 비교 조건

동일 모델의 Prefill·Decode 실행 경로와 GPU Kernel 실행 특성을 비교하였다. Nsight Systems 버전별 GPU 활동 수집 여부와 모델 초기화 포함 여부에 따른 측정 결과도 비교하였다.

| 항목 | 설정 |
|---|---|
| GPU | 단일 GPU, VRAM 12 GiB |
| OS | WSL2 / Ubuntu 22.04 |
| CUDA Toolkit / PyTorch | 12.8 / 2.8.0+cu128 |
| Inference Engine | vLLM 0.10.2 (V1, 소스 빌드) |
| 모델 | Qwen/Qwen2.5-1.5B-Instruct, 28 Decoder Layers |
| 자료형 / Attention | FP16 / FlashAttention |
| TP / PP / DP | 1 / 1 / 1 |
| 실행 방식 | Eager, CUDA Graph 비활성화 |
| Prefix Cache / Chunked Prefill | 비활성화 / 활성화 |
| 최대 시퀀스 길이 / GPU 메모리 사용률 설정 | 2,048 / 0.7 |
| Sampling | Greedy (temperature=0.0), max_tokens=5, ignore_eos=True |
| Profiler | Nsight Systems 2024.6.2 / 2025.6.3 |

## 2. 추론 실행 결과

| 항목 | 실제 결과 |
|---|---|
| 입력 문자열 | `The capital of South Korea is` |
| 입력 토큰 수 | 6 |
| 생성 문자열 | ` Seoul. The capital of` |
| 생성 Token IDs | `[50189, 13, 576, 6722, 315]` |
| Prefill / Decode 실행 횟수 | 1 / 4 |
| 모델 가중치 메모리 | 2.8876 GiB |
| KV Cache 메모리 | 4.09 GiB |
| KV Cache 용량 | 153,024 tokens |

실행 경로: `EngineCore.step()` → `Executor` → `GPUWorker` → `GPUModelRunner` → Model Forward → Logits → Sampling → `Scheduler.update_from_output()`.

Prefill과 Decode는 공통 모델 실행 경로를 사용한다. 이번 단일 요청에서는 Prefill로 입력 토큰 6개를 처리하여 첫 토큰을 생성하고, Decode 4회로 나머지 토큰을 생성하였다.

## 3. Nsight Systems 버전별 비교

| 측정 대상 | 2024.6.2 | 2025.6.3 |
|---|---|---|
| PyTorch CUDA 행렬 곱셈 실행 | 성공 | 성공 |
| PyTorch GPU Kernel 데이터 수집 | 실패 | 성공 |
| vLLM 추론 실행 | 성공 | 성공 |
| vLLM CUDA API 데이터 수집 | 성공 | 성공 |
| vLLM GPU Kernel 데이터 수집 | 실패 | 성공 |

동일한 CUDA·PyTorch·vLLM 환경에서 Nsight Systems 버전 변경 후 GPU Kernel 데이터가 수집되었다. 구버전의 수집 실패에 대한 내부 원인은 확인되지 않았다.

### CUDA 행렬 곱셈 검증 결과 (2025.6.3)

FP32 2,048 × 2,048 행렬 곱셈 100회에서 CUTLASS `cutlass_80_simt_sgemm_256x128_8x4_nn_align1` Kernel이 100회 실행되었다.

| 누적 시간 | 평균 | 최소 | 최대 |
|---:|---:|---:|---:|
| 83.433 ms | 0.834 ms | 0.792 ms | 0.865 ms |

## 4. 초기화 포함 여부에 따른 GPU 실행 비교

CUDA Profiler API로 모델 초기화와 워밍업을 제외한 `llm.generate()` 구간을 별도로 수집하였다.

| 항목 | 초기화 포함 | 추론 구간만 |
|---|---:|---:|
| GPU Kernel 누적 실행 시간 | 460.614 ms | 26.530 ms |
| SiLU + Multiply 실행 횟수 | 196 | 140 |
| Fused Add RMSNorm 실행 횟수 | 392 | 280 |
| RoPE 실행 횟수 | 196 | 140 |
| 최종 RMSNorm 실행 횟수 | 7 | 5 |
| ArgMax 실행 횟수 | 9 | 5 |

초기화 포함 측정의 Kernel 누적 시간은 추론 구간만 측정한 결과의 약 17.36배였다. 서로 다른 실행에서 수집한 값이며, 이 차이를 추론 최적화 효과 또는 응답 시간 개선으로 해석하지 않는다.

### 초기화 포함 메모리 전송 및 CUDA API

| 메모리 작업 | 횟수 | 전송량 (MB) | 누적 시간 (ms) |
|---|---:|---:|---:|
| Host → Device | 573 | 3,112.716 | 391.300 |
| Device → Device | 116 | 622.674 | 1.795 |
| Device → Host | 5 | 표시 정밀도 미만 | 0.006 |
| Memset | 173 | 0.111 | 0.111 |

| CUDA API | 호출 횟수 | CPU 측 누적 호출 시간 (ms) |
|---|---:|---:|
| cudaLaunchKernel | 2,144 | 621.821 |
| cudaStreamSynchronize | 543 | 436.919 |
| cudaMemcpyAsync | 694 | 432.860 |
| cudaMalloc | 130 | 239.331 |

메모리 전송 및 API 통계에는 가중치 로딩과 초기화 작업이 포함된다. CPU 측 API 호출 시간은 GPU Kernel 실행 시간과 별개의 지표다.

## 5. 순수 추론 GPU Kernel 분포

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

상위 4개 행렬 연산 Kernel은 전체 Kernel 누적 시간의 81.8%를 차지하였다(반올림 전 수치 기준). 표에는 주요 Kernel만 표시했으며 전체 누적 시간은 26.530 ms이다.

## 6. Prefill / Decode 비교

NVTX로 `EngineCore.step()`의 모델 실행 위임 구간을 구분하였다. 현재 단일 요청·6토큰 Prompt·Speculative Decoding 미사용 조건에서만 토큰 수를 기준으로 Prefill(6)과 Decode(1)를 분리하였다.

![Prefill과 Decode 실행 시간 비교](figures/prefill_decode.png)

| 측정 항목 | Prefill (1회) | Decode (4회) |
|---|---:|---:|
| 실행 횟수 | 1 | 4 |
| GPU Projection 누적 시간 (ms) | 88.831 | 115.214 |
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

GPU Projection 기준 Prefill은 Decode 평균의 약 3.08배이며, Kernel 누적 시간 기준으로는 약 1.15배이다. GPU Projection은 연결된 GPU 작업의 실행 범위이며 작업 사이의 간격을 포함할 수 있다. Kernel 누적 시간은 개별 Kernel 실행 시간의 합계로, 두 지표 모두 전체 요청 응답 시간과 동일하지 않다.

### 주요 Kernel 실행 횟수 비교

| Kernel | Prefill | Decode 전체 | Decode 회당 |
|---|---:|---:|---:|
| FlashAttention | 28 | 112 | 28 |
| SiLU + Multiply | 28 | 112 | 28 |
| RoPE | 28 | 112 | 28 |
| KV Cache 저장 | 28 | 112 | 28 |
| Fused Add RMSNorm | 56 | 224 | 56 |
| 최종 RMSNorm | 1 | 4 | 1 |
| ArgMax | 1 | 4 | 1 |

28개 Decoder Layer를 5회 실행할 때 예상되는 140회의 Layer 단위 연산이 실제 FlashAttention, SiLU, RoPE, KV Cache 저장 횟수와 일치하였다. Prefill에서는 GEMM 계열, Decode에서는 GEMV·GEMM 계열이 주요 Kernel로 관찰되었다.

## 7. 기술적 결론

- 동일한 모델 Forward 경로에서 Prefill과 Decode가 수행되며, 입력 규모에 따라 선택되는 행렬 연산 Kernel이 달라진다.
- KV Cache 재사용 여부와 관계없이 각 iteration에서 모델의 Decoder Layer 전체를 실행한다는 점이 Kernel 실행 횟수로 확인된다.
- 짧은 Prompt의 추론 구간에서는 상위 행렬 연산 Kernel의 누적 시간이 지배적이었다.
- GPU Projection과 Kernel 누적 시간의 차이는 GPU 작업 사이의 간격 등도 실행 범위에 포함될 수 있음을 보여준다. 그 차이를 특정 CPU 병목이나 GPU 유휴 시간으로 단정하지 않는다.
- 본 결과는 단일 요청, 짧은 Prompt, Eager 실행의 단회 프로파일링이다. 일반적인 추론 성능, TTFT, TPOT, 처리량 또는 GPU 사용률을 나타내지 않는다. 일부 로그의 음수 엔진 초기화 시간(-0.32초)은 측정 이상으로 제외하였다.

측정 원본: `vllm_inference.nsys-rep`, `cuda_test.nsys-rep`, `cuda_test_new.nsys-rep`, `vllm_inference_new.nsys-rep`, `inference_only.nsys-rep`, `prefill_decode.nsys-rep`의 사용자 제공 `nsys stats` 출력. 보고서에는 원본 프로파일 파일 자체가 포함되지 않는다.
