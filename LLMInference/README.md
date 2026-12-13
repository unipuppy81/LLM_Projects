# LLMInference

**LLM Inference Engine Analysis & GPU Optimization**

LLM의 추론 실행 구조를 소스 코드와 GPU 프로파일링을 통해 분석하고, 모델 정밀도, KV Cache, 스케줄링, GPU 커널 및 실행 방식에 따른 품질·처리량·지연시간·메모리 비용을 비교하는 프로젝트다.

Ollama, vLLM, llama.cpp, SGLang의 엔진 벤치마크와 PyTorch·Triton 기반 연산 구현을 포함한다. 모델 평가부터 서빙 및 GPU 최적화까지 13개 독립 실험으로 구성하며, 핵심 분석 주제는 Quantization, vLLM Internals, Triton Kernel Fusion, CUDA Graph, Inference Engine Comparison이다.

## 1. 핵심 기술 및 대표 성과

| 핵심 기술 | 대표 측정 결과 | 분석 내용 |
|---|---|---|
| **[Quantization](#31-model-quantization)** | Decode 처리량 **2.33배**, 모델 크기 **68.13% 감소** | Ollama FP16 → Q4_K_M, 정확도·메모리·에너지 비교 |
| **[vLLM Internals](#32-vllm-internals)** | 전체 출력 처리량 **93.74 → 1,013.44 tok/s** | 동시 요청 1 → 32, Scheduler·Continuous Batching·PagedAttention·KV Cache |
| **[Triton Kernel Fusion](#33-triton-kernel-fusion)** | 개별 연산 최대 **2.02배 가속**, 커널 호출 **50% 감소**, 대표 Q/K DRAM **47.63% 감소** | 두 연산 직접 구현, 사전 할당 비교 및 BF16 M=4096 카운터 분석 |
| **[CUDA Graph](#34-cuda-graph-optimization)** | C1 처리량 vLLM **42.68%**, SGLang **73.05% 증가**, vLLM Decode 커널 미실행 중앙값 **80.99% 감소** | Graph ON/OFF, Launch API 및 GPU Timeline 분석 |
| **[Inference Engine Comparison](#35-inference-engine-comparison)** | vLLM C32 **1,375.11 tok/s** | vLLM/llama.cpp/SGLang, 입력 512 / 출력 128, 동시성·Prefix Cache 비교 |

추가 최적화 실험에서는 FlashAttention을 적용해 16K Prefill 처리량을 **90.69% 증가**시켰다. [Inference Optimization 결과](inference-optimization/RESULTS.md)

## 2. 분석 범위

```mermaid
flowchart TD
    A["HTTP / Offline Request"] --> B["Tokenizer · Request Scheduling"]
    B --> C["Prefill: 입력 문맥 처리"]
    C --> D["KV Cache · Block Allocation"]
    D --> E["Decode: 다음 토큰 반복 생성"]
    E --> F["Logits · Sampling"]
    F --> G["Token / Text Response"]
    F -->|다음 토큰| E
    C --> H["GPU Model Forward"]
    E --> H
    H --> I["Attention · GEMM/GEMV · Normalization · RoPE"]
    I --> J["CUDA Kernels · Memory Traffic · Launch / Graph Replay"]
```

*추론 실행의 개념적 구조. 실제 스케줄링, 캐시 관리 및 커널 실행 경로는 엔진마다 다르다.*

| 분석 계층 | 주요 내용 |
|---|---|
| Model | 모델 크기, 양자화, 레이어별 민감도, 범용 품질 평가 |
| Engine | Prefill/Decode, Scheduler, Continuous Batching, PagedAttention, KV Cache |
| Serving | Adapter Serving, Model Routing, 동시 요청, Prefix Caching |
| GPU | CUDA Kernel, Triton Fusion, DRAM Traffic, CUDA Graph, GPU Timeline |
| Architecture | MoE Router/Expert 실행 및 VLM의 Vision/Prefill/Decode 분석 |

## 3. 핵심 실험

### 3.1 Model Quantization

Qwen2.5-1.5B-Instruct의 FP16, Q8_0, Q4_K_M을 비교하여 모델 압축과 추론 효율, 정확도 사이의 Trade-off를 분석했다. 별도의 합성 텐서 실험에서는 Tensor-wise / Block-wise 스케일과 양자화 오차를 비교했다.

| 지표 | FP16 | Q8_0 | Q4_K_M |
|---|---:|---:|---:|
| 모델 패키지 크기 (GB) | 3.094 | 1.647 | 0.986 |
| Decode 처리량 중앙값 (tok/s) | 137.12 | 235.51 | 319.71 |
| 요청 Peak VRAM 중앙값 (MiB) | 4,946 | 3,557 | 2,916 |
| MMLU-Pro (70문항) | 27.14% | 22.86% | 15.71% |
| HumanEval pass@1 (20문항) | 50% | 50% | 40% |

![양자화 정확도 비교](ModelQuantization/figures/benchmark_scores.png)

Q4_K_M의 효율 개선과 정확도 하락이 함께 관찰됐다. Q8_0은 해당 표본에서 HumanEval 점수를 유지하면서 모델 크기와 Decode 비용을 낮춘 절충 후보다. 별도로 GPTQ 기반 Early/Middle/Late/Full INT4 양자화를 비교해 부분 양자화의 품질 및 메모리 특성을 분석했다. 별도의 GPTQ 배치 1 실험에서 INT4 구성의 Decode 처리량은 BF16 대비 3.92–5.15% 낮았다.

[ModelQuantization](ModelQuantization/README.md) · [실험 환경](ModelQuantization/ENVIRONMENT.md) · [실험 결과](ModelQuantization/RESULTS.md) · [Layer-wise Quantization](layerwise-quantization/README.md)

### 3.2 vLLM Internals

vLLM V1을 소스 빌드하고 `LLM.generate()`에서 EngineCore, Scheduler, Executor, Worker, GPUModelRunner 및 모델 Forward로 이어지는 실행 경로를 분석했다. Prefill과 Decode의 GPU 커널 실행을 추적하고, Continuous Batching 및 PagedAttention의 요청별 KV Block 할당과 Slot Mapping을 확인했다.

| 동시 요청 수 | 전체 출력 처리량 (tok/s) | 평균 TTFT (ms) | 평균 TPOT (ms/token) |
|---:|---:|---:|---:|
| 1 | 93.74 | 80.98 | 10.11 |
| 32 | 1,013.44 | 612.77 | 26.81 |

동시성 증가로 전체 처리량이 증가했지만 요청별 지연시간도 증가했다. 장문 실험에서는 2K → 32K 입력에서 평균 TTFT가 149.84 → 4,668.14ms로 증가했다. 해당 모델의 KV Cache 용량은 구조상 토큰당 28 KiB, 16-token Block당 448 KiB로 계산된다.

[소스 및 실행 구조](vllm_internals/README.md) · [실험 환경](vllm_internals/ENVIRONMENT.md) · [실험 결과](vllm_internals/RESULTS.md)

### 3.3 Triton Kernel Fusion

분리된 연산에서 발생하는 중간 데이터 저장·재로드와 커널 호출 비용을 줄이기 위해 두 종류의 연산을 Triton으로 직접 융합했다.

- Residual Add + RMSNorm
- Q/K RMSNorm + RoPE

```mermaid
flowchart LR
    subgraph U["Unfused: Residual Add + RMSNorm"]
        A["Input + Residual"] --> B["Add Kernel"] --> C["Intermediate Tensor"] --> D["RMSNorm Kernel"] --> E["Output"]
    end
    subgraph F["Fused Triton Kernel"]
        G["Input + Residual"] --> H["Add + RMSNorm"] --> I["Output"]
    end
```

PyTorch Eager, Native, TorchInductor 및 Triton 구현을 비교하고, CUDA Event 지연시간과 Nsight Systems/Compute의 커널 호출·DRAM 카운터를 측정했다.

| 지표 | Residual Add + RMSNorm | Q/K RMSNorm + RoPE |
|---|---:|---:|
| 사전 할당 P50 Speedup 중앙값 | 1.3027배 | 1.6313배 |
| 사전 할당 P50 Speedup 최대값 | 1.9108배 | 2.0227배 |
| 커널 호출 수 | 2 → 1 | 4 → 2 |
| BF16, M=4096 DRAM Traffic 감소 | 17.53% | 47.63% |
| 최종 독립 수치 검증 | 108/108 | 42/42 |

![DRAM Traffic 비교](triton-kernel-fusion/images/dram_traffic.png)

개별 연산 마이크로벤치마크에서 수치 검증을 통과하면서 커널 호출과 DRAM 트래픽을 줄였다. Q/K M=4096에서는 TorchInductor의 P50이 수동 Triton Fusion보다 낮았다.

[커널 구현 및 실험 방법](triton-kernel-fusion/README.md) · [실험 환경](triton-kernel-fusion/ENVIRONMENT.md) · [실험 결과](triton-kernel-fusion/RESULTS.md)

### 3.4 CUDA Graph Optimization

vLLM과 SGLang에서 CUDA Graph 활성화 전후의 처리량, First Text Latency, TPOT 및 GPU Timeline을 비교했다. 개별 커널 제출 API와 Graph Replay API를 구분하고, Nsight Systems의 GPU Kernel Interval을 병합하여 커널 미실행 시간을 계산했다.

| 벤치마크 지표 (동시 요청 1, 5회) | vLLM OFF | vLLM ON | SGLang OFF | SGLang ON |
|---|---:|---:|---:|---:|
| 처리량 (tok/s) | 90.46 | 129.07 | 77.72 | 134.49 |
| First Text P50 (ms) | 33.16 | 36.71 | 32.58 | 38.14 |
| TPOT P50 (ms/token) | 10.88 | 7.51 | 12.69 | 7.19 |

| 프로파일링 지표 (동시 요청 1, 조건별 1회) | vLLM OFF | vLLM ON | SGLang OFF | SGLang ON |
|---|---:|---:|---:|---:|
| 개별 실행 API 기록 수 | 47,872 | 12,185 | 45,604 | 2,468 |
| GPU 커널 수 | 47,872 | 47,872 | 45,604 | 45,988 |

![CUDA Graph 처리량 비교](cuda-graph-optimization/images/throughput.png)

| vLLM Decode 범위 중앙값 | OFF | ON | 변화 |
|---|---:|---:|---:|
| Decode duration (ms) | 12.082 | 6.594 | -45.42% |
| 커널 시간 합집합 (ms) | 4.941 | 5.257 | +6.40% |
| 커널 미실행 시간 (ms) | 7.153 | 1.360 | -80.99% |
| 범위 내 커널 사이 평균 간격 (µs) | 17.567 | 2.727 | -84.48% |

![Decode 시간축 분석](cuda-graph-optimization/images/decode_timeline.png)

커널 합집합 시간 중앙값은 증가했지만 Decode duration은 감소했다. 개별 실행 API와 커널 사이 공백 감소는 작업 제출 오버헤드 감소 가설을 뒷받침한다.

Graph ON에서 장치 Peak VRAM과 C1 First Text Latency가 증가했다. 출력 텍스트 비교에서도 일부 불일치가 관측됐다. First Text는 HTTP 스트림의 최초 비어 있지 않은 텍스트 수신 시각 기준 TTFT 대용 지표다.

[실험 방법](cuda-graph-optimization/README.md) · [실험 환경](cuda-graph-optimization/ENVIRONMENT.md) · [실험 결과](cuda-graph-optimization/RESULTS.md)

### 3.5 Inference Engine Comparison

vLLM, llama.cpp, SGLang의 동시 요청 처리량, 지연시간, GPU 메모리 및 Prefix Cache 재사용 효과를 비교했다. 성능 비교는 입력 512토큰, 출력 128토큰, 캐시 OFF 조건에서 수행했다.

| 동시 요청 | vLLM | llama.cpp | SGLang |
|---:|---:|---:|---:|
| 1 | 89.14 | 109.80 | 67.94 |
| 2 | 165.06 | 205.77 | 126.83 |
| 4 | 310.34 | 349.77 | 243.45 |
| 8 | 549.21 | 499.90 | 458.36 |
| 16 | 911.89 | 634.00 | 804.98 |
| 32 | 1,375.11 | 644.64 | 1,204.12 |

*묶음별 전체 출력 처리량 중앙값, tok/s.*

![동시성별 엔진 처리량](engine-comparison/images/throughput_concurrency.png)

동시성 1~4에서는 llama.cpp, 8~32에서는 vLLM의 처리량이 가장 높았다. 4,096토큰 Prefix Cache 실험에서는 세 엔진에서 3,968토큰의 실제 재사용을 API 또는 서버 로그로 검증했다.

엔진별 Attention Backend, KV Pool, CUDA Graph 설정 및 GGUF 변환 이력은 [실험 환경](engine-comparison/ENVIRONMENT.md)에 정리했다.

[비교 실험 방법](engine-comparison/README.md) · [실험 환경](engine-comparison/ENVIRONMENT.md) · [실험 결과](engine-comparison/RESULTS.md)

## 4. 전체 실험 목록

5개 핵심 분석 주제와 이를 보완하는 모델 평가, PEFT, 라우팅, llama.cpp, 추론 최적화, 레이어별 양자화, MoE, VLM 실험을 모두 포함한다. 개별 실험의 README는 구현 원리, ENVIRONMENT는 재현 설정, RESULTS는 정량 측정과 분석을 제공한다.

| 실험 | 구현 및 분석 범위 | 상세 문서 |
|---|---|---|
| Model Evaluation | Ollama 모델 크기별 MMLU-Pro/HumanEval 평가 및 실패 분석 | [README](ModelEvaluation/README.md) · [환경](ModelEvaluation/ENVIRONMENT.md) · [결과](ModelEvaluation/RESULTS.md) |
| Model Quantization | FP16/Q8_0/Q4_K_M, 양자화 오차, 품질·메모리·에너지 | [README](ModelQuantization/README.md) · [환경](ModelQuantization/ENVIRONMENT.md) · [결과](ModelQuantization/RESULTS.md) |
| vLLM Internals | 소스 빌드, 실행 경로, Prefill/Decode, Batching, KV Cache, 장문 | [README](vllm_internals/README.md) · [환경](vllm_internals/ENVIRONMENT.md) · [결과](vllm_internals/RESULTS.md) |
| PEFT Serving | LoRA/QLoRA SFT, BF16/NF4 Adapter Serving, 품질 및 메모리 | [README](peft-serving/README.md) · [환경](peft-serving/ENVIRONMENT.md) · [결과](peft-serving/RESULTS.md) |
| Model Routing | 모델 크기별 품질·비용, 규칙 기반 Router, HTTP 부하 측정 | [README](model-routing/README.md) · [환경](model-routing/ENVIRONMENT.md) · [결과](model-routing/RESULTS.md) |
| llama.cpp | CUDA Backend, FP16/BF16 Prefill/Decode, 전력 제한 및 처리량 | [README](llama-cpp/README.md) · [환경](llama-cpp/ENVIRONMENT.md) · [결과](llama-cpp/RESULTS.md) |
| Inference Optimization | FlashAttention, Prefix Caching, Speculative Decoding | [README](inference-optimization/README.md) · [환경](inference-optimization/ENVIRONMENT.md) · [결과](inference-optimization/RESULTS.md) |
| Layer-wise Quantization | GPTQ 부분/전체 INT4, 레이어 위치별 품질 민감도 | [README](layerwise-quantization/README.md) · [환경](layerwise-quantization/ENVIRONMENT.md) · [결과](layerwise-quantization/RESULTS.md) |
| Triton Kernel Fusion | Residual/RMSNorm, Q/K RMSNorm/RoPE 융합 및 하드웨어 카운터 분석 | [README](triton-kernel-fusion/README.md) · [환경](triton-kernel-fusion/ENVIRONMENT.md) · [결과](triton-kernel-fusion/RESULTS.md) |
| MoE Inference | Router 분포, Top-K, Expert 실행 직접 구현 및 단일 GPU 프로파일링 | [README](moe-inference/README.md) · [환경](moe-inference/ENVIRONMENT.md) · [결과](moe-inference/RESULTS.md) |
| VLM Inference | 이미지 해상도·장수·시각 토큰별 Vision/Prefill/Decode 및 HTTP 서빙 | [README](vlm-inference/README.md) · [환경](vlm-inference/ENVIRONMENT.md) · [결과](vlm-inference/RESULTS.md) |
| Engine Comparison | vLLM/llama.cpp/SGLang 동시성·지연·Prefix Cache 비교 | [README](engine-comparison/README.md) · [환경](engine-comparison/ENVIRONMENT.md) · [결과](engine-comparison/RESULTS.md) |
| CUDA Graph Optimization | Graph ON/OFF, API 호출, GPU Timeline, 출력 일관성 비교 | [README](cuda-graph-optimization/README.md) · [환경](cuda-graph-optimization/ENVIRONMENT.md) · [결과](cuda-graph-optimization/RESULTS.md) |

## 5. Technical Stack & Environment

| 분류 | 구성 |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, Hugging Face Transformers, PEFT |
| Inference Engines | Ollama, vLLM, llama.cpp, SGLang |
| GPU Optimization | CUDA 실행 구조, Triton Kernel, CUDA Graph |
| Quantization | GGUF Q8_0/Q4_K_M, NF4, GPTQ, AWQ 모델 평가 |
| Profiling | Nsight Systems, Nsight Compute, NVTX, CUDA Event, nvidia-smi |
| Evaluation | MMLU-Pro, HumanEval, 요청별 HTTP/SSE 기록 및 CSV/JSON 분석 |
| Environment | Windows, WSL2 / Ubuntu 22.04, NVIDIA RTX 3060 Ti / RTX 3080 Ti |

대표적인 GPU 최적화 및 엔진 비교 실험은 RTX 3080 Ti 단일 GPU에서 수행했다. Triton 및 엔진 비교 환경은 PyTorch 2.8.0+cu128, Triton 3.4.0을 사용했으며, 엔진 비교는 vLLM 0.10.2, SGLang 0.5.2 및 CUDA 빌드 llama.cpp를 사용했다. 실험마다 엔진 버전, 정밀도, 하드웨어 및 측정 설정이 다르므로 각 `ENVIRONMENT.md`를 기준으로 한다.

## 6. 측정 방법과 기술적 결론

성능은 Prefill/Decode 처리량, 전체 출력 처리량, First Text/TTFT, TPOT, E2E 지연의 P50/P95, 메모리 및 전력 관측값으로 평가한다. GPU 수준에서는 커널 호출 수, CUDA API 기록, 커널 실행 시간의 합 및 시간축 합집합, DRAM Read/Write 카운터를 구분하여 분석한다. 품질은 고정 표본 평가와 수치 검증, 출력 일관성 검사를 사용하며 서로 다른 평가 목적의 지표를 혼합하지 않는다.

- 양자화 및 라우팅은 품질과 효율 사이의 Trade-off가 있으며, 낮은 정밀도나 작은 모델이 모든 조건에서 유리하지 않다.
- Continuous Batching과 KV Cache 관리는 처리량 확장에 유용하지만 요청별 지연 및 메모리 비용을 함께 고려해야 한다.
- Kernel Fusion은 개별 연산의 중간 데이터 접근과 커널 호출 수를 줄일 수 있으며, CUDA Graph는 반복 실행의 제출 방식과 커널 사이 공백을 개선할 수 있다. 두 최적화의 측정 범위와 작동 원리는 다르다.
- 엔진 선택은 동시성, 입력 길이, 캐시 재사용 및 메모리 예산에 따라 달라진다.

상세 하드웨어·모델·엔진·워크로드 및 반복 횟수는 개별 실험의 `ENVIRONMENT.md`, 측정표·그래프·원본 기록은 `RESULTS.md`에 정리했다.
