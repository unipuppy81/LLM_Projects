# vLLM Inference Engine

## 실험 목적

vLLM V1의 요청 스케줄링, 모델 실행, 토큰 생성 경로를 소스 수준에서 확인하고 실제 CUDA Kernel 실행 결과와 대조한다. 동일한 모델 및 입력 조건에서 Prefill과 Decode의 연산 특성, 프로파일링 범위에 따른 통계 차이, Nsight Systems 버전별 GPU 활동 수집 여부를 비교하였다.

단일 요청의 온라인 서빙 기준선을 확보하고, IBMTechSupport V1의 Agent·RAG·검증을 포함한 서비스 지연과 내부 모델 생성 시간을 구분하여 측정한다. vLLM의 Continuous Batching, PagedAttention 및 Long Context를 대상으로 스케줄링, KV Cache 주소 매핑, 동시 요청 수와 문맥 길이에 따른 성능·메모리 변화 및 단일 정보 회상 정확도를 비교한다.

## 추론 엔진 구조

| 계층 | 역할 |
|---|---|
| LLM API / LLMEngine | 입력 처리, 요청 등록, 결과 반환 |
| EngineCore / Scheduler | 실행할 요청 및 토큰 결정, KV Cache Block 관리, 요청 상태 갱신 |
| Executor / Worker | 실행 환경별 Worker 호출, GPU 실행 및 분산 통신 제어 |
| GPUModelRunner | 입력 Tensor 구성, 모델 Forward, Logits 계산, Sampling, 결과 정리 |
| Model | Embedding, Attention, RMSNorm, MLP, LM Head |
| Tensor Operation / GPU Kernel | PyTorch·ATen·vLLM Custom Operator·CUDA Library를 통한 연산 구현 |
| GPU Hardware | CUDA Kernel 실행 및 데이터 저장 |

```text
LLM.generate()
  └─ LLMEngine
     └─ EngineCore.step()
        ├─ Scheduler.schedule()
        ├─ execute_model_with_error_logging()
        │  └─ Executor.execute_model()
        │     └─ UniProcExecutor.collective_rpc()
        │        └─ run_method()
        │           └─ Worker.execute_model()
        │              └─ GPUModelRunner.execute_model()
        │                 ├─ Preprocess
        │                 ├─ Model Forward
        │                 ├─ Logits 계산
        │                 ├─ Sampling
        │                 └─ ModelRunnerOutput
        └─ Scheduler.update_from_output()
```

오프라인 프로파일링은 단일 GPU·단일 프로세스로 구성하였다. Executor의 공통 호출 인터페이스는 실행 방식에 따른 Worker 호출 구현을 분리하며, 해당 구성에서는 로컬 Worker를 직접 호출한다.

## Prefill과 Decode

vLLM V1은 두 단계를 동일한 모델 실행 경로에서 처리한다. Prefill은 입력 토큰의 Hidden States와 K/V를 계산하고, Decode는 기존 KV Cache를 재사용하면서 신규 토큰의 모델 연산을 수행한다. 각 iteration에서 전체 Decoder Layer를 실행하며, 다음 토큰을 예측할 위치의 Hidden States를 LM Head에 전달한다.

| 구분 | Prefill | Decode |
|---|---|---|
| 프로파일링 입력 | Prompt 6토큰 | 직전 생성 토큰 1개 |
| KV Cache | Prompt의 K/V 저장 | 기존 K/V 재사용 및 신규 K/V 추가 |
| 주요 행렬 연산 커널 | GEMM | GEMV 및 GEMM |
| 실행 횟수 | 1 | 4 |

## Continuous Batching 및 PagedAttention

vLLM V1의 Scheduler는 iteration마다 RUNNING 요청을 먼저 검토하고 남은 토큰 예산과 KV Cache 공간에 따라 WAITING 요청을 편입한다. Prefill과 Decode는 별도의 고정 배치가 아니라 요청별 계산 진행 토큰 수를 기준으로 스케줄링되며, 긴 입력은 Chunked Prefill로 분할된다.

KV Cache는 시작 시 확보한 GPU Block Pool을 요청별로 재사용한다. Block Table은 요청의 논리 블록 번호를 물리 블록 ID로 매핑하며 Slot Mapping은 이번 iteration의 K/V 저장 위치를 지정한다. Attention에는 Block Table과 유효 길이를 전달한다.

```text
Scheduler.schedule()
  ├─ KVCacheManager.allocate_slots()
  └─ SchedulerOutput (요청별 토큰 수, 블록 ID)
       └─ GPUModelRunner
            ├─ BlockTable.compute_slot_mapping()
            └─ FlashAttentionImpl.forward()
                 ├─ reshape_and_cache_flash()   : K/V 저장
                 └─ flash_attn_varlen_func()    : Block Table 기반 Attention
```

Qwen2.5-1.5B-Instruct의 GQA(12 Query Heads, 2 KV Heads), FP16, 28개 Layer에서 토큰당 KV Cache는 28 KiB이며 16토큰 Block은 448 KiB이다. 실제 GPU Block Pool은 9,606개로 관측되었다.

## 측정 방법

- VS Code Python Debugger로 `EngineCore.step()`과 하위 모델 실행 경로를 추적하였다. 첫 Scheduler 출력에서 요청 ID `0`에 대해 6개 토큰이 스케줄링되었다.
- Nsight Systems의 CUDA API 및 GPU 활동 추적으로 Kernel 실행 횟수, 누적 시간 및 메모리 전송을 수집하였다.
- CUDA Profiler API로 초기화와 워밍업을 제외한 `llm.generate()` 구간을 수집하였다.
- NVTX로 `EngineCore.step()` 내부 모델 실행 위임 구간을 표시하였다. 토큰 수 기준 Prefill/Decode 구분은 단일 요청·6토큰 입력·Speculative Decoding 미사용 조건에 한정된다.
- 온라인 서빙은 HTTP/SSE 클라이언트에서 각 토큰 또는 상태 이벤트의 수신 시각을 기록하였다. 워밍업 5회 이후 순차 요청 30회를 측정하였다.
- IBM 내부 생성 경로에는 Streamer 기반 계측을 추가하여 각 `model.generate()` 호출의 첫 토큰 및 후속 토큰 수신 시각을 기록하였다. 워밍업 1회와 본 측정 1회를 분리하였다.

- 동시 요청 실험은 입력 목표 1,024토큰·출력 128토큰, 조건별 128개 요청에서 클라이언트 동시 요청 상한을 1~32로 변경하였다. `/metrics`에서 Running/Waiting과 KV Pool 사용률을 별도 수집하였다.
- Long Context 실험은 동시 요청 1, 출력 128토큰, 조건별 16개 요청에서 총 문맥 예산을 2,048~32,768토큰으로 변경하였다. 별도 반복에서 전체 GPU VRAM과 KV Pool 사용률을 샘플링하였다.
- Needle-in-a-Haystack은 5개 문맥 길이와 3개 위치에서 조건별 5회, 총 75회 Exact Match로 평가하였다.

## 온라인 서비스 구조

```text
vLLM: HTTP Client → API Server → EngineCore / Scheduler → GPU Worker → SSE 토큰
IBM:  HTTP Client → FastAPI / FIFO Queue → Harness → Controller / RAG → 검증 → SSE 최종 답변
```

IBM의 Controller는 행동과 인자를 필드 단위로 생성한다. 한 번의 Controller 호출이 여러 번의 `model.generate()`로 구성될 수 있다. 중복 도구 실행을 차단하더라도 이미 발생한 모델 생성 비용은 사라지지 않는다.

## 주요 결과

| 프로파일링 지표 | 측정값 |
|---|---:|
| 순수 추론 GPU Kernel 누적 시간 | 26.530 ms |
| 상위 4개 행렬 연산 Kernel 시간 비율 | 81.8% |
| Prefill / Decode 회당 Kernel 누적 시간 | 5.911 / 5.150 ms |
| Prefill / Decode 회당 GPU Projection 시간 | 88.831 / 28.803 ms |
| FlashAttention / KV Cache 저장 실행 횟수 | 각각 140회 |

28개 Decoder Layer를 5회 실행한 이론적 Layer 연산 횟수와 실제 주요 Kernel 실행 횟수가 일치하였다. GPU Projection, Kernel 누적 시간, 서비스 응답 시간은 서로 다른 지표다.

| 서빙 지표 | vLLM 기준선 (30회) | IBM V1 기준선 (30회) |
|---|---:|---:|
| 평균 TTFT (ms) | 16.390 | 해당 없음: 상태 이벤트만 제공 |
| 평균 TPOT (ms/token) | 11.006 | 해당 없음 |
| 평균 E2E (초) | 1.414 | 12.044 |
| p95 E2E (초) | 1.568 | 12.498 |
| 요청 처리량 (req/s) | 0.7070 | 0.0830 |
| 샘플링 최대 GPU 사용량 (MiB) | 10,862 | 6,790 |
| 성공 요청 | 30/30 | 30/30 |

vLLM의 전체 출력 처리량은 90.499 tokens/s이다. IBM의 첫 상태 이벤트는 평균 2.709 ms, 검증 통과 이벤트는 요청 시작 후 평균 12.043초에 수신하였다. IBM 내부 별도 계측에서는 본 측정 서비스 요청 1회에서 Controller 7회, 모델 생성 21회, 평균 TTFT 103.491 ms, 평균 TPOT 30.448 ms/token을 기록하였다. 모델 생성 누적 시간은 7.031초로 전체 7.500초의 93.74%였다.

서빙 지표는 서로 다른 입력 길이, 출력 길이, 실행 환경 및 계측 범위에서 측정되었으므로 엔진 간 성능 우열을 의미하지 않는다. IBM 내부 계측은 서비스 요청 1회의 관찰값이며 Streamer CPU 전달 비용을 포함한다.

### 동시 요청 및 Long Context 결과

| 항목 | 비교 조건 | 측정 결과 |
|---|---|---|
| 출력 처리량 (tokens/s) | 동시 요청 상한 1 → 32 | 93.74 → 1,013.44 (10.81배) |
| 평균 TTFT (ms) | 동일 | 80.98 → 612.77 |
| 평균 TPOT (ms/token) | 동일 | 10.11 → 26.81 |
| 평균 TTFT (ms) | 문맥 예산 2K → 32K, 동시 요청 1 | 149.84 → 4,668.14 (31.15배) |
| 평균 TPOT (ms/token) | 동일 | 10.31 → 11.06 |
| 사용 KV 용량 (MiB, 역산) | 동일, 별도 모니터링 | 56 → 896 |
| 전체 GPU VRAM (MiB) | 5개 문맥 조건 전체 샘플 | 10,817–10,865 |
| Needle Exact Match | 2K~32K, 10/50/90% 위치 | 75/75 (100%) |

동시 요청 상한이 증가하면서 전체 처리량은 증가했으나 개별 지연도 증가하였다. Long Context의 비용은 이번 측정에서 주로 TTFT에 나타났으며, KV Pool 내부 사용량은 증가해도 전체 GPU 메모리 점유량은 거의 일정하였다. 이는 사전 할당된 Block Pool 구조와 일치한다. Waiting의 정확한 원인과 GPU 병목은 별도 프로파일링 없이 확정하지 않는다. Needle 결과는 혼동 정보가 없는 합성 문서에서의 단일 정보 회상이며 일반적인 장문 이해 능력을 보장하지 않는다.

![Output throughput by concurrency](figures/concurrency_throughput.png)

![KV allocation and total GPU VRAM](figures/context_vram_vs_kv.png)

실험 환경은 [ENVIRONMENT.md](ENVIRONMENT.md), 상세 비교표와 그래프는 [RESULTS.md](RESULTS.md)에 정리하였다. `scripts/`에는 디버깅·CUDA 연산 검증·프로파일링 및 서빙 재현용 코드가 있으며, `data/`에는 기존 기준선의 측정 원본을 저장한다. 추가 동시 요청·장문 실험의 수치는 제공된 실행 로그와 집계 출력에 근거하며, 해당 실험의 로컬 원본 CSV·JSON은 이 압축본에 포함되어 있지 않다.

## 공통 범용 품질 평가

Qwen2.5-1.5B-Instruct FP16의 vLLM 온라인 생성 품질을 고정 MMLU-Pro 70문항과 HumanEval 20문항에서 평가했다. Accuracy 19/70(27.14%), pass@1 10/20(50%)로 기존 Ollama FP16 집계 점수와 동일했다. AWQ 1.5B는 각각 15/70(21.43%), 7/20(35%)였다. 정밀도 외 엔진 설정 및 실행 환경이 다르므로 양자화만의 인과 효과로 해석하지 않는다.

![Common quality baseline](figures/common_quality_fp16.png)

기존 고정 출력 성능 기준선과 본 품질 평가를 구분한다. 상세 결과는 [RESULTS.md](RESULTS.md), 공통 재현 설정은 [ENVIRONMENT.md](ENVIRONMENT.md)에 기록한다.
