# vLLM Inference Engine

## 실험 목적

vLLM V1의 요청 스케줄링, 모델 실행, 토큰 생성 경로를 소스 수준에서 확인하고 실제 CUDA Kernel 실행 결과와 대조한다. 동일한 모델 및 입력 조건에서 Prefill과 Decode의 연산 특성, 프로파일링 범위에 따른 통계 차이, Nsight Systems 버전별 GPU 활동 수집 여부를 비교하였다.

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

실험은 단일 GPU·단일 프로세스 구성을 사용하였다. Executor의 공통 호출 인터페이스는 실행 방식에 따른 Worker 호출 구현을 분리하며, 현재 구성에서는 로컬 Worker를 직접 호출한다.

## Prefill과 Decode

vLLM V1은 두 단계를 동일한 모델 실행 경로에서 처리한다. Prefill은 입력 토큰의 Hidden States와 K/V를 계산하고, Decode는 기존 KV Cache를 재사용하면서 신규 토큰의 모델 연산을 수행한다. 각 iteration에서 전체 Decoder Layer를 실행하며, 다음 토큰을 예측할 위치의 Hidden States를 LM Head에 전달한다.

| 구분 | Prefill | Decode |
|---|---|---|
| 이번 실험의 입력 | Prompt 6토큰 | 직전 생성 토큰 1개 |
| KV Cache | Prompt의 K/V 저장 | 기존 K/V 재사용 및 신규 K/V 추가 |
| 주요 행렬 연산 커널 | GEMM | GEMV 및 GEMM |
| 실행 횟수 | 1 | 4 |

## 측정 방법

- VS Code Python Debugger를 사용하여 `EngineCore.step()`과 하위 모델 실행 경로를 추적하였다. 첫 Scheduler 출력에서 요청 ID `0`에 대해 6개의 토큰이 스케줄링된 것을 확인하였다.
- Nsight Systems의 CUDA API 및 GPU 활동 추적으로 실제 Kernel 실행 횟수, 누적 실행 시간 및 메모리 전송을 수집하였다.
- CUDA Profiler API로 모델 초기화 및 워밍업을 제외한 `llm.generate()` 구간을 수집하였다.
- NVTX로 `EngineCore.step()` 내부의 모델 실행 위임 구간을 표시하여 Prefill 및 Decode를 분리하였다. 토큰 수 기준 구분은 이번 단일 요청·6토큰 입력·Speculative Decoding 미사용 조건에 한정된다.

## 주요 결과

| 지표 | 측정값 |
|---|---:|
| 순수 추론 GPU Kernel 누적 시간 | 26.530 ms |
| 상위 4개 행렬 연산 커널 시간 비율 | 81.8% |
| Prefill 회당 Kernel 누적 시간 | 5.911 ms |
| Decode 회당 Kernel 누적 시간 | 5.150 ms |
| Prefill / Decode 회당 GPU Projection 시간 | 88.831 / 28.803 ms |
| FlashAttention / KV Cache 저장 실행 횟수 | 각각 140회 |

28개 Decoder Layer를 5회 실행한 이론적 Layer 연산 횟수(140회)와 실제 주요 Kernel 실행 횟수가 일치하였다. GPU Projection은 GPU 작업의 실행 범위이며, Kernel 누적 시간 및 전체 요청 Latency와는 다른 지표다. 단일 요청의 짧은 입력에 대한 측정이므로 일반적인 성능으로 확대 해석하지 않는다.

실험 환경은 [ENVIRONMENT.md](ENVIRONMENT.md), 상세 비교표와 그래프는 [RESULTS.md](RESULTS.md)에 정리하였다. `scripts/`에는 디버깅·CUDA 연산 검증·프로파일링 재현용 코드와 NVTX 계측 패치를 포함한다. `data/`에는 제공된 NVTX 통계 원문을 수록하였다.
