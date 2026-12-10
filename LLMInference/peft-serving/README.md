# LoRA·QLoRA SFT 및 vLLM Adapter Serving

Qwen2.5-1.5B-Instruct를 대상으로 Parameter-Efficient Fine-Tuning(PEFT)과 추론 엔진의 Adapter Serving을 비교한 실험이다. 동일한 원본 가중치와 영어 IBM 기술지원 QA 데이터를 사용하여 BF16 LoRA와 NF4 QLoRA의 학습 비용, 일반화 특성, 생성 품질 및 API Serving 성능을 측정했다.

## 실험 목적

- 동일한 Rank·데이터·학습 설정에서 LoRA와 QLoRA의 Loss, 학습 시간, GPU 메모리 비용 비교
- 학습 전 Base 모델과 Epoch 1·3 Adapter의 Closed-book 생성 결과 비교
- vLLM에서 Base 가중치를 공유하면서 요청별 Adapter를 선택하는 Serving 구현
- 고정 출력 길이 및 동시 요청 조건에서 Adapter 오버헤드와 NF4 양자화의 처리량 변화 측정

## 이론 및 구현 원리

### LoRA와 QLoRA

LoRA는 기존 선형 계층 가중치 $W$를 동결하고 저랭크 행렬 $A$, $B$만 학습한다. 입력 $x$에 대한 출력은 다음과 같다.

$$y = Wx + \frac{\alpha}{r} BAx$$

$A\in\mathbb{R}^{r\times d_{in}}$, $B\in\mathbb{R}^{d_{out}\times r}$이며 Rank 16, Alpha 32로 설정했다. Attention의 Q/K/V/O projection과 MLP의 gate/up/down projection에 적용했다.

QLoRA는 동결 Base 가중치를 NF4로 저장하고 연산 과정에서 BF16으로 처리한다. Double Quantization은 양자화 상수의 저장 비용도 줄인다. Adapter 자체는 4-bit로 학습하는 것이 아니라 저랭크 파라미터를 별도로 학습한다. 따라서 가중치 메모리 절감과 역양자화 연산 비용이 함께 발생한다.

### SFT와 일반화 평가

Qwen Chat Template을 이용해 질문과 답변을 하나의 시퀀스로 구성하고, 질문·시스템 영역 및 패딩의 Label은 `-100`으로 마스킹한다. Assistant 응답 및 종료 토큰에 대해서만 causal language modeling loss를 계산한다. 데이터의 `contexts`는 사용하지 않는다.

학습은 Unsloth, 생성 평가는 동일한 Transformers + PEFT Backend에서 실행했다. Epoch별 Validation Loss와 별도로 Test 생성 응답을 평가하여 Teacher-forcing Loss와 실제 생성 성능을 구분했다.

### vLLM Serving

```mermaid
flowchart TD
    Q[OpenAI-compatible API request] --> S[vLLM V1 Scheduler]
    S --> R{Requested model ID}
    R -->|Base| W[Shared frozen base weights]
    R -->|Adapter| A[LoRA adapter / Punica GPU kernel]
    A --> W
    W --> K[Paged KV cache / Flash Attention]
    K --> O[Streaming generation]
```

BF16 Base + LoRA와 NF4 Base + QLoRA는 각각 별도 서버 실행에서 비교했다. 한 서버 내에서는 Base와 Adapter를 별도 모델 ID로 노출하되 Base 가중치를 공유한다. Continuous Batching은 여러 요청의 연산을 함께 스케줄링한다. KV Cache는 이미 계산한 Attention Key/Value를 저장해 Decode에서 이전 토큰의 중복 계산을 줄인다. CUDA Graph는 실행 경로를 재사용하여 커널 실행 오버헤드를 줄일 수 있다.

## 실험 설계

| 구분 | 비교 조건 | 측정 범위 |
|---|---|---|
| 학습 | BF16 LoRA / NF4 QLoRA | 548문항 × 3 Epoch, 검증 77문항 |
| 생성 평가 | Base 2종, Epoch 1·3 Adapter 4종 | Test 120문항 × 6 = 720개 응답 |
| Serving 기능 검증 | BF16·NF4 각각 Base / Adapter | 동일 질문 4회, 실제 API 생성 |
| Serving 벤치마크 | BF16 / NF4 × Base·Adapter·Mixed × C1·C8 | 조건별 16개, 총 192개 측정 요청 |
| 메모리 분석 | PyTorch allocated / GPU 전체 사용량 / 엔진 초기화 로그 | 서로 다른 지표로 구분 |

## 핵심 실측 결과

| 항목 | LoRA / BF16 | QLoRA / NF4 | 비교 |
|---|---:|---:|---|
| 최소 Validation Loss | 2.244 | 2.270 | 두 방식 모두 Epoch 1 |
| 학습·검증 Peak Allocated (GiB) | 7.133 | 5.386 | QLoRA 24.5% 절감 |
| Epoch 1 생성 Peak Allocated (GiB) | 2.969 | 1.208 | QLoRA 59.3% 절감 |
| Epoch 1 Test Token F1 | 0.2407 | 0.2319 | 각 Base 대비 개선 확인 안 됨 |
| Adapter Serving C1 (tokens/s) | 96.27 | 111.97 | NF4 16.3% 높음 |
| Adapter Serving C8 (tokens/s) | 713.84 | 361.99 | NF4 49.3% 낮음 |

![Serving throughput](figures/serving_throughput.png)

NF4는 PyTorch allocated 메모리를 크게 줄였으나, vLLM에서 동시 요청이 증가할 때 BF16보다 낮은 처리량을 보였다. 학습은 응답 길이를 줄였으나 어휘 일치도 개선은 통계적으로 확인되지 않았다. 정답률의 의미 기반 전수 채점은 수행하지 않았으므로 기술적 정확도의 상승·하락은 확정하지 않는다.

## 문서 및 실험 코드

- [ENVIRONMENT.md](ENVIRONMENT.md): 하드웨어, 패키지, 데이터, 설정, 실행 명령
- [RESULTS.md](RESULTS.md): 학습·생성·Serving 실측값, 그래프 및 결과 해석
- `scripts/train_sft_v2.py`: SFT 학습 및 체크포인트 저장
- `scripts/evaluate_sft.py`: 공통 Backend의 생성 평가
- `scripts/benchmark_lora_serving.py`: BF16 Streaming API 벤치마크
- `scripts/benchmark_qlora_serving.py`: 동일 스크립트의 NF4 모델 ID 및 결과 경로 변경본

코드 및 원본 산출물 경로는 실제 실험 작업공간 기준이며 이 문서 묶음에는 문서와 그래프만 포함한다. 비교 범위는 영어 IBM 기술지원 QA, 단일 RTX 3080 Ti, Qwen2.5-1.5B 및 해당 Backend에 한정된다.

## 범용 능력 평가

기존 IBMTechSupport 도메인 생성 평가와 별도로 동일한 Base·Adapter 6종에 MMLU-Pro 70문항과 HumanEval 20문항을 적용했다. BF16 LoRA는 E1·E3 모두 범용 지표가 하락했다. NF4 QLoRA는 MMLU-Pro가 개선됐으나 HumanEval은 하락했다. NF4의 객관식 파싱 실패 감소도 점수 변화에 기여할 수 있으므로 지식 자체의 향상으로 단정하지 않는다.

![General quality by adapter](figures/common_quality_peft.png)

총 540건의 범용 생성 평가를 수행했다. 도메인 lexical F1과 범용 Accuracy/pass@1은 서로 다른 지표다. 상세 비교는 [RESULTS.md](RESULTS.md)에 기록한다.
