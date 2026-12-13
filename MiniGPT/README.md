# MiniGPT

**PyTorch 기반 Decoder-only Transformer 직접 구현**

문자 단위 GPT를 직접 구현하여 LLM의 입력 처리, Attention 연산, 다음 토큰 예측, 학습 및 자기회귀 생성까지의 전체 동작 원리를 확인한 프로젝트다. 사전 학습된 모델을 호출하는 대신 PyTorch의 기본 연산과 모듈을 사용해 Transformer와 학습·추론 파이프라인을 구성했다.

**Tech Stack:** Python · PyTorch · CUDA

## 1. 전체 파이프라인

```mermaid
flowchart LR
    A[Raw Text] --> B[Preprocessing]
    B --> C[Character Tokenizer]
    C --> D[MiniGPT]
    D --> E[Next-token Loss]
    E --> F[Backpropagation / AdamW]
    F --> G[Checkpoint]
    G --> H[Validation / Test]
    G --> I[Autoregressive Generation]
```

- **Data:** 원본 텍스트를 정제하고 Train / Validation / Test로 분리한다. Train 데이터에서만 문자 어휘를 구축한다.
- **Training:** 입력 시퀀스를 한 토큰 이동한 정답과 비교하여 Cross-Entropy Loss를 계산하고 가중치를 갱신한다.
- **Inference:** 체크포인트를 로딩하고 마지막 위치의 Logits에서 다음 토큰을 선택하여 입력에 반복적으로 추가한다.

## 2. Model Architecture

```mermaid
flowchart TD
    A["Token IDs: B × T"] --> B["Token Embedding + Position Embedding"]
    B --> C["Pre-LayerNorm"]
    C --> D["Causal Multi-Head Self-Attention"]
    D --> E["Residual Add"]
    B --> E
    E --> F["Pre-LayerNorm"]
    F --> G["Feed-Forward Network / GELU"]
    G --> H["Residual Add"]
    E --> H
    H --> I["Final LayerNorm"]
    I --> J["Output Projection"]
    J --> K["Logits: B × T × V"]
    subgraph BLOCK["Transformer Block × 2"]
        C
        D
        E
        F
        G
        H
    end
```

| 구성 요소 | 구현 내용 |
|---|---|
| Character Tokenizer | 문자와 정수 Token ID 간 양방향 변환 |
| Token / Position Embedding | 토큰 표현과 학습 가능한 위치 표현의 합 |
| Multi-Head Self-Attention | Q/K/V Projection, Head 분리, Scaled Dot-Product, Causal Mask, Softmax, Head 결합 및 출력 Projection |
| Transformer Block | Pre-LayerNorm, Residual Connection, Feed-Forward Network |
| Output Projection | Hidden State를 Vocabulary 크기의 Logits로 변환 |

### Attention 연산 흐름

```text
Input (B, T, C)
  → Q / K / V Projection
  → Head 분리 (B, H, T, D)
  → QKᵀ / √D
  → Causal Mask
  → Softmax
  → Attention Weights × V
  → Head 결합 및 Output Projection (B, T, C)
```

Causal Mask를 통해 현재 위치 이후의 토큰에 대한 Attention을 차단한다. `B`는 Batch Size, `T`는 Sequence Length, `C`는 Embedding Dimension, `H`는 Head 수, `D=C/H`는 Head Dimension, `V`는 Vocabulary Size다.

## 3. Training & Inference

| 설정 | 값 |
|---|---:|
| Tokenizer | Character-level |
| Train / Validation / Test | 90% / 5% / 5% |
| Embedding Dimension | 16 |
| Attention Heads / Head Dimension | 4 / 4 |
| Transformer Blocks | 2 |
| FFN Hidden Dimension | 64 |
| Maximum Context Length | 64 tokens (문자) |
| Batch Size | 32 |
| Training Steps | 1,000 |
| Optimizer / Learning Rate | AdamW / 3e-4 |
| Gradient Clipping | Max Norm 1.0 |
| Random Seed | 42 |
| 학습 및 평가 장치 | CUDA GPU |

학습 시 무작위로 선택한 연속 65개 토큰에서 앞 64개를 입력, 뒤 64개를 정답으로 구성한다. 전체 위치의 Logits에 대해 Cross-Entropy Loss를 계산하고 Backpropagation과 AdamW로 학습한다.

추론 시에는 최근 64개 토큰을 입력으로 사용하고 마지막 위치의 Logits를 기반으로 다음 문자를 생성한다. Greedy Decoding과 Temperature, Top-k, Top-p Sampling을 구현했다. KV Cache 없이 매 생성 단계에서 현재 입력 문맥을 다시 계산하는 구조다.

## 4. Evaluation & Verification

| 검증 항목 | 검증 방법 |
|---|---|
| 데이터 및 Tokenizer | 분할 데이터 복원, Encode/Decode 일치, Validation/Test 미등록 문자 검사 |
| Attention | 출력 Tensor Shape, 미래 토큰 Attention이 0인지 확인, Attention 확률 합 검사 |
| Transformer Block | 입력·출력 Shape 및 연산에 따른 출력 변화 검사 |
| 학습 | 유한한 Loss 검사, Backpropagation 및 가중치 업데이트 확인 |
| 모델 평가 | Validation/Test 전체 다음 토큰 쌍의 Loss, Perplexity, Accuracy 산출 |
| 모델 저장 및 복원 | 가중치 정확 일치 및 동일 입력의 Logits 수치 일치 검사 (`atol=1e-6`, `rtol=1e-5`) |

구성 요소별 검증 코드와 학습·평가 스크립트를 구현했다. 저장된 체크포인트는 평가, 생성, 모델 내보내기에 공통으로 사용한다. 고정된 언어 품질 평가 수치나 실행 로그는 기존 README에서 확인되지 않아 별도로 제시하지 않는다.

## 5. 주요 구현 코드

| 구분 | 파일 |
|---|---|
| 데이터 전처리 및 토큰화 | [`preprocess.py`](scripts/preprocess.py), [`tokenizer.py`](scripts/tokenizer.py) |
| Embedding | [`embedding.py`](scripts/embedding.py), [`positional_embedding.py`](scripts/positional_embedding.py) |
| Attention | [`multi_head_attention.py`](scripts/multi_head_attention.py) |
| Transformer | [`transformer_block.py`](scripts/transformer_block.py), [`feed_forward.py`](scripts/feed_forward.py) |
| GPT 모델 | [`gpt_model.py`](scripts/gpt_model.py), [`output_projection.py`](scripts/output_projection.py) |
| 학습 | [`loss.py`](scripts/loss.py), [`train_gpt.py`](scripts/train_gpt.py) |
| 평가 | [`evaluate.py`](scripts/evaluate.py) |
| 추론 및 Sampling | [`inference.py`](scripts/inference.py), [`sampling.py`](scripts/sampling.py) |
| 모델 저장 및 로딩 | [`save_load.py`](scripts/save_load.py) |

## 6. 기술적 결론

Decoder-only Transformer의 핵심 구성 요소를 직접 구현하고, 데이터 전처리부터 Next-token Prediction, 가중치 학습, 체크포인트 관리, 자기회귀 생성까지 하나의 파이프라인으로 연결했다.

본 프로젝트는 소규모 문자 단위 모델을 통한 LLM 구조 및 학습·추론 원리의 이해에 초점을 맞췄다. 지시문 학습, 대화형 서비스, 대규모 모델의 언어 품질 및 추론 성능 최적화는 구현 범위에 포함하지 않는다.
