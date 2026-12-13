# IBMTechSupport

**End-to-End LLM Service · RAG · Model Quality · Search & Ranking · Agent & Serving**

IBM 기술 문서를 기반으로 기술지원 질문에 답변하고, 근거가 부족한 경우 응답을 거부하도록 설계한 로컬 LLM 서비스다. 제한된 GPU 메모리 환경에서 데이터 전처리, 검색, 모델 학습, 답변 검증, Agent 실행, API 및 배포까지 End-to-End 시스템을 구현했다.

- **기본 서비스 (V2):** RAG + Context QLoRA
- **비교 서비스 (V1):** Tool Calling Agent + Harness
- **생성 모델:** Qwen2.5-1.5B-Instruct
- **실행 환경:** NVIDIA RTX 3060 Ti 8GB, Windows / WSL2, Docker

### 핵심 개발 범위

| 핵심 역량 | 구현 내용 | 상세 기술 문서 |
|---|---|---|
| **End-to-End Architecture** | 데이터 → 검색 → 생성 → 답변 검증 → API/UI의 연결, V1/V2 실행 경로 | [시스템 아키텍처](#1-end-to-end-architecture) |
| **RAG** | Hybrid Retrieval, 제품·버전 조건, 원본 청크 보존, NLI/Applicability 검증 | [Retrieval & RAG](docs/02_retrieval_rag.md) |
| **모델 품질 개선** | QA/Context QA, LoRA/QLoRA, 기술 정답률 및 응답 거부 성능 평가 | [Data & Evaluation](docs/01_data_evaluation.md) · [Fine-tuning](docs/03_finetuning.md) |
| **Search & Ranking Optimization** | Embedding/Reranker 학습, LambdaMART, 검색 인스턴스 재사용 | [SearchRanking](SearchRanking/README.md) · [실험 결과](SearchRanking/RESULTS.md) |
| **Agent & Harness** | Tool Calling, 실행 상태, 인자 검증, 반복 요청 제어 | [Agent & Harness](docs/04_agent_harness.md) |
| **Serving & Deployment** | FastAPI, FIFO, 단일 GPU Worker, Lazy Loading, HTTP/SSE, Docker | [Serving](docs/05_serving_deployment.md) · [Deployment](deployment/README.md) |

## 1. End-to-End Architecture

```mermaid
flowchart TD
    U["Web Chat UI"] --> A["FastAPI / Uvicorn"]
    A --> Q["FIFO Request Queue"]
    Q --> R["Model Router"]
    R --> W["Single GPU Worker"]
    W --> S{"Service Version"}
    S -->|V1| H["Agent + Harness"]
    S -->|V2| B["Hybrid Retrieval"]
    H --> T["Search / Read Tools"]
    T --> H
    B --> C["Context Preservation"]
    C --> G["Qwen + Context QLoRA"]
    G --> V["NLI + Applicability Verification"]
    H --> F["Answer / Abstain / Error"]
    V --> F
    F --> U
    W -. "SSE execution events" .-> U
```

| 구성 | 구현 내용 |
|---|---|
| Data & Evaluation | 기술지원 QA 정제, 데이터 분리, 기술 평가 Judge, 모델 비교 |
| Retrieval | BM25, Dense Retrieval, RRF, FAISS HNSW, CrossEncoder |
| Generation | Qwen 기반 SFT, LoRA/QLoRA, 근거 문서 기반 답변 생성 |
| Verification | NLI 기반 근거 지지 검사, 제품·버전·상황 적용성 검사 |
| Agent | Search / Read / Answer / Abstain, 상태 관리, 실행 예산 |
| Serving | FastAPI, Model Router, GPU Worker, FIFO Queue, HTTP/SSE |
| UI & Deployment | Chat Workspace, 서비스 선택, 상태 표시, Docker 배포 |

## 2. 주요 성과

| 항목 | 실험 결과 |
|---|---|
| 기술 정답률 | Base 6.25% → RAG + Context QLoRA 56.25% (+50%p) |
| 답변 불가능 문항에 대한 응답률 | 100% → 45% (−55%p) |
| 생성 중 최대 GPU 메모리 할당량 | Context LoRA 3.064 GiB → Context QLoRA 1.261 GiB (−58.8%) |
| 검색 시스템 리팩토링 | 동일 No-CE 구성 평균 검색 지연 2,183.23 → 56.41 ms (−97.42%) |
| 검색 순위 회귀 검증 | 개발 세트 106/106 일치 |
| 서비스 통합 검증 | 통합 회귀 테스트 152건 통과, Docker 환경에서 실제 추론 및 모델 전환 확인 |

모델 품질: 신규 Test 120문항. 검색 지연: 동일 No-CE LambdaMART의 검색 구간, 개발 문항 12개 × 2회. GPU 메모리: PyTorch peak allocated.

## 3. RAG 및 모델 품질 개선

기술지원 답변에는 제품, 버전, 명령어, 필수 절차의 정확성이 중요하다. 문자열 유사도만으로 평가하지 않고 답변 가능 여부와 기술 정답률을 함께 측정했다.

### RAG Pipeline

```mermaid
flowchart LR
    Q["Question"] --> B["BM25"]
    Q --> D["Dense Search / HNSW"]
    B --> R["RRF"]
    D --> R
    R --> C["CrossEncoder + Constraints"]
    C --> P["Original Chunks"]
    P --> G["Context QLoRA"]
    G --> V{"Grounding Verification"}
    V -->|Pass| A["Answer"]
    V -->|Fail| N["Abstain"]
```

- 키워드 검색과 의미 검색을 결합하고 제품·버전·오류 코드 조건을 검색 순위에 반영했다.
- 기술적 선행 조건 및 필수 절차의 누락을 줄이기 위해 상위 원본 청크를 보존했다.
- 생성 전 엄격한 차단에서 정상 질문까지 거부하는 문제가 관측되어, 생성 후 NLI 및 Applicability 검증 중심으로 구조를 변경했다.
- 일반 QA와 Context QA 학습 입력을 분리하여 LoRA 및 QLoRA를 비교했다.

### 최종 모델 평가

개발 세트 106문항과 모델 비교용 신규 Test 120문항을 분리했다. 신규 Test는 답변 가능 80문항, 답변 불가능 40문항으로 구성했다.

| 모델 구성 | 기술 정답률 ↑ | 오거부율 ↓ | 불가능 응답률 ↓ | Token F1 ↑ |
|---|---:|---:|---:|---:|
| Base | 6.25% | 0.00% | 100.00% | 30.03% |
| Base + LoRA | 7.50% | 0.00% | 100.00% | 21.30% |
| Base + QLoRA | 8.75% | 0.00% | 100.00% | 21.83% |
| RAG | 52.50% | 2.50% | 62.50% | 52.18% |
| RAG + Context LoRA | 63.75% | 3.75% | 85.00% | 59.65% |
| **RAG + Context QLoRA (선정)** | **56.25%** | **2.50%** | **45.00%** | **48.04%** |

- 기술 정답률: 답변 가능 문항 전체 중 기술적으로 올바른 답변의 비율.
- 오거부율: 답변 가능 문항 중 거부한 비율.
- 불가능 응답률: 답변 불가능 문항 중 거부하지 않고 응답한 비율.

기술 정답률은 IBM 참조 근거를 기반으로 외부 LLM(ChatGPT)을 활용해 평가했으며, 나머지 지표는 기존 평가 코드로 산출했다.

Context LoRA의 기술 정답률은 63.75%로 가장 높았다. Context QLoRA는 기술 정답률 56.25%, 불가능 응답률 45.00%, 생성 중 최대 GPU 할당량 1.261 GiB를 기록했다. 응답 거부 성능과 GPU 메모리 비용을 함께 고려하여 **RAG + Context QLoRA**를 V2 기본 모델로 선정했다.

상세 실험: [Data & Evaluation](docs/01_data_evaluation.md) · [Retrieval & RAG](docs/02_retrieval_rag.md) · [Fine-tuning](docs/03_finetuning.md)

## 4. Search & Ranking Optimization

28,481개 문서, 111,023개 청크를 대상으로 Embedding 학습, CrossEncoder 학습, Learning-to-Rank 및 검색 시스템 리팩토링을 수행했다.

| 실험 항목 | 구현 및 비교 |
|---|---|
| Embedding | BGE-small-en-v1.5, Random/Hard Triplet, MNRL |
| Vector Index | FlatIP/HNSW 비교, PCA 384→192 차원 (SearchRanking 통합 구성) |
| Reranking | Base/Fine-tuned CrossEncoder, LightGBM LambdaMART |
| Feature Ablation | CE Logit 포함 10개 특징 vs 제외 9개 특징 |
| Integration | 기존 Stage3와 No-CE LambdaMART의 RAG 통합 비교 |
| Refactoring | 반복적인 검색 자산 검증 및 모델 로딩 제거, 인스턴스 재사용 |

### 고정 후보 랭킹 평가

문서 기준 개발 질문 77개에 대해 비교했다.

| 랭커 | Hit@5 ↑ | MRR@10 ↑ | NDCG@5 ↑ |
|---|---:|---:|---:|
| Weighted RRF | 0.7792 | 0.6662 | 0.6755 |
| Base CrossEncoder | 0.8442 | 0.6603 | 0.6935 |
| Full LambdaMART | 0.8571 | 0.6833 | 0.7133 |
| No-CE LambdaMART | 0.8571 | 0.6963 | 0.7229 |

### RAG 통합 평가

기존 모델 평가에 사용한 120문항을 재사용하고 검색 정책만 변경한 별도 실험이다.

| 지표 | 기존 Stage3 | No-CE LambdaMART |
|---|---:|---:|
| 전체 검색 시간 / 문항 수 | 180.70 ms | 86.38 ms |
| Peak Process RSS | 11.849 GiB | 6.534 GiB |
| Token F1 | 10.61% | 6.11% |
| 오거부율 | 78.75% | 91.25% |

No-CE는 검색 시간과 프로세스 메모리를 줄였으나 Token F1은 하락하고 오거부율은 상승했다. 통합 평가 결과를 바탕으로 **Stage3를 기본 검색 정책으로 유지**하고 No-CE를 선택적 대안으로 보존했다.

### 검색 시스템 리팩토링

동일 No-CE 구성에서 검색 자산 검증 및 모델 로딩 결과를 인스턴스 단위로 재사용하도록 변경했다.

| 검색 지연 | 수정 전 | 수정 후 |
|---|---:|---:|
| Mean | 2,183.23 ms | 56.41 ms |
| P50 | 2,174.69 ms | 55.71 ms |
| P95 | 2,256.22 ms | 72.33 ms |

![검색 리팩토링 전후 지연시간](SearchRanking/docs/images/integration_refactor_latency.png)

동일 No-CE 구성의 검색 구간에서 12개 개발 문항을 2회 반복 측정해 평균 지연을 **97.42% 감소(38.70배 가속)**시켰다. 개발 세트 검색 순위 106/106, 프로파일 검색 순위 및 답변 12/12가 일치했다.

상세 실험: [SearchRanking README](SearchRanking/README.md) · [전체 결과](SearchRanking/RESULTS.md) · [RAG 통합 및 리팩토링](SearchRanking/docs/06_integration_and_evaluation.md)

## 5. Agent & Harness

Agent가 검색 결과와 실행 상태에 따라 다음 행동을 결정하고, Harness는 허용 가능한 행동과 인자를 검증해 실제 도구를 실행한다.

```mermaid
flowchart TD
    Q["Question"] --> H["Harness: State / Budget"]
    H --> A{"Agent Action"}
    A -->|Search / Read| V["Validate Arguments"]
    V --> T["Execute Tool / Record Result"]
    T --> H
    A -->|Answer| G["Grounding / Citation Verification"]
    G --> F["Answer or Rejection"]
    A -->|Abstain| N["Abstain"]
    H -->|Limit Exceeded| X["Stop"]
```

- Search / Read / Answer / Abstain 행동과 요청별 상태 관리.
- 검색된 문서와 실제로 읽은 문서를 구분하고 인용 근거 검증.
- 중복 도구 호출 차단, 행동 10회 및 도구 요청 6회 한도, Timeout 적용.
- Harness 실행 제어 테스트 25/25건 통과. 실제 질문 5건에서 답변 2건, 거부 2건, 실행 중단 1건을 관측했다.

읽기 범위를 제한하는 실험에서는 실제 도구 실행이 72→51회로 감소했지만 답변 반환도 12/36→6/36으로 감소해 해당 제한을 비활성화했다.

상세 구현 및 실험: [Agent & Harness](docs/04_agent_harness.md)

## 6. Serving & Deployment

단일 8GB GPU에서 V1과 V2 모델을 동시에 상주시킬 필요가 없도록 Model Router와 GPU Worker를 분리했다. 동일 서비스 요청은 기존 Worker를 재사용하고, 서비스 전환 시 기존 Worker를 종료한 뒤 필요한 모델을 로딩한다.

| 항목 | 구현 |
|---|---|
| API | FastAPI / Uvicorn, HTTP 및 SSE |
| GPU 동시 실행 | 1개 요청 |
| 대기열 | FIFO, 최대 대기 요청 8개, 대기 제한 120초 |
| 모델 전환 | Lazy Loading, Worker 재사용 및 종료 |
| 응답 전달 | SSE 실행 상태 표시, 검증 완료 후 최종 답변 전달 |
| UI | Chat Workspace, 로컬 대화 저장, V1/V2 선택 |
| 배포 | Windows / WSL2 / Docker Desktop / CUDA |

| 검증 항목 | 결과 |
|---|---|
| 통합 회귀 테스트 | 152건 통과 |
| Docker API 검사 | 정상 요청 3건 처리, 잘못된 요청 4건 차단 |
| SSE 테스트 | 10건 통과 |
| 모델 전환 | V1 → V2 → V1 실제 추론 확인 |

통합 회귀 테스트와 최종 Docker 이미지의 API·모델 전환 검사는 별도로 수행했다. 배포 대상은 로컬 단일 GPU 서비스다.

상세 구현: [Serving & Deployment](docs/05_serving_deployment.md)

## 7. Technical Stack & Environment

| 분류 | 기술 및 환경 |
|---|---|
| Language | Python 3.12 |
| Model / Training | Qwen2.5-1.5B-Instruct, PyTorch, SFT, LoRA, QLoRA |
| Retrieval / Ranking | BM25, BGE, FAISS HNSW, RRF, CrossEncoder, LightGBM LambdaMART |
| Evaluation | Token F1, Hit@K, MRR, NDCG, 기술 평가 Judge, 거부율 평가 |
| Serving | FastAPI, Uvicorn, HTTP, SSE |
| GPU | NVIDIA GeForce RTX 3060 Ti 8GB, CUDA 12.6 |
| Deployment | Windows, WSL2, Docker Desktop |
| Local Service | `http://localhost:8000/chat` |

설치 및 실행: [Deployment Guide](deployment/README.md)

## 8. 상세 기술 문서

| 문서 | 내용 |
|---|---|
| [Data Engineering & Evaluation](docs/01_data_evaluation.md) | 데이터 정제, 평가 데이터셋, Judge, 최종 모델 선정 |
| [Retrieval & RAG](docs/02_retrieval_rag.md) | Hybrid Retrieval, HNSW, Context Preservation, 근거 검증 |
| [Fine-tuning](docs/03_finetuning.md) | SFT, LoRA/QLoRA, Loss 가중치, DPO/DAPT 비교 |
| [SearchRanking](SearchRanking/README.md) | Embedding, Reranker, LambdaMART, 검색 시스템 최적화 |
| [SearchRanking Results](SearchRanking/RESULTS.md) | 랭킹 및 통합 평가, 성능 프로파일, 회귀 검증 |
| [Agent & Harness](docs/04_agent_harness.md) | Tool Calling, 상태 및 반복 호출 제어 |
| [Serving & Deployment](docs/05_serving_deployment.md) | GPU 자원 관리, API, SSE, 배포 검증 |
| [Deployment Guide](deployment/README.md) | 설치, 실행 및 운영 방법 |

## 9. 기술적 결론

기술지원 LLM을 단순한 생성 모델이 아니라 검색, 근거 기반 생성, 답변 검증, 실행 제어 및 GPU Serving을 결합한 시스템으로 구현했다. 모델 정확도와 응답 거부 성능, 검색 품질과 시스템 비용을 비교하여 기본 구성과 선택적 대안을 구분했다. 동일 검색 구성의 리팩토링에서는 검색 결과의 일관성을 유지하면서 반복 로딩 비용을 제거했다.

모델 품질은 기술 정답률·응답 거부율·Token F1, 검색은 Hit@K·MRR·NDCG, 시스템 성능은 구간별 지연과 메모리로 평가했다.
