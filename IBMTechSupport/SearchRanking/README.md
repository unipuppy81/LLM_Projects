# SearchRanking

IBM 기술지원 RAG의 검색 계층을 대상으로 Embedding Fine-tuning, Hard Negative Mining, CrossEncoder Fine-tuning, Learning to Rank 및 검색 시스템 최적화를 실험한 프로젝트다. 동일한 개발 데이터와 검색 자산을 활용해 검색 품질과 시스템 비용의 Trade-off를 비교하고, CrossEncoder 없는 LambdaMART를 선택적 검색 경로로 통합했다.

## 1. 검색 구조

```mermaid
flowchart LR
    Q[Question] --> B[BM25]
    Q --> D[BGE + PCA + HNSW]
    B --> R[Weighted RRF]
    D --> R
    R --> C[Stage3 / Base CrossEncoder policy]
    R --> L[No-CE LambdaMART]
    C --> G[Existing RAG]
    L --> G
```

위 그림은 검색 계층의 개략도이며 Stage3의 전체 후보 보강 및 제약 정책을 생략했다.

| 구성 | 설정 |
|---|---|
| Corpus | IBM 기술지원 문서 28,481개, 청크 111,023개 |
| Sparse / Dense | BM25 / BGE-small-en-v1.5 |
| 인덱스 | PCA 192차원, FAISS HNSW M=32 |
| CrossEncoder | ms-marco-MiniLM-L6-v2 |
| LTR | LightGBM LambdaMART, Full 10개 / No-CE 9개 특징 |
| 학습 / 통합 환경 | MacBook Air M2 CPU/MPS / Windows RTX 3060 Ti CUDA |

## 2. 주요 실험 결과

### Embedding 학습

384차원 FlatIP 개별 검색, 개발 세트 문서 평가 77개 질문.

| 모델 | Hit@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|
| Base | 0.7403 | 0.6015 | 0.6259 |
| Random Triplet | **0.7532** | **0.6523** | **0.6624** |
| Hard Triplet | 0.7273 | 0.5971 | 0.6168 |
| MNRL | 0.7143 | 0.5855 | 0.6029 |

Random Triplet의 문서 MRR@10은 Base 대비 약 8.44% 향상됐다. 개별 검색 개선이 Hybrid 결합 개선으로 이어지지 않아 통합 평가에는 Base BGE를 사용했다. Random 모델의 PCA HNSW 실험에서는 384차원 FlatIP 대비 인덱스 크기 170.53 → 115.49 MB, FAISS p50 3.219 → 0.322ms, PCA FlatIP 기준 ANN Recall@10=0.9935를 기록했다.

### CrossEncoder 및 LambdaMART

동일 Hybrid Top 10 고정 후보, 개발 세트 문서 평가 77개 질문.

| 모델 | Hit@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|
| Weighted RRF | 0.7792 | 0.6662 | 0.6755 |
| Base CE | 0.8442 | 0.6603 | 0.6935 |
| Fine-tuned CE | 0.8442 | 0.6403 | 0.6776 |
| Full LambdaMART | 0.8571 | 0.6833 | 0.7133 |
| No-CE LambdaMART | **0.8571** | **0.6963** | **0.7229** |

Full과 No-CE의 Hit@5는 동률이다. No-CE의 개선은 고정 후보 개발 세트 결과이며 기존 서비스 Stage3(Hit@5 0.8831, NDCG@5 0.7317)보다 우수하다는 의미가 아니다. Fine-tuned CE는 기존 모델을 대체하지 않았다.

### RAG 통합 비교

기존 `test_fresh_120.json` (답변 가능 80 / 불가능 40) 재사용 평가.

| 지표 | Stage3 | No-CE LambdaMART |
|---|---:|---:|
| Exact Match | **1.25%** | 0.00% |
| Token F1 | **10.61%** | 6.11% |
| 정상 거부율 ↑ | 92.50% | **95.00%** |
| 오거부율 ↓ | **78.75%** | 91.25% |
| 전체 검색 시간 | 21.684s | **10.365s** |
| 검색 시간 / 문항 수 | 180.70ms | **86.38ms** |
| Peak Process RSS | 11.849 GiB | **6.534 GiB** |

![120문항 검색 시간 비교](docs/images/integration_search_latency_120.png)

![120문항 메모리 비교](docs/images/integration_memory_120.png)

검색 시간은 52.20%, Peak Process RSS는 44.86% 감소했다. 단, 답변 품질은 Stage3가 더 높고 양쪽 모두 높은 오거부율을 보였다. Token F1/EM은 자동 문자열 평가이며 기술 정답률이 아니다. 120문항은 과거 RAG 평가에도 사용돼 완전히 독립적인 신규 Test가 아니다.

### 검색 시스템 리팩토링

동일 검색 시스템에서 검증된 No-CE Booster를 재사용하도록 변경했다. 개발 데이터 12개 문항 × 2회 CUDA 프로파일에서 측정했다.

| 지표 | 수정 전 | 수정 후 |
|---|---:|---:|
| 평균 검색 지연 | 2,183.23ms | **56.41ms** |
| 검색 p95 | 2,256.22ms | **72.33ms** |
| Phase sum 평균 | 6,595.77ms | **4,384.37ms** |
| Peak Process RSS | 4.865 GiB | 4.881 GiB |

![No-CE 리팩토링 전후 지연](docs/images/integration_refactor_latency.png)

평균 검색 지연 97.42% 감소. 검색 순위 106/106, 프로파일 답변 12/12 일치, 회귀 테스트 11/11 통과. Phase sum은 분리 측정한 검색과 답변 시간의 합이며 실제 단일 요청 E2E 지연은 아니다. 회귀 결과는 해당 실행 시점의 기록이다.

## 3. 상세 실험 문서

| 문서 | 내용 |
|---|---|
| [01. Baseline and Dataset](docs/01_baseline_and_dataset.md) | Corpus, 정답 근거 매핑, 데이터 정제 |
| [02. Hard Negative Mining](docs/02_hard_negative_mining.md) | 후보 검색, 필터링, 의미 검토 |
| [03. Embedding Model Training](docs/03_embedding_model_training.md) | Triplet, MNRL, PCA/HNSW, 검색 비교 |
| [04. CrossEncoder Training](docs/04_crossencoder_training.md) | BCE, 고정 후보 평가, Bootstrap |
| [05. LambdaMART Training](docs/05_lambdamart_training.md) | Feature Engineering, LambdaRank, Ablation |
| [06. Integration and Evaluation](docs/06_integration_and_evaluation.md) | No-CE 통합, RAG 비교, 최적화, 회귀 검증 |
| [최종 실험 결과](RESULTS.md) | 전체 실험 결과와 한계 요약 |

## 4. 재현 방법

모든 명령은 저장소 루트에서 실행한다. 선행 학습 및 인덱스 생성은 각 단계 문서에 기록돼 있다. 기존 검색 자산, No-CE 모델 및 Manifest, `v3_test120.yaml`, 120문항 해시 검증을 지원하는 평가 코드가 준비된 Windows 환경에서 다음 명령으로 최종 비교를 재현한다. 기존 결과가 있다면 새 출력 경로를 지정한다.

```powershell
$env:PYTHONPATH = "IBMTechSupport/scripts"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:TOKENIZERS_PARALLELISM = "false"

python -u -m evaluate.evaluate_rag `
  --config IBMTechSupport/configs/rag/v3_test120.yaml `
  --retriever stage3 --device cuda --shared-ranking-assets `
  --faiss-threads 1 --output-dir SearchRanking/results/final_test/stage3

python -u -m evaluate.evaluate_rag `
  --config IBMTechSupport/configs/rag/v3_test120.yaml `
  --retriever lambdamart --device cuda --shared-ranking-assets `
  --faiss-threads 1 --output-dir SearchRanking/results/final_test/lambdamart
```

## 5. 결론

기존 Stage3를 기본 품질 기준으로 유지하고 No-CE LambdaMART는 경량 검색 대안으로 보존한다. 모델 학습 및 통합, 검색 시간 최적화, 회귀 검증은 수행했으나 신규 독립 평가, 기술 정답률 전문가 검토, 120문항 랭킹 지표 측정은 완료하지 않았다. 답변 품질 개선은 후속 RAG 실험으로 분리한다.
