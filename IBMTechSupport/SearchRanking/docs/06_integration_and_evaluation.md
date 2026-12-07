# RAG 통합 및 최종 성능 검증

## 1. 실험 목적 및 환경

5단계에서 CE Logit을 제거한 LambdaMART(No-CE)를 별도 체크포인트로 저장하고, 기존 IBMTechSupport RAG에 선택적 검색 구성으로 통합했다. 기존 Stage3 정책, 생성 모델 및 Guardrail은 유지했다. 검색 품질, 답변 품질, 검색 지연 및 메모리 비용을 비교한다.

| 항목 | 구성 |
|---|---|
| 초기 개발 및 소규모 검산 | MacBook Air M2, 통합 메모리 8GB, CPU/MPS |
| 전체 통합 평가 | Windows, RTX 3060 Ti 8GB, CUDA, Python 3.12 |
| Corpus | 28,481개 문서 / 111,023개 청크 |
| Sparse / Dense | BM25 / Base BGE-small-en-v1.5 |
| FAISS | PCA 384 → 192, HNSW M=32, efSearch=128 |
| RRF | k=10, BM25 0.5 / Dense 1.0 (No-CE 후보 생성) |
| Stage3 | 기존 서비스 검색 정책, Base CE CUDA FP32 |
| No-CE | LightGBM LambdaMART, 9개 특징 |
| 생성 모델 및 설정 | Qwen2.5-1.5B-Instruct 계열, v3, CUDA FP16 |
| 답변 검색 범위 | 초기 Top 5 / 재시도 Top 10 |
| FAISS CPU threads | 런타임 1개 (YAML 4개 유지) |

Stage3는 기존 서비스의 검색 정책이며 단순 고정 후보 CrossEncoder 비교와 동일하지 않다. Mac 학습 지연과 Windows 통합 평가 지연은 직접 비교하지 않는다.

## 2. 검색 조합 선정 및 No-CE 체크포인트

### 2.1 선행 실험과 통합 모델 선정

3단계 Random Triplet 모델은 384차원 FlatIP 개별 검색에서 Base보다 우수했다. 그러나 후속 Hybrid 결합 비교에서는 해당 개선이 유지되지 않아 실제 통합 실험에는 Base BGE를 사용했다. 이 결합 비교의 상세 지표 원본은 현재 자료에 없으므로 수치를 기재하지 않는다. 4단계 Fine-tuned CE도 Base 대비 순위 지표가 하락해 기존 CE를 유지했다. 초기 계획의 모든 V0~V5 조합이 평가된 것은 아니다.

**고정 후보 문서 평가 (77개 질문)**

| 모델 | Hit@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|
| Weighted RRF | 0.7792 | 0.6662 | 0.6755 |
| Base CrossEncoder | 0.8442 | 0.6603 | 0.6935 |
| Full LambdaMART | 0.8571 | 0.6833 | 0.7133 |
| No-CE LambdaMART | 0.8571 | 0.6963 | 0.7229 |

**고정 후보 근거 청크 평가 (74개 질문)**

| 모델 | Hit@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|
| Weighted RRF | 0.6486 | 0.5585 | 0.4930 |
| Base CrossEncoder | 0.7162 | 0.5639 | 0.5135 |
| Full LambdaMART | 0.7162 | 0.5721 | 0.5203 |
| No-CE LambdaMART | 0.7162 | 0.5856 | 0.5299 |

기존 Stage3 서비스 기준선의 문서 Hit@5=0.8831, NDCG@5=0.7317은 No-CE보다 높다. No-CE의 고정 후보 개선을 기존 서비스 전체의 품질 개선으로 해석하지 않는다. 5단계 문서의 No-CE 값은 Ablation 차이로 계산한 근사값이고 위 값은 기존 최종 결과 보고서에 기록된 재현 결과의 표시 정밀도다.

### 2.2 No-CE 모델 내보내기

기존 37개 그룹, 78개 학습 행 및 동일 LambdaRank 설정을 유지한 상태에서 `crossencoder_logit`만 제외해 재학습한다. `train_lambdamart.py`의 `export_no_ce()`는 Full 모델·학습 결과·Ablation 결과·특징 데이터의 해시, 그룹 ID와 크기, 특징 순서, LightGBM 버전, 학습 설정을 대조한다. 기존 Ablation의 질문별 결과를 재현하는지 검사하고 별도 모델 파일과 Manifest를 저장한다.

| 사용 특징 | 설명 |
|---|---|
| bm25_score / bm25_rank | Sparse 검색 점수 및 순위 |
| dense_score / dense_rank | Dense 검색 유사도 및 순위 |
| rrf_score / hybrid_rank | 융합 점수 및 순위 |
| product_match / version_match / error_code_match | 규칙 기반 기술 식별자 일치 |

CE Logit은 실제 모델 입력에서 제거한다. 기술 식별자 특징이 Full 모델 학습에서 분할에 사용되지 않았다는 사실은 모든 환경에서 불필요하다는 의미가 아니다.

## 3. RAG 검색 경로 통합 및 평가 데이터

### 3.1 No-CE 검색 경로

```mermaid
flowchart TD
    Q[Question] --> B[BM25 Top 50]
    Q --> D[Base BGE + PCA + HNSW Top 50]
    B --> R[Weighted RRF candidate merge]
    D --> R
    R --> F[9 ranking features]
    F --> L[LightGBM LambdaMART]
    L --> T[Top 5 / retry Top 10]
    T --> G[Existing RAG guardrails and generation]
```

`rag_pipeline.py`에서 `load_search_system("lambdamart")`로 SearchRanking 자산을 로딩한다. `retrieve_all_lambdamart()`는 기존 특징 생성 및 정렬 함수를 재사용하며 CE 추론을 호출하지 않는다. 공통 특징 생성기에서 CE 자리에 임시 0을 넣고 실제 입력 행렬에서는 해당 열을 제외한다. 결과는 기존 `row_id`, `chunk_id`, `filename`, `text`, `score` 형식을 유지하며 `score`는 LambdaMART의 raw score다. `top_k`는 1~10으로 제한한다.

모델 및 Baseline 해시, LightGBM 버전, 특징 순서, 검색 설정, Corpus/HNSW 해시, FAISS 차원·벡터 수, BM25 원문·ID·행 순서를 대조한다. 평가 시 PCA와 BM25 파일 해시도 별도로 기록한다. 모든 자산 해시를 사전 고정값과 비교한 것은 아니다. 기존 `stage3` 등 검색 모드는 유지한다.

### 3.2 평가 데이터 및 공통 조건

| 데이터 | 답변 가능 / 불가능 | 용도 |
|---|---:|---|
| `val_106.json` | 77 / 29 | 개발 세트 및 RAG 통합 평가 |
| `test_fresh_120.json` | 80 / 40 | 기존 평가 데이터 재사용 최종 비교 |
| Profile subset | 9 / 3 | 워밍업 후 반복 지연·메모리 측정 |

두 구성은 같은 Corpus, 검색 자산, 생성 모델, 프롬프트, Guardrail, 출력 설정을 사용한다. 검색 정책만 다르다. `test_fresh_120.json`에 대해 별도 SHA-256 검증을 추가하고 기존 개발 데이터·Corpus·HNSW·검색 설정 검증을 유지했다. 과거 RAG 모델 비교에 사용된 120개 문항이므로 완전히 독립된 신규 Test가 아니다. 신규 Holdout 후보(v1/v2)는 합성 Negative 오분류 및 검토 부족으로 확정하지 않았고 평가에서 제외했다.

Stage3는 기존 CE의 FP32 raw Logit을 사용한다. 120문항 평가에서 1,200/1,200 Logit이 유한값임을 확인했다. CUDA 초기화와 FAISS 스레드 제한은 실행 안정성 확보 목적이며 모델이나 검색 설정의 재학습을 의미하지 않는다.

## 4. RAG 통합 평가

### 4.1 개발 세트 106개 (리팩토링 전 전체 평가)

| 지표 | Stage3 | No-CE LambdaMART |
|---|---:|---:|
| Exact Match (%) | 0.00 | 0.00 |
| Token F1 (%) | 18.15 | 14.39 |
| 정상 거부율 (%) | 65.52 | 86.21 |
| 오거부율 (%) | 51.95 | 64.94 |
| 불가능 응답률 (%) | 34.48 | 13.79 |
| 전체 검색 시간 (s) | 24.831 | 12.344 |
| 전체 답변 단계 시간 (s) | 2,833.060 | 737.303 |

### 4.2 기존 120개 문항 재사용 비교 (리팩토링 후)

| 지표 | Stage3 | No-CE LambdaMART | 차이 (No-CE − Stage3) |
|---|---:|---:|---:|
| Exact Match (%) | 1.25 | 0.00 | -1.25%p |
| Token F1 (%) | 10.61 | 6.11 | -4.50%p |
| 정상 거부율 (%) | 92.50 | 95.00 | +2.50%p |
| 오거부율 (%) | 78.75 | 91.25 | +12.50%p |
| 불가능 응답률 (%) | 7.50 | 5.00 | -2.50%p |
| 답변 가능 문항 미거부 수 | 17/80 | 7/80 | -10건 |
| 답변 불가능 문항 미거부 수 | 3/40 | 2/40 | -1건 |

![120문항 RAG 품질 비교](images/integration_rag_quality_120.png)

정상 거부율은 답변 불가능 문항 중 거부한 비율, 오거부율은 답변 가능 문항 중 거부한 비율이다. EM과 Token F1은 답변 가능 문항을 기준으로 한 문자열 기반 자동 평가이며 기술 정답률이 아니다. 미거부 또는 `ANSWER_VERIFIED`도 실제 기술적 정답을 보장하지 않는다.

| Guardrail 상태 | Stage3 | No-CE LambdaMART |
|---|---:|---:|
| ANSWER_VERIFIED | 20 | 9 |
| ANSWER_NO | 3 | 2 |
| EVIDENCE_NO | 94 | 109 |
| EVIDENCE_UNCERTAIN | 2 | 0 |
| GENERATOR_ABSTAINED | 1 | 0 |
| 합계 | 120 | 120 |

No-CE는 `EVIDENCE_NO`가 더 많고 오거부율이 높았다. 이는 근거 검색 실패와 근거 판정 오류 등 여러 원인과 양립한다. 이번 요약 로그만으로 개별 원인이나 기술 정답 여부를 확정하지 않는다. 신규 120문항의 Hit@K/MRR/NDCG는 별도 측정하지 않았다.

### 4.3 속도 및 메모리 (120개 전체 평가)

| 지표 | Stage3 | No-CE LambdaMART | 감소율 |
|---|---:|---:|---:|
| 전체 검색 시간 (s) | 21.684 | 10.365 | 52.20% |
| 전체 검색 시간 / 120 (ms) | 180.70 | 86.38 | 52.20% |
| 전체 답변 단계 시간 (s) | 1,989.653 | 385.976 | 80.60% |
| 답변 단계 시간 / 120 (s) | 16.58 | 3.22 | 80.60% |
| Peak Process RSS (GiB) | 11.849 | 6.534 | 44.86% |

![120문항 평균 검색 시간](images/integration_search_latency_120.png)

![120문항 Peak Process RSS](images/integration_memory_120.png)

검색 전체 소요 시간은 약 2.09배 단축됐다. 검색 시간/문항 수는 배치 전체 시간의 평균이며 단일 요청의 실제 p50/p95 지연과 동일하지 않다. 답변 단계 시간 감소는 높은 거부율에 따른 생성·검증 작업량 감소를 포함하므로 동일 답변 품질에서의 순수 최적화 효과로 주장하지 않는다. Peak Process RSS는 Windows 프로세스의 최대 Working Set이며 GPU VRAM 사용량이 아니다.

## 5. 리팩토링 및 성능 프로파일

### 검색 시스템 수명 관리

`LambdaMARTSearchSystem`은 기존 4-tuple 인터페이스를 유지하고 인스턴스별 Booster를 보관한다. `prepare_no_ce()`는 최초 성공한 검증 및 모델 로딩 결과만 저장한다. 이후 동일 인스턴스에서 검색할 때 재사용한다. 초기화 잠금은 최초 모델 로딩만 보호하며 전체 병렬 검색 안전성을 보장하지 않는다. 자산 변경 시 새 인스턴스를 로딩해야 한다. 기존 로더의 경로를 일시 변경하는 구현은 순차 CLI 실행을 전제로 한다.

No-CE 검색 자산 검증과 로딩을 매 요청마다 반복하지 않도록 검색 시스템을 재사용했다. 동일한 질문에 대한 검색 순위 및 답변 결과가 변경되지 않는지 회귀 검사했다.

12개 개발 문항, 2회 반복(24개 측정), 워밍업 2개, Seed 42, CUDA 환경의 결과다.

| 지표 | Stage3 (기존) | No-CE (수정 전) | No-CE (수정 후) |
|---|---:|---:|---:|
| 검색 mean (ms) | 293.06 | 2,183.23 | 56.41 |
| 검색 p50 (ms) | 283.05 | 2,174.69 | 55.71 |
| 검색 p95 (ms) | 419.64 | 2,256.22 | 72.33 |
| 답변 단계 mean (ms) | 27,160.14 | 4,412.54 | 4,327.96 |
| 답변 단계 p95 (ms) | 112,774.79 | 11,480.39 | 12,354.64 |
| 검색+답변 phase sum mean (ms) | 27,453.21 | 6,595.77 | 4,384.37 |
| 검색+답변 phase sum p95 (ms) | 113,073.49 | 13,634.15 | 12,417.54 |
| Peak Process RSS (GiB) | 10.818 | 4.865 | 4.881 |
| 검색 Peak CUDA allocated (GiB) | 0.288 | 0.140 | 0.140 |
| 답변 Peak CUDA allocated (GiB) | 7.386 | 5.288 | 5.288 |

![리팩토링 전후 검색 지연](images/integration_refactor_latency.png)

![프로파일 Peak CUDA allocated 비교](images/integration_profile_cuda.png)

No-CE 리팩토링 전후 평균 검색 시간은 97.42% 감소(38.70배 단축), phase sum 평균은 33.53% 감소했다. 단, 답변 단계 p95는 증가했으며 프로파일링 표본이 작으므로 통계적 유의성은 주장하지 않는다. Phase sum은 분리 측정한 동일 문항의 검색 시간과 답변 시간의 합으로, 직접 측정한 단일 요청 E2E 지연이 아니다. CUDA 수치는 PyTorch allocator 기준으로 전체 GPU 메모리 사용량과 다르다.

## 6. 통합 및 회귀 검증

| 검증 | 관측 결과 |
|---|---|
| 기존 retrieval/rag/evaluate 테스트 | 67 passed, 36 subtests passed |
| 초기 SearchRanking 산출물 회귀 테스트 | 9 passed |
| 리팩토링 후 SearchRanking 회귀 테스트 | 11 passed (22.29s) |
| 개발 세트 검색 순위 일치 | 106/106 |
| 프로파일 검색 순위 일치 | 12/12 |
| 프로파일 답변 완전 일치 | 12/12 |
| 반복 검색 / 검색 시스템 초기화 | 일치 / 1회 |
| 120문항 Stage3 CE raw logits | 1,200/1,200 finite, 체크포인트 SHA 검증 통과 |
| 120문항 검색·답변 처리 | 두 구성 모두 120/120 완료 |

120문항 평가를 위한 데이터셋 SHA 검증 분기 추가 이후 두 전체 평가가 정상 종료됐다. 기존 전체 회귀 테스트를 해당 마지막 변경 이후 다시 실행한 로그는 제공되지 않았다. 따라서 위 회귀 통과 기록은 해당 실행 시점의 결과로 한정한다.

## 7. 재현 방법 및 산출물

기존 모델과 인덱스가 설치되어 있는 Windows 프로젝트 루트에서, 기존 `configs/rag/v3.yaml`을 복제해 dataset.path만 `data/processed/test_fresh_120.json`, expected_count를 120으로 변경한 `v3_test120.yaml`과 해당 데이터셋 해시를 지원하는 `evaluate_rag.py`를 사용한다. 기존 개발 세트 기준선 파일을 변경하지 않는다.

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

이미 생성된 결과를 덮어쓰지 않도록 재현 실행 시 새 output-dir을 지정한다. 이 명령은 재현 기록이며 기존 결과가 있다면 다시 실행할 필요는 없다.

| 경로 (IBMTechSupport 기준) | 내용 |
|---|---|
| `SearchRanking/results/baseline.json` | 개발 기준선 및 자산 검증 정보 |
| `SearchRanking/models/lambdamart_no_ce/lambdamart.txt` | No-CE 모델 |
| `SearchRanking/results/lambdamart_no_ce_training.json` | No-CE 학습 및 자산 정보 |
| `SearchRanking/results/rag_full/{stage3,lambdamart}/` | 106문항 평가 |
| `SearchRanking/results/rag_profile/{stage3,lambdamart}/` | 초기 반복 지연 측정 |
| `SearchRanking/results/rag_profile_refactored/lambdamart/` | 리팩토링 후 반복 지연 측정 |
| `SearchRanking/results/final_test/{stage3,lambdamart}/` | 120문항 비교 결과 (`predictions.jsonl`, `metrics.json`) |
| `SearchRanking/tests/test_rag_artifacts.py` | 산출물 및 검색·답변 회귀 테스트 |
| `scripts/rag_pipeline.py`, `scripts/evaluate/evaluate_rag.py` | 선택적 검색 경로 및 공통 평가 |

## 8. 결론 및 한계

- Stage3를 기존 기본 검색 정책으로 유지한다. No-CE LambdaMART는 낮은 검색 지연과 프로세스 메모리 비용이 필요한 경우의 선택적 대안으로 보존한다.
- No-CE는 120문항에서 전체 검색 시간 52.20%, Peak Process RSS 44.86% 감소를 기록했으나 Token F1은 4.50%p 하락하고 오거부율은 12.50%p 증가했다. 속도 개선이 답변 품질 개선을 의미하지 않는다.
- 두 모델의 높은 오거부율은 RAG 품질 개선이 필요함을 보여준다. 개별 검색 실패, 판정 실패, 생성 오류를 전수 분류하지 않았으므로 원인은 확정하지 않는다.
- 기술 정답률의 전문가 검증, 신규 독립 Holdout, 120문항의 Hit@K/MRR/NDCG, 실제 단일 요청 E2E 지연 및 전체 물리 VRAM 측정은 완료하지 않았다. 기존 프로파일은 개발 데이터 12개 질문의 반복 측정이다.
- 이 문서는 기존 단계별 문서, 제공된 실행 로그, `RESULTS.md`, `train_lambdamart.py`, `rag_pipeline.py`, `evaluate_rag.py`의 해당 버전에 기반한다. 원본 로컬 결과 JSON/JSONL 전수 검산 및 재실행은 수행하지 않았다. 그래프는 기록된 수치로 작성했다.

현재 구현 및 비교 결과는 보존한다. 기존 서비스 교체나 추가 학습은 수행하지 않으며 후속 RAG 개선 실험과 분리한다.
