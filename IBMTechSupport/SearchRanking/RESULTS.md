# SearchRanking — 최종 실험 결과

## 1. 실험 목적 및 결론

IBMTechSupport의 검색 계층에서 Embedding Fine-tuning, CrossEncoder Fine-tuning 및 Learning to Rank를 실험하고, 검색 품질·RAG 답변 품질·실행 비용을 비교했다. 기존 서비스 설정을 보존하면서 CrossEncoder를 제거한 LambdaMART(No-CE)를 선택적 검색 경로로 통합했다.

**결론: 기존 Stage3 검색 정책을 기본 비교 기준으로 유지하고, No-CE LambdaMART는 경량 검색 대안으로 보존한다.** No-CE는 검색 시간과 메모리를 줄였으나 RAG 답변 품질이 하락하여 기본 모델을 대체할 근거는 확보하지 못했다. 서비스 기본 설정을 No-CE로 변경하지 않았다. 두 구성 모두 높은 오거부율을 보이므로 RAG 품질 개선은 별도 실험으로 다룬다.

## 2. 실험 환경 및 비교 구성

| 항목 | 구성 |
|---|---|
| 초기 학습 환경 | MacBook Air M2, 통합 메모리 8GB, CPU/MPS |
| 통합 평가 환경 | Windows, NVIDIA RTX 3060 Ti 8GB, CUDA |
| 공통 Embedding | `BAAI/bge-small-en-v1.5` |
| Sparse / Dense | BM25 / FAISS HNSW |
| 인덱스 | 111,023개 청크, PCA 384 → 192, M=32, efSearch=128 |
| CrossEncoder | `ms-marco-MiniLM-L6-v2`, CUDA FP32 (Stage3) |
| 경량 랭커 | LightGBM LambdaMART, CE Logit 제외 9개 특징 |
| 생성 모델 | Qwen2.5-1.5B-Instruct 계열, CUDA FP16 |
| RAG 설정 | v3, Top 5 / 재시도 Top 10, 동일 프롬프트 및 Guardrail |
| CUDA 통합 평가 FAISS 스레드 | 런타임 1개, 원본 YAML 4개 유지 |

Stage3는 기존 서비스 검색 정책이며, 고정 후보 재정렬 실험의 단순 CrossEncoder 기준선과 동일한 비교 대상으로 간주하지 않는다. No-CE는 BM25/Dense 후보, RRF 및 기술 식별자 기반 특징을 사용하고 CrossEncoder 추론을 생략한다. 실제 비교에는 기존 BGE 모델을 사용했으며 학습된 Embedding과 CrossEncoder를 결합한 모든 초기 계획의 조합을 검증한 것은 아니다.

## 3. 데이터 및 평가 범위

| 데이터 | 구성 | 용도 |
|---|---|---|
| `train_clean.json` 기반 학습 자료 | 질문·청크, 검토된 Positive/Negative | 검색 모델 학습 |
| `val_106.json` | 답변 가능 77 / 불가능 29 | 개발 세트, 설정 선정 및 통합 평가 |
| 승인 근거 청크 평가 | 74개 질문 | 고정 후보 근거 청크 관련성 평가 |
| `test_fresh_120.json` | 답변 가능 80 / 불가능 40 | 기존 평가 데이터 재사용, 최종 비교 |

`test_fresh_120.json`은 과거 RAG 모델 평가에 사용되었으므로 완전히 독립적인 신규 보류 세트가 아니다. SHA-256은 `b8258ce0fede666ac1b7714c6c3b2c83a41950e29bc8ca7215bcd560bf76ab34`이며 평가 코드는 별도 해시 검증을 적용한다. Corpus와 HNSW 및 기존 검색 설정 검증도 유지했다. BM25 파일과 PCA 해시는 결과에 기록한다.

새로운 Holdout 후보 생성(v1/v2)은 합성 Negative의 오분류 및 검토 부족으로 중단했다. 후보 및 검토 이력은 보존할 수 있으나 최종 평가에는 사용하지 않았다. 따라서 신규 독립 평가 완료를 주장하지 않는다.

## 4. 학습 및 검색 랭킹 결과

### 4.1 Embedding 및 CrossEncoder

Random/Hard Negative Sampling 및 Triplet 기반 Embedding 학습을 실험했다. Random Triplet 모델의 개별 검색 개선이 Hybrid 조합의 개선으로 이어지지 않아 통합 비교에서는 기존 BGE를 유지했다. 이 문서에서 해당 단계의 원본 측정 파일을 직접 확인하지 못했으므로 상세 수치와 통계는 재기재하지 않는다.

CrossEncoder는 62개 질문, 204개 Pair(Positive 62, Hard Negative 71, Random Negative 71)로 Pointwise BCE 학습을 수행했다. 전체 22,713,601개 파라미터를 업데이트했으며 Train-set Eval Loss는 0.510814 → 0.258491이었다. 동일 개발 후보에서 MRR/NDCG가 하락했으므로 기존 모델을 유지했다.

| 평가 범위 | 지표 | 기존 CE | Fine-tuned CE |
|---|---|---:|---:|
| 문서 77개 | Hit@5 | 0.8442 | 0.8442 |
| 문서 77개 | MRR@10 | 0.6603 | 0.6403 |
| 문서 77개 | NDCG@5 | 0.6935 | 0.6776 |
| 근거 74개 | Hit@5 | 0.7162 | 0.7162 |
| 근거 74개 | MRR@10 | 0.5639 | 0.5402 |
| 근거 74개 | NDCG@5 | 0.5135 | 0.4990 |

### 4.2 LambdaMART 학습 및 특징 분석

339개 질문의 Top 10 후보 3,390개 중 Positive와 승인 Negative가 모두 존재하는 37개 그룹, 78개 행(Positive 37, Negative 41)을 학습에 사용했다. LightGBM `lambdarank`, 50개 Tree, Max Depth 3, Learning Rate 0.05로 Full 모델을 학습했다. Full 모델은 10개 특징, 147개 Split으로 구성되며 No-CE는 CE Logit을 제거한 9개 특징으로 재학습했다.

Full 모델에서 `rrf_score`와 `hybrid_rank`의 Gain 비율 합은 91.86%, CE Logit은 0.95%였다. CE Logit 제거 실험은 개발 세트에서 MRR/NDCG를 개선했다. 이는 해당 데이터에서의 결과이며 특징의 인과적 효과나 다른 코퍼스에서의 우위를 보장하지 않는다.

**고정 후보 문서 평가(77개 질문)**

| 모델 | Hit@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|
| Weighted RRF | 0.7792 | 0.6662 | 0.6755 |
| 기존 CrossEncoder | 0.8442 | 0.6603 | 0.6935 |
| Full LambdaMART | 0.8571 | 0.6833 | 0.7133 |
| No-CE LambdaMART | 0.8571 | 0.6963 | 0.7229 |

**고정 후보 근거 청크 평가(74개 질문)**

| 모델 | Hit@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|
| Weighted RRF | 0.6486 | 0.5585 | 0.4930 |
| 기존 CrossEncoder | 0.7162 | 0.5639 | 0.5135 |
| Full LambdaMART | 0.7162 | 0.5721 | 0.5203 |
| No-CE LambdaMART | 0.7162 | 0.5856 | 0.5299 |

No-CE vs Full의 문서 MRR@10 평균 차이는 +0.012987(탐색적 95% Bootstrap CI [+0.001082, +0.033550])이다. No-CE vs 기존 CE의 문서 MRR@10 CI는 [-0.025361, +0.096069]로 0을 포함한다. 동일 개발 세트로 특징 제거와 모델 선정을 했으므로 독립 검증으로 해석하지 않는다. 고정 후보에서 문서 Candidate Miss 8/77, 근거 Candidate Miss 19/74는 재정렬만으로 해결되지 않는다.

### 4.3 서비스 검색 정책 비교

개발 세트 서비스 검색 평가에서 Stage3 문서 Hit@5는 0.8831, NDCG@5는 0.7317로 보고됐다. No-CE의 0.8571, 0.7229보다 높다. 단순 CE 고정 후보 실험에서의 No-CE 개선을 기존 서비스 정책 대비 개선으로 확대 해석하지 않는다.

## 5. RAG 통합 비교

### 5.1 개발 세트 106개 (리팩토링 전 전체 평가)

| 지표 | Stage3 | No-CE LambdaMART |
|---|---:|---:|
| Exact Match (%) | 0.00 | 0.00 |
| Token F1 (%) | 18.15 | 14.39 |
| 정상 거부율 (%) | 65.52 | 86.21 |
| 오거부율 (%) | 51.95 | 64.94 |
| 불가능 응답률 (%) | 34.48 | 13.79 |
| 전체 검색 시간 (s) | 24.831 | 12.344 |
| 전체 답변 단계 시간 (s) | 2,833.060 | 737.303 |

### 5.2 기존 120개 문항 재사용 비교 (리팩토링 후)

| 지표 | Stage3 | No-CE LambdaMART | 차이 (No-CE − Stage3) |
|---|---:|---:|---:|
| Exact Match (%) | 1.25 | 0.00 | -1.25%p |
| Token F1 (%) | 10.61 | 6.11 | -4.50%p |
| 정상 거부율 (%) | 92.50 | 95.00 | +2.50%p |
| 오거부율 (%) | 78.75 | 91.25 | +12.50%p |
| 불가능 응답률 (%) | 7.50 | 5.00 | -2.50%p |
| 답변 가능 문항 미거부 수 | 17/80 | 7/80 | -10건 |
| 답변 불가능 문항 미거부 수 | 3/40 | 2/40 | -1건 |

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

### 5.3 속도 및 메모리 (120개 전체 평가)

| 지표 | Stage3 | No-CE LambdaMART | 감소율 |
|---|---:|---:|---:|
| 전체 검색 시간 (s) | 21.684 | 10.365 | 52.20% |
| 전체 검색 시간 / 120 (ms) | 180.70 | 86.38 | 52.20% |
| 전체 답변 단계 시간 (s) | 1,989.653 | 385.976 | 80.60% |
| 답변 단계 시간 / 120 (s) | 16.58 | 3.22 | 80.60% |
| Peak Process RSS (GiB) | 11.849 | 6.534 | 44.86% |

검색 전체 소요 시간은 약 2.09배 단축됐다. 검색 시간/문항 수는 배치 전체 시간의 평균이며 단일 요청의 실제 p50/p95 지연과 동일하지 않다. 답변 단계 시간 감소는 높은 거부율에 따른 생성·검증 작업량 감소를 포함하므로 동일 답변 품질에서의 순수 최적화 효과로 주장하지 않는다. Peak Process RSS는 Windows 프로세스의 최대 Working Set이며 GPU VRAM 사용량이 아니다.

## 6. 리팩토링 및 반복 지연 측정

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

No-CE 리팩토링 전후 평균 검색 시간은 97.42% 감소(38.70배 단축), phase sum 평균은 33.53% 감소했다. 단, 답변 단계 p95는 증가했으며 프로파일링 표본이 작으므로 통계적 유의성은 주장하지 않는다. Phase sum은 분리 측정한 동일 문항의 검색 시간과 답변 시간의 합으로, 직접 측정한 단일 요청 E2E 지연이 아니다. CUDA 수치는 PyTorch allocator 기준으로 전체 GPU 메모리 사용량과 다르다.

## 7. 통합 및 회귀 검증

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

## 8. 재현 방법 및 산출물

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

## 9. 적용 조건 및 한계

- 기존 Stage3를 기본 품질 기준으로 유지한다. No-CE는 낮은 검색 비용이 필요한 환경의 선택적 후보이며 답변 품질 손실을 고려해야 한다.
- 개발 세트에서 모델 및 특징을 선정했다. 재사용 120문항은 완전히 독립된 평가가 아니며 신규 Holdout은 확정하지 않았다.
- LambdaMART 학습은 37개 질문 그룹과 부분 관련성 레이블에 의존한다. 작은 표본 및 동일 개발 세트 반복 선정에 따른 편향이 있다.
- RAG 기술 정답률은 사람이 검증한 별도 지표가 아니다. 높은 오거부율의 원인 분석, 근거 판정 개선 및 기술 정답 검토는 후속 RAG 프로젝트 범위로 남긴다.
- 본 보고서는 제공된 실행 로그, 기존 4·5단계 보고서 및 평가·통합 코드에 기반한다. 로컬 원본 `metrics.json`/`predictions.jsonl` 전수 대조나 실제 재실행은 수행하지 않았다. 초기 Embedding 실험 상세 수치는 원본 파일 미확인으로 생략했다.

검색 모델 학습·비교, 선택적 RAG 통합 및 관측된 리팩토링 회귀 검증은 수행되었다. 초기 계획의 모든 조건을 충족했다고 주장하지 않으며, 신규 독립 평가와 사람 검증 기술 정답률은 미완료 상태로 기록한다. 현재 범위에서 모델 추가 학습 없이 결과를 보존하고 후속 RAG 품질 개선과 분리한다.
