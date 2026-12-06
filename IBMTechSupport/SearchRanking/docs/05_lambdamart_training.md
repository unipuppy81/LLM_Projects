# Learning to Rank — LambdaMART 학습 및 평가

## 1. 실험 목적

BM25, 기존 BGE 임베딩 검색 및 기존 CrossEncoder의 신호를 LightGBM LambdaMART로 결합하여 고정 검색 후보의 순위를 개선할 수 있는지 확인했다. 기존 검색 모델과 인덱스를 보존하며, 학습된 Embedding/CrossEncoder의 결합 실험은 포함하지 않았다.

## 2. 학습 후보와 관련성 레이블

2단계 Mining 후보를 Weighted RRF(k=10, BM25 0.5, Dense 1.0)로 정렬하고 문서당 청크 하나, 질문당 Top 10을 선택했다. 확인된 Positive=1, 승인된 Negative=0만 학습에 사용했다. 미검토 후보를 자동으로 Negative로 처리하지 않았다.

| 항목 | 수량 |
|---|---:|
| 질문 | 339 |
| 후보 | 3,390 |
| 검증 Positive | 174 |
| 승인 Negative | 62 |
| 미검증 | 3,139 |
| Validation 참조 제외 | 15 |
| Positive Hit 질문 | 174 |
| 승인 Negative Hit 질문 | 55 |
| Positive만 있는 질문 | 137 |
| 학습 가능 그룹 | 37 |
| 학습 행 | 78 (Positive 37, Negative 41) |
| 추가 검토 Queue | 1,514 |

학습 그룹은 2개 행인 그룹 33개와 3개 행인 그룹 4개로 구성됐다. 전체 후보 중 일부 레이블만 학습에 사용했으므로 학습·추론 후보 분포가 다르며, 37개 질문의 대표성에는 한계가 있다.

## 3. Feature Engineering

| Feature | 설명 | 학습 결측 |
|---|---|---:|
| bm25_score | BM25 검색 점수 | 16 |
| bm25_rank | BM25 순위 | 16 |
| dense_score | Dense 검색 유사도 | 1 |
| dense_rank | Dense 순위 | 1 |
| rrf_score | Weighted RRF 점수 | 0 |
| hybrid_rank | Hybrid 순위 | 0 |
| crossencoder_logit | 기존 CrossEncoder 관련성 Logit | 0 |
| product_match | 제품명 일치 | 0 |
| version_match | 버전 후보 일치 | 0 |
| error_code_match | 오류 코드 일치 | 0 |

37개 그룹의 원래 후보 370개를 추론하여 학습용 78×10 행렬을 만들었다. 검색 채널에 없는 값은 결측으로 유지했다. 레이블·정답은 입력 특징에 포함하지 않았다. 기존 사전학습 CrossEncoder를 사용하므로 이번 도메인 Fine-tuning 학습 질문에 대한 in-sample 모델 점수를 사용하지 않았다. 기술 식별자 특징은 규칙 기반이며 추출 오류 가능성이 있다. `error_code_match`는 Dataset 구성 시 Feature Bin이 0이었다.

## 4. LambdaMART 학습

LambdaRank는 질문별 문서 쌍의 순위 변경이 NDCG에 미치는 영향을 반영한 학습 신호를 구성한다. LambdaMART는 이를 Gradient Boosted Decision Tree로 최적화한다. 각 그룹의 행은 연속으로 배치하며 그룹 크기의 합은 전체 행 수와 같아야 한다.

| 설정 | 값 |
|---|---|
| 환경 | MacBook Air M2, `.venvmac`, LightGBM 4.7.0 |
| Objective / Boosting | lambdarank / gbdt |
| Device / Threads | CPU / 2 |
| Learning Rate / Rounds | 0.05 / 50 |
| Max Depth / Num Leaves | 3 / 7 |
| Min Data in Leaf / L2 | 5 / 1.0 |
| Label Gain / Eval K | [0, 1] / [1, 3, 5] |
| LambdaRank Truncation | 8 |
| Seed | 42 |

macOS에서 `libomp.dylib` 누락으로 최초 로딩이 실패했으며 이후 Setup 실행은 정상 완료됐다. 설치 의존성은 `brew install libomp`로 해결하도록 안내했다.

| 검증 | Smoke | Full |
|---|---:|---:|
| 그룹 | 12 | 37 |
| 행 | 25 | 78 |
| Tree | 10 | 50 |
| Split | 10 | 147 |
| 학습 시간(초) | 0.0082 | 0.0134 |
| 모델 저장·재로드 / 예측 일치 | 성공 | 성공 |

Full 학습에서 4번째 Round부터 Train NDCG@1/3/5=1.0이었다. 학습 전 Zero Score의 NDCG@1은 0.972973, NDCG@5는 0.990025로, 동점 시 기존 입력 순서의 영향이 있다. 이는 무작위 기준선이 아니다.

| 모델 (레이블이 있는 학습 행만) | NDCG@1 | NDCG@3 | NDCG@5 |
|---|---:|---:|---:|
| RRF | 0.972973 | 0.990025 | 0.990025 |
| CrossEncoder | 0.945946 | 0.980050 | 0.980050 |
| LambdaMART | 1.000000 | 1.000000 | 1.000000 |

![Training NDCG](images/lambdamart_training.png)

## 5. 고정 후보 Validation 평가

기존 BM25/Dense Top 50 검색을 재실행해 RRF 후보와 특징을 복구했다. 4단계의 Hybrid Top 10 및 기존 CrossEncoder 순위와 각각 77/77 일치했다. 77개 답변 가능 질문의 문서 평가와 74개 승인 근거 청크 평가를 분리했다. 코퍼스 111,023개 청크, 기존 BGE PCA 192차원 HNSW(M=32, efSearch=128)를 유지했다.

### 문서 단위 (77개)

| 모델 | Hit@5 | MRR@10 | NDCG@5 | Hit@10 |
|---|---:|---:|---:|---:|
| RRF | 0.7792 | 0.6662 | 0.6755 | 0.8961 |
| CrossEncoder | 0.8442 | 0.6603 | 0.6935 | 0.8961 |
| LambdaMART | 0.8571 | 0.6833 | 0.7133 | 0.8961 |
| No-CE (근사) | 0.8571 | 0.6963 | 0.7229 | 0.8961 |

### 근거 청크 단위 (74개)

| 모델 | Hit@5 | MRR@10 | NDCG@5 | Hit@10 |
|---|---:|---:|---:|---:|
| RRF | 0.6486 | 0.5585 | 0.4930 | 0.7432 |
| CrossEncoder | 0.7162 | 0.5639 | 0.5135 | 0.7432 |
| LambdaMART | 0.7162 | 0.5721 | 0.5203 | 0.7432 |
| No-CE (근사) | 0.7162 | 0.5856 | 0.5300 | 0.7432 |

No-CE는 아래 Ablation에서 `crossencoder_logit` 제거 후 재학습한 모델이다. 해당 값은 출력된 Full 지표와 차이의 합으로 계산한 근사값이다. Hit@10은 고정 후보 내 재정렬이므로 변하지 않는다.

![Ranking comparison](images/lambdamart_ranking.png)

### 지연 시간 (검색 제외)

MPS CrossEncoder, CPU LightGBM, 워밍업 후 3회 반복 측정 결과다.

| 항목 | p50(ms) | p95(ms) |
|---|---:|---:|
| CrossEncoder | 162.0956 | 205.8736 |
| LambdaMART 단독 | 0.0977 | 0.1534 |
| LambdaMART Pipeline | 167.4814 | 211.2462 |

Pipeline은 CrossEncoder 점수 계산, 특징 생성 및 LambdaMART 예측·정렬 시간을 합한 값이다. No-CE의 실제 경량 파이프라인 지연은 측정하지 않았다.

## 6. Feature Importance 및 Ablation

| Feature | Split | Gain | Gain 비율(%) |
|---|---:|---:|---:|
| rrf_score | 33 | 287.391315 | 77.26 |
| hybrid_rank | 17 | 54.326817 | 14.60 |
| bm25_score | 33 | 12.180079 | 3.27 |
| bm25_rank | 14 | 10.402479 | 2.80 |
| dense_rank | 25 | 3.933412 | 1.06 |
| crossencoder_logit | 17 | 3.526958 | 0.95 |
| dense_score | 8 | 0.239427 | 0.06 |
| product_match | 0 | 0 | 0 |
| version_match | 0 | 0 | 0 |
| error_code_match | 0 | 0 | 0 |

RRF Score와 Hybrid Rank의 Gain 비율 합은 91.86%다. Split/Gain은 학습 트리 내부 통계이며 특징의 인과적 기여를 의미하지 않는다.

![Feature importance](images/lambdamart_importance.png)

동일 학습 데이터와 설정에서 특징을 제거하고 재학습했다. Full 모델 순위는 이전 평가와 77/77 일치했다. 아래 변화량은 제거 모델 − Full이다.

| 제거 특징 | 문서 MRR@10 | 문서 NDCG@5 | 근거 MRR@10 | 근거 NDCG@5 |
|---|---:|---:|---:|---:|
| bm25_score | -0.0043 | -0.0188 | -0.0017 | -0.0138 |
| bm25_rank | -0.0010 | -0.0064 | -0.0017 | -0.0068 |
| dense_score | 0 | 0 | 0 | 0 |
| dense_rank | +0.0036 | -0.0021 | +0.0035 | -0.0023 |
| rrf_score | -0.0166 | -0.0075 | -0.0173 | -0.0096 |
| hybrid_rank | -0.0092 | -0.0112 | -0.0027 | +0.0005 |
| crossencoder_logit | +0.0130 | +0.0096 | +0.0135 | +0.0097 |
| product_match | 0 | 0 | 0 | 0 |
| version_match | 0 | 0 | 0 | 0 |
| error_code_match | 0 | 0 | 0 | 0 |
| BM25 group | -0.0146 | -0.0268 | -0.0128 | -0.0191 |
| Dense group | +0.0032 | -0.0071 | +0.0030 | -0.0055 |
| RRF group | -0.0383 | -0.0305 | -0.0128 | -0.0048 |
| Technical group | 0 | 0 | 0 | 0 |

![Feature ablation](images/lambdamart_ablation.png)

CE Logit 제거 모델의 개선이 관찰됐다. 기술 식별자 특징은 현재 학습에서 분할에 사용되지 않았으나 일반적으로 불필요하다는 결론은 아니다. Dense/BM25 특징군 제거 실험에서도 RRF 특징은 남으므로 해당 검색 채널 자체를 제거한 실험으로 해석할 수 없다.

## 7. 대응 오류 분석

동일 질문별 지표 차이를 계산하고 질문 단위 Bootstrap 10,000회(기본 설정, Seed 42)로 탐색적 95% 신뢰구간을 구했다.

| 비교 | 범위 | 지표 | 개선/유지/하락 | 평균 차이 | 95% CI |
|---|---|---|---|---:|---|
| Full − CE | 문서 | Hit@5 | 4/70/3 | +0.012987 | [-0.051948, +0.077922] |
| Full − CE | 문서 | MRR@10 | 16/47/14 | +0.023016 | [-0.037484, +0.081860] |
| Full − CE | 문서 | NDCG@5 | 16/47/14 | +0.019770 | [-0.033376, +0.071719] |
| Full − CE | 근거 | Hit@5 | 2/70/2 | 0 | [-0.054054, +0.054054] |
| Full − CE | 근거 | MRR@10 | 12/50/12 | +0.008258 | [-0.047601, +0.061303] |
| Full − CE | 근거 | NDCG@5 | 12/50/12 | +0.006763 | [-0.031967, +0.044765] |
| No-CE − Full | 문서 | Hit@5 | 0/77/0 | 0 | [0, 0] |
| No-CE − Full | 문서 | MRR@10 | 4/73/0 | +0.012987 | [+0.001082, +0.033550] |
| No-CE − Full | 문서 | NDCG@5 | 4/73/0 | +0.009646 | [+0.000552, +0.025134] |
| No-CE − Full | 근거 | Hit@5 | 0/74/0 | 0 | [0, 0] |
| No-CE − Full | 근거 | MRR@10 | 4/70/0 | +0.013514 | [+0.001126, +0.034910] |
| No-CE − Full | 근거 | NDCG@5 | 4/70/0 | +0.009675 | [+0.000574, +0.025532] |
| No-CE − CE | 문서 | Hit@5 | 4/70/3 | +0.012987 | [-0.051948, +0.077922] |
| No-CE − CE | 문서 | MRR@10 | 18/48/11 | +0.036003 | [-0.025361, +0.096069] |
| No-CE − CE | 문서 | NDCG@5 | 18/48/11 | +0.029417 | [-0.024298, +0.082354] |
| No-CE − CE | 근거 | Hit@5 | 2/70/2 | 0 | [-0.054054, +0.054054] |
| No-CE − CE | 근거 | MRR@10 | 14/51/9 | +0.021772 | [-0.035887, +0.076090] |
| No-CE − CE | 근거 | NDCG@5 | 14/51/9 | +0.016437 | [-0.023246, +0.054219] |

![Paired bootstrap confidence intervals](images/lambdamart_bootstrap.png)

Full 대비 No-CE의 MRR 개선 질문은 TRAIN_Q071, TRAIN_Q256, TRAIN_Q553, DEV_Q252다. Full 대비 CE와 No-CE 대비 CE 비교에서 하락이 큰 질문에는 DEV_Q154, TRAIN_Q006, DEV_Q186 등이 포함된다. 전체 순위 변경은 Full vs CE 77/77, No-CE vs Full 46/77, No-CE vs CE 77/77이다. 문서 Candidate Miss 8/77, 근거 Candidate Miss 19/74로 모든 재정렬 방식에서 후보 자체의 한계가 남는다. 개별 원문에 대한 의미 오류 원인은 이번 기록에서 확정하지 않았다.

## 8. 실행 및 산출물

프로젝트 루트 기준:

```bash
python -u IBMTechSupport/SearchRanking/scripts/build_ranking_dataset.py
python -u IBMTechSupport/SearchRanking/scripts/build_ranking_features.py
python -u IBMTechSupport/SearchRanking/scripts/train_lambdamart.py --mode setup
python -u IBMTechSupport/SearchRanking/scripts/train_lambdamart.py --mode smoke
python -u IBMTechSupport/SearchRanking/scripts/train_lambdamart.py --mode train
python -u IBMTechSupport/SearchRanking/scripts/evaluate_lambdamart.py
python -u IBMTechSupport/SearchRanking/scripts/analyze_lambdamart_features.py
python -u IBMTechSupport/SearchRanking/scripts/analyze_lambdamart_features.py --mode errors
```

| 산출물 | 내용 |
|---|---|
| datasets/clean/train_ranking_{candidates,labeled,review_queue}.jsonl | 후보, 학습 레이블, 검토 Queue |
| datasets/clean/train_ranking_features.jsonl | 학습 특징 |
| results/ranking_dataset_audit.json, ranking_feature_audit.json | 데이터 및 특징 검증 |
| results/lambdamart_{setup,smoke,training}.json | 학습 설정 및 결과 |
| models/lambdamart/lambdamart.txt | Full 모델 |
| results/lambdamart_comparison.json | 고정 후보 평가 |
| results/lambdamart_feature_analysis.json | 특징 중요도 및 Ablation |
| results/lambdamart_error_analysis.json | 대응 오류 분석 |

분석 스크립트는 기존 `evaluate_reranker.py`의 평가 함수와 `analyze_reranker.py`의 대응 통계 함수를 재사용한다. No-CE 모델은 Ablation 결과 예측만 기록했고 별도 서비스 체크포인트로 저장하지 않았다.

## 9. 결론 및 한계

- Full LambdaMART는 기존 CrossEncoder보다 개발 세트의 평균 MRR/NDCG가 높았지만 대응 신뢰구간은 0을 포함한다.
- No-CE는 Full보다 평균 MRR/NDCG가 높고 탐색적 신뢰구간이 양수였다. 단, 동일 개발 세트에서 14개 제거 실험을 비교했으므로 선택 편향 및 다중 비교 가능성이 있다. 독립 최종 평가가 필요하다.
- 현재 No-CE를 후속 통합 실험 후보로 두되, 체크포인트 재생성 및 실제 CE 없는 파이프라인 지연 측정, RAG 답변 품질 검증 전에는 서비스 채택을 확정하지 않는다.
- 37개 그룹과 부분 레이블, 알려지지 않은 관련 근거, 고정 후보 및 동일 개발 세트 재사용으로 일반화 결론에 한계가 있다.
- 수치는 제공된 로컬 실행 로그와 구현 파일을 기준으로 기록했다. 원본 결과 JSON을 이 문서 작성 시 직접 검산하지 않았으며 그래프는 로그 표시 정밀도를 사용한다.
