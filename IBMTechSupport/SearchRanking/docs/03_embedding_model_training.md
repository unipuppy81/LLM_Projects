# Embedding Model 학습 및 검색 최적화

## 1. 실험 구성

IBM 기술지원 도메인에서 `BAAI/bge-small-en-v1.5`를 초기 모델로 사용하여 Random Negative, Hard Negative 기반 Triplet Loss 학습과 Multiple Negatives Ranking Loss(MNRL) 학습을 비교했다. 모델별 검색 성능은 동일한 전체 코퍼스와 384차원 FlatIP에서 평가하고, 선정 모델의 PCA/HNSW 적용 효과를 별도로 측정했다.

| 항목 | 설정 |
|---|---|
| 실행 환경 | MacBook Air M2, 통합 메모리 8GB, Python 3.12 (`.venvmac`) |
| 모델 구조 | Bi-Encoder, 질문과 문서에 동일한 모델 가중치 사용 |
| 초기 모델 | `BAAI/bge-small-en-v1.5` |
| 임베딩 차원 | 384 |
| 코퍼스 | 28,481개 문서, 111,023개 청크 |
| 학습 장치 | CPU |
| 문서·질문 인코딩 | MPS |
| FAISS 검색 및 PCA/HNSW 구축 | CPU, 스레드 1 |
| 최대 입력 길이 | 512 tokens |
| 검색 Query Prefix | 빈 문자열 |
| 검색 유사도 | L2 정규화 후 Inner Product (Cosine Similarity) |

기존 서비스의 모델과 인덱스를 보존하고, 실험 산출물은 `IBMTechSupport/SearchRanking/`에 저장했다.

## 2. 학습 데이터 및 검증

| 항목 | 수량 |
|---|---:|
| 고유 학습 질문 | 62 |
| 고유 Anchor–Positive Pair | 62 |
| Random Triplet | 71 |
| Hard Triplet | 71 |
| MNRL Positive Pair | 62 |
| Validation 전체 질문 | 106 |
| 문서 검색 평가 질문 | 77 |
| 승인된 근거 청크 평가 질문 | 74 |
| 단일 근거 / 복수 근거 질문 | 50 / 24 |

Random과 Hard Triplet은 동일한 `match_id`, Anchor, Positive 및 정답을 공유한다. Negative만 변경하여 비교한다. 학습 전 승인 상태, 원본 텍스트, 중복 Negative, 학습·검증 간 질문 ID 및 정규화 질문, 참조 문서·파일명·근거 청크 충돌을 검사했다. 보류 질문 `TRAIN_Q049`, `DEV_Q243`는 학습에 사용하지 않았다. 전체 검색 코퍼스에는 검증 질문의 참조 문서도 포함되며, 이는 검색 대상과 학습 예제의 구분이다.

입력 데이터 (`datasets/clean/`):

- `train_hard_triplets.jsonl`, `train_random_matched_triplets.jsonl`
- `train_random_matched_reviewed.jsonl`, `train_hard_semantic_reviewed.jsonl`
- `train_positive_pairs.jsonl`, `train_evidence.jsonl`, `val_evidence.jsonl`

### 2.1 Token Length Audit

| 입력 | 수량 (유형별) | 최대 토큰 | 512 초과 |
|---|---:|---:|---:|
| Triplet Anchor | 71 | 245 | 0 |
| Triplet Positive | 71 | 476 | 0 |
| Random Negative | 71 | 602 | 1 |
| Hard Negative | 71 | 576 | 1 |
| MNRL Anchor | 62 | 245 | 0 |
| MNRL Positive | 62 | 476 | 0 |

Triplet의 Negative는 각 유형에서 한 건씩 최대 길이를 초과해 truncation 대상이다. MNRL에는 길이를 초과한 입력이 없었다. Negative 검토는 알려진 근거 및 의미 검토에 기반하며, 미라벨 False Negative가 없다는 보장은 아니다.

## 3. Triplet Loss 학습

### 3.1 학습 원리

Bi-Encoder는 질문과 문서를 각각 임베딩한다. Anchor $a$, Positive $p$, Negative $n$의 임베딩을 L2 정규화한 뒤 Cosine Similarity를 계산한다.

$$
L_{\mathrm{triplet}}=\max(0,\cos(a,n)-\cos(a,p)+m)
$$

Margin $m=0.2$를 기준으로 Positive 유사도가 Negative보다 충분히 높으면 Loss는 0이다. Batch Loss는 개별 Triplet Loss의 평균이며, Active Triplet은 Loss가 0보다 큰 샘플이다. Active Triplet이 감소하는 것은 학습 제약을 만족하는 비율이 증가한다는 뜻이지 전체 코퍼스 검색 품질의 개선을 보장하지 않는다.

### 3.2 통제 비교 설정

| 설정 | Random | Hard |
|---|---:|---:|
| Triplet 수 | 71 | 71 |
| Epoch | 3 | 3 |
| Batch Size | 2 | 2 |
| Batch / Epoch | 36 | 36 |
| 전체 Step | 108 | 108 |
| Learning Rate | 2e-5 | 2e-5 |
| Margin | 0.2 | 0.2 |
| Seed | 42 | 42 |
| Optimizer | AdamW | AdamW |
| Weight Decay | 0.01 | 0.01 |
| Gradient Clip Norm | 1.0 | 1.0 |

두 모델은 동일한 초기 가중치를 독립적으로 로딩하고 동일한 셔플 순서와 학습 조건으로 전체 모델 파라미터를 Fine-tuning했다. 모든 Batch에서 AdamW를 수행하므로 Loss가 0인 Batch도 Optimizer Step 수에는 포함된다. Active Triplet 수는 실제 변경된 파라미터 수나 Optimizer Step 수와 다르다.

8개 Triplet, 4 Step의 CPU 소규모 테스트에서 Loss·Gradient 계산, 파라미터 변경 및 체크포인트 저장/재로드를 확인했다. 테스트 체크포인트는 전체 학습의 초기 모델로 사용하지 않았다.

### 3.3 학습 결과

| Epoch | Random Mean Loss | Hard Mean Loss | Random Active | Hard Active |
|---|---:|---:|---:|---:|
| 1 | 0.015772 | 0.133337 | 20/71 | 68/71 |
| 2 | 0.000846 | 0.051097 | 1/71 | 35/71 |
| 3 | 0.000335 | 0.010113 | 1/71 | 12/71 |

![Triplet Loss 변화](images/embedding_triplet_loss.png)

![Active Triplet 수](images/embedding_active_triplets.png)

Hard Negative는 각 Epoch에서 더 많은 Active Triplet을 발생시켰다. Random은 두 번째 Epoch부터 대부분 Margin을 만족했다. 두 모델 모두 학습 및 체크포인트 재로드 검증을 통과했다. Hard 모델에서 학습 신호가 더 많이 발생했지만, 검색 성능 개선 여부는 전체 코퍼스 평가로 판단한다.

## 4. Multiple Negatives Ranking Loss (MNRL)

### 4.1 학습 원리 및 배치 구성

MNRL은 명시적 Negative 없이 Batch 내 다른 질문의 Positive를 Negative로 사용한다. Batch 크기를 $B$라고 하면 질문 임베딩 $q_i$와 문서 임베딩 $p_j$의 유사도 행렬은 $B \times B$이며, 대각선이 정답이다.

$$
S_{ij}=s\cdot\cos(q_i,p_j),\qquad
L=-\frac{1}{B}\sum_{i=1}^B\log\frac{\exp(S_{ii})}{\sum_{j=1}^B\exp(S_{ij})}
$$

Scale $s=20$으로 단방향 Cross Entropy를 계산한다. 크기 4인 Batch에서 질문당 다른 Positive 3개를 Negative로 사용하며, 마지막 Batch는 2개로 구성된다.

고유 Anchor–Positive Pair 62개를 추출한 뒤 동일 질문, 정규화 텍스트·답변, 공유 참조 문서·파일명·근거 청크, 다른 Positive에 포함된 정답 텍스트를 확인하여 충돌하는 Pair를 동일 Batch에 배치하지 않았다. 전체 데이터에서 충돌 조합 1개가 발견됐으며, 충돌 방지 및 전체 Pair Coverage 검사를 통과했다.

### 4.2 학습 설정 및 결과

| 설정 | 값 |
|---|---|
| 학습 데이터 | 62개 고유 Positive Pair |
| 초기 모델 | Base BGE |
| Batch Size / Epoch | 4 / 3 |
| Batch 구성 | Epoch당 4개 Batch 15회 + 2개 Batch 1회 |
| 총 Step | 48 |
| Scale / Learning Rate | 20 / 2e-5 |
| Seed / Optimizer | 42 / AdamW |
| Weight Decay / Gradient Clip | 0.01 / 1.0 |

| Epoch | Mean Loss | In-batch Accuracy |
|---|---:|---:|
| 1 | 0.053906 | 1.0000 |
| 2 | 0.023032 | 0.9839 |
| 3 | 0.017395 | 1.0000 |

![MNRL Loss 변화](images/embedding_mnrl_loss.png)

8개 Pair 소규모 테스트와 62개 Pair 전체 학습에서 파라미터 업데이트 및 체크포인트 재로드가 정상 완료됐다. 전체 학습 재로드 최대 절대 오차는 0.0이다. In-batch Accuracy는 같은 Batch 내 Positive가 최상위인 비율이며 전체 코퍼스 검색 정확도가 아니다. MNRL은 Triplet 실험과 Loss, Batch Size, 데이터 반복 횟수, Step 수가 다르므로 Loss 함수만의 인과 효과를 비교하는 실험이 아니다.

## 5. 모델별 전체 Corpus 임베딩 및 평가

### 5.1 인덱스 생성

Fine-tuning 이후에는 모델별 임베딩 공간이 달라진다. Base, Random, Hard, MNRL 각각으로 전체 코퍼스를 다시 인코딩했다. 문서 순서와 청크 ID 매핑을 유지하고 384차원 L2 정규화 벡터를 `IndexFlatIP`에 저장했다. 문서 인코딩은 MPS, Batch Size 8로 실행했다. 모델별 128개 청크 테스트 후 전체 인덱스를 구축했다.

| 모델 | 벡터 수 | 인코딩 시간(약, 초) | 인덱스 MB |
|---|---:|---:|---:|
| Base | 111,023 | 3,354.6 | 170.53 |
| Random | 111,023 | 3,371.2 | 170.53 |
| Hard | 111,023 | 3,143.0 | 170.53 |
| MNRL | 111,023 | 3,162.8 | 170.53 |
| 합계 | 444,092 | 13,031.6 | 682.12 |

시간은 각 모델의 마지막 111,000개 진행 로그 기준으로, 전체 저장 및 로딩 시간을 포함한 정확한 총 실행 시간은 아니다. MB는 십진 단위(1 MB = 10^6 bytes)이며 합계는 표시된 반올림 값 기준이다. 모든 인덱스의 저장·재로드 검증 최대 절대 오차는 0.0이었다.

평가 시 체크포인트, 코퍼스, 인덱스 및 청크 행 순서의 SHA-256 메타데이터를 대조한다. 질문은 MPS에서 Batch Size 1로 인코딩하고 FAISS CPU FlatIP로 Top 10을 검색한다.

### 5.2 평가 지표 및 범위

| 지표 | 정의 |
|---|---|
| Hit@K | Top K에 정답 문서 또는 승인된 근거 청크가 하나 이상 존재하는 질문 비율 |
| Recall@K | 질문별 알려진 정답 집합 중 Top K에서 찾은 비율의 평균 |
| MRR@K | Top K 내 첫 정답 순위 역수의 평균 (미검색 0) |
| NDCG@K | 정답 순위에 로그 할인을 적용한 정규화 DCG의 평균 |
| CompleteGroupHit@K | 승인된 근거 그룹 중 하나 이상을 전부 검색한 질문 비율 |

문서 평가는 청크 검색 순위를 그대로 사용하되 같은 참조 문서의 중복 등장에는 한 번만 관련성 점수를 부여한다. 고유 문서 순위로 재정렬한 평가가 아니다. 근거 청크 평가는 승인된 정답 청크의 합집합을 사용하며, 완전한 근거 그룹 검색은 별도 측정한다. 답변 불가능 질문 29개 및 근거가 부분적으로만 확인된 질문 3개는 근거 청크 평가에 포함되지 않는다. 부분 근거 질문 3개는 문서 평가에는 포함된다.

### 5.3 문서 검색 결과 (77개 질문)

| 모델 | Hit@1 | Hit@5 | Recall@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|---:|---:|
| Base | 0.5065 | 0.7403 | 0.7273 | 0.6015 | 0.6259 |
| Random | **0.5714** | **0.7532** | **0.7403** | **0.6523** | **0.6624** |
| Hard | 0.4935 | 0.7273 | 0.7143 | 0.5971 | 0.6168 |
| MNRL | 0.4935 | 0.7143 | 0.7013 | 0.5855 | 0.6029 |

![모델별 문서 검색 지표](images/embedding_document_metrics.png)

### 5.4 정답 근거 청크 검색 결과 (74개 질문)

| 모델 | Hit@1 | Hit@5 | Recall@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|---:|---:|
| Base | 0.4189 | 0.6486 | 0.5687 | 0.5123 | 0.4933 |
| Random | **0.4595** | **0.6757** | **0.5822** | **0.5579** | **0.5179** |
| Hard | 0.4189 | 0.6081 | 0.5282 | 0.5036 | 0.4721 |
| MNRL | 0.4189 | 0.6216 | 0.5327 | 0.5083 | 0.4728 |

![모델별 정답 근거 검색 지표](images/embedding_evidence_metrics.png)

| 모델 | 복수 근거 CompleteGroupHit@5 | CompleteGroupHit@10 | 질문 인코딩 + FAISS p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|
| Base | 0.2083 | 0.2083 | 33.941 | 66.265 |
| Random | 0.2083 | 0.2083 | 16.741 | 28.646 |
| Hard | 0.1667 | 0.2500 | 17.658 | 29.347 |
| MNRL | 0.2083 | 0.2083 | 17.001 | 29.425 |

복수 근거 지표의 분모는 24개 질문이다. Hard의 CompleteGroupHit@10은 6/24, 나머지는 5/24였다. 이는 첫 정답의 순위 지표와 구분된다. 모델별 지연 시간은 순차 실행, MPS 워밍업 및 시스템 상태의 영향을 받으므로 학습 방식이 추론 속도를 개선했다고 해석하지 않는다.

Random은 표시된 문서 및 근거의 5개 주요 지표 모두에서 가장 높았다. Base 대비 MRR@10은 문서 기준 약 8.44%, 근거 기준 약 8.90% 상대 개선됐다. Hard와 MNRL은 해당 지표에서 Base 대비 하락했다. 이는 해당 학습 데이터와 설정에서의 결과이며 학습 방식 전체의 일반적 우열을 나타내지 않는다.

## 6. 질문별 검색 순위 변화

기존 3개 모델의 질문별 상세 결과 `embedding_comparison.json`을 사용해 동일 ID의 MRR@10을 비교했다. MRR이 같으면 유지, 높으면 향상, 낮으면 하락으로 분류했다. 4개 모델의 상세 JSON은 확보되지 않아 MNRL의 질문별 분석은 포함하지 않았다.

| 평가 범위 | 모델 | 향상 | 유지 | 하락 | 평균 MRR 변화 |
|---|---|---:|---:|---:|---:|
| 문서 (77) | Random | 16 | 56 | 5 | +0.05077 |
| 문서 (77) | Hard | 13 | 52 | 12 | -0.00437 |
| 근거 (74) | Random | 13 | 57 | 4 | +0.04561 |
| 근거 (74) | Hard | 11 | 51 | 12 | -0.00868 |

![질문별 MRR 변화](images/embedding_rank_changes.png)

### 6.1 근거 유형별 MRR@10

| 모델 | Single (50) | Multi (24) |
|---|---:|---:|
| Base | 0.5180 | 0.5004 |
| Random | **0.5479** | **0.5788** |
| Hard | 0.5079 | 0.4948 |

### 6.2 정답 근거 최초 검색 순위 사례

| Query ID | Base | Random | Hard |
|---|---:|---:|---:|
| TRAIN_Q498 | 4 | 1 | 3 |
| DEV_Q220 | 3 | 1 | 2 |
| TRAIN_Q592 | 2 | 1 | 1 |
| DEV_Q028 | 1 | 1 | Top 10 밖 |
| TRAIN_Q157 | 1 | 2 | 4 |
| TRAIN_Q006 | Top 10 밖 | 6 | 2 |

Hard는 일부 기존 미검색 질문을 검색했으나 기존 1위 정답을 놓치는 사례도 존재한다. 단순히 질문별 순위만으로 의미적 오류, 과적합 또는 False Negative를 원인으로 확정할 수 없다.

### 6.3 Paired Bootstrap

동일 질문의 MRR@10 차이를 계산하고 질문 단위로 복원추출하여 20,000회 평균 차이를 재표본화했다(NumPy Seed 42, percentile 95% 구간). 독립 질문을 가정한 탐색적 분석이다.

| 평가 범위 | 비교 | 평균 차이 | 95% 구간 |
|---|---|---:|---:|
| 문서 | Random − Base | +0.05077 | +0.00660 ~ +0.09689 |
| 문서 | Hard − Base | -0.00437 | -0.05560 ~ +0.04292 |
| 근거 | Random − Base | +0.04561 | +0.00499 ~ +0.08951 |
| 근거 | Hard − Base | -0.00868 | -0.06021 ~ +0.03902 |

Random의 구간은 0보다 높지만, 같은 Validation을 사용한 모델 선정 및 비교이고 다중 비교 보정이나 학습 Seed 간 변동을 반영하지 않았다. 독립 Test에서의 유의성 또는 재학습 안정성을 보장하지 않는다.

## 7. PCA 및 HNSW 인덱스 최적화

### 7.1 PCA 차원 축소

선정 후보인 Random 모델의 기존 384차원 FlatIP에서 벡터를 복원하여 PCA를 적합했다. BGE 문서 재인코딩은 수행하지 않았다. 전체 111,023개 벡터의 평균과 공분산 행렬을 2,048개 벡터 단위로 누적하고, 공분산의 고유값 분해를 통해 상위 192개 고유벡터를 선택했다. 계산은 float64, 저장된 평균 및 주성분은 float32다. PCA Whiten은 적용하지 않았다.

$$
y=W_{192}(x-\mu),\qquad z=\frac{y}{\|y\|_2}
$$

평균 $\mu$와 주성분 행렬 $W_{192}$를 `.npz`에 저장한다. 문서와 질문에 동일한 PCA 변환 및 L2 재정규화를 적용한다. 기존 Base 모델에 적합한 PCA를 Fine-tuned 모델에 재사용하지 않았다.

| 적합 범위 | 벡터 | Explained Variance Ratio |
|---|---:|---:|
| 소규모 검산 | 512 | 0.970645 |
| 전체 코퍼스 | 111,023 | 0.867985 |

설명 분산 비율은 상위 192개 주성분의 고유값 합을 전체 고유값 합으로 나눈 값이다. 차원은 50% 감소했고 전체 분산의 약 86.80%를 보존했다. 설명 분산 비율은 검색 Recall이나 정확도가 아니다.

### 7.2 인덱스 구조

| 인덱스 | 차원 | 구조 | MB |
|---|---:|---|---:|
| FlatIP 384 | 384 | Exact Search | 170.53 |
| PCA FlatIP 192 | 192 | Exact Search | 85.27 |
| PCA HNSW 192 | 192 | Approximate Search | 115.49 |

![인덱스 파일 크기 비교](images/embedding_index_size.png)

`IndexHNSWFlat`은 벡터를 직접 저장하면서 계층형 탐색 그래프를 사용한다. M=32, efConstruction=80, efSearch=128, Inner Product를 적용했다. PCA FlatIP와 HNSW에는 동일한 PCA 벡터를 동일 순서로 저장했다. HNSW는 그래프 저장 비용 때문에 PCA FlatIP보다 크지만 384차원 FlatIP 대비 약 32.28% 작다. PCA 변환 파일은 별도 약 0.30 MB다. 파일 크기는 실제 Peak RAM이나 GPU 메모리 사용량과 다르다.

인덱스 저장 후 차원·벡터 수·유사도 설정, 표본 벡터 일치 및 검색 결과 유효성을 검증했다. 모든 벡터의 재로드 값이 전수 일치함을 증명한 것은 아니다.

### 7.3 검색 품질 비교

질문을 한 번 인코딩하고 원본 벡터와 PCA 벡터를 각각 사용해 3개 인덱스를 비교했다. 워밍업은 통계에서 제외했다.

**문서 검색 (77개 질문)**

| 인덱스 | Hit@1 | Hit@5 | Recall@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|---:|---:|
| FlatIP 384 | 0.5714 | 0.7532 | 0.7403 | 0.6523 | 0.6624 |
| PCA FlatIP 192 | 0.5584 | 0.7662 | 0.7532 | 0.6456 | 0.6645 |
| PCA HNSW 192 | 0.5584 | 0.7662 | 0.7532 | 0.6456 | 0.6645 |

**정답 근거 청크 검색 (74개 질문)**

| 인덱스 | Hit@1 | Hit@5 | Recall@5 | MRR@10 | NDCG@5 |
|---|---:|---:|---:|---:|---:|
| FlatIP 384 | 0.4595 | 0.6757 | 0.5822 | 0.5579 | 0.5179 |
| PCA FlatIP 192 | 0.4324 | 0.6757 | 0.5732 | 0.5420 | 0.5118 |
| PCA HNSW 192 | 0.4324 | 0.6757 | 0.5732 | 0.5420 | 0.5118 |

복수 근거 CompleteGroupHit@5/10은 세 인덱스 모두 0.2083(5/24)이다. PCA 적용 후 문서 Hit@5 및 Recall@5는 증가했지만, 문서 MRR@10은 약 1.03%, 근거 MRR@10은 약 2.85% 상대 감소했다. HNSW로 전환했을 때 표의 검색 품질 지표에서 추가 하락은 관찰되지 않았다.

### 7.4 ANN Recall

$$
\mathrm{ANNRecall@K}=\frac{|R_{\mathrm{HNSW},K}\cap R_{\mathrm{Flat},K}|}{K}
$$

PCA FlatIP의 Top K 결과 집합을 기준으로 HNSW의 결과 집합이 얼마나 일치하는지 측정한다. 정답 근거 라벨을 사용한 Recall@K와 다른 지표다.

| 지표 | 결과 |
|---|---:|
| ANN Recall@1 | 1.0000 |
| ANN Recall@5 | 0.9974 |
| ANN Recall@10 | 0.9935 |

Top 10 결과 집합의 평균 일치율은 99.35%이며, 전체 순위가 완전히 동일하다는 의미는 아니다.

### 7.5 검색 지연 시간

| 인덱스 | FAISS p50 / p95 (ms) | Retrieval p50 / p95 (ms) | Total p50 / p95 (ms) |
|---|---:|---:|---:|
| FlatIP 384 | 3.219 / 3.740 | 3.219 / 3.740 | 33.853 / 54.169 |
| PCA FlatIP 192 | 1.608 / 1.821 | 1.639 / 1.853 | 32.339 / 52.462 |
| PCA HNSW 192 | 0.322 / 0.718 | 0.355 / 0.748 | 30.928 / 51.197 |

![FAISS 검색 시간 비교](images/embedding_faiss_latency.png)

![전체 검색 지연 시간 비교](images/embedding_total_latency.png)

- FAISS: 인덱스 검색 시간
- Retrieval: PCA 변환(해당하는 경우) + FAISS 검색 시간
- Total: 질문 인코딩 + Retrieval 시간

PCA HNSW의 FAISS p50은 기존 384차원 FlatIP보다 약 10.0배 빠르며, Total p50은 약 8.64% 감소했다. 전체 검색에서 질문 인코딩 비중이 크므로 인덱스 검색 속도의 개선이 그대로 전체 지연 개선으로 이어지지 않는다. 백분위수는 질문별 합계에서 각각 계산하므로 구성 요소의 p50/p95를 더한 값과 일치할 필요는 없다.

## 8. 선정 검색 구성

| 항목 | 설정 |
|---|---|
| Embedding | BGE-small-en-v1.5, Random Negative Triplet Fine-tuning |
| 모델 출력 차원 | 384 |
| 검색 차원 | PCA 192 |
| FAISS | `IndexHNSWFlat`, Inner Product |
| M / efConstruction / efSearch | 32 / 80 / 128 |
| 질문·문서 변환 | 동일 PCA, L2 재정규화 |
| 모델 경로 | `models/bge_matched_triplet/random/` |
| PCA 파일 | `datasets/corpus_bge_random_pca192_transform.npz` |
| 검색 인덱스 | `datasets/corpus_bge_random_pca192_hnsw_m32.index` |

Random 모델을 선정한 이유는 4개 모델의 주요 문서·근거 검색 지표에서 가장 높은 결과를 보였기 때문이다. PCA HNSW는 일부 순위 품질 손실과 파일 크기·검색 시간 감소를 절충한 Validation 기반 선정이다. 384차원 FlatIP는 근거 검색 정확도를 우선하는 비교 기준으로 보존한다. 최종 RAG 서비스의 설정을 변경한 결과는 아니다.

## 9. 실행 및 산출물

명령어는 저장소 루트에서 실행한다. 기존 산출물에 대한 덮어쓰기 방지 검사가 적용되므로 동일 경로로 재실행할 때는 기존 결과를 보존한 상태에서 경로 충돌을 해결해야 한다.

```bash
# 학습 데이터 검증
python -u IBMTechSupport/SearchRanking/scripts/train_embedding.py validate

# Random / Hard Triplet 학습
python -u IBMTechSupport/SearchRanking/scripts/train_embedding.py train --device cpu --epochs 3

# MNRL 학습
python -u IBMTechSupport/SearchRanking/scripts/train_embedding.py mnrl --device cpu --epochs 3

# 모델별 전체 인덱스 구축 (각각 실행)
python -u IBMTechSupport/SearchRanking/scripts/evaluate_baseline.py embedding-index --embedding-model base --device mps
python -u IBMTechSupport/SearchRanking/scripts/evaluate_baseline.py embedding-index --embedding-model random --device mps
python -u IBMTechSupport/SearchRanking/scripts/evaluate_baseline.py embedding-index --embedding-model hard --device mps
python -u IBMTechSupport/SearchRanking/scripts/evaluate_baseline.py embedding-index --embedding-model mnrl --device mps

# 네 모델 검색 평가
python -u IBMTechSupport/SearchRanking/scripts/evaluate_baseline.py embedding-evaluate --device mps

# Random 모델 PCA / HNSW 구축 및 평가
python -u IBMTechSupport/SearchRanking/scripts/evaluate_baseline.py embedding-compress --embedding-model random --device cpu
python -u IBMTechSupport/SearchRanking/scripts/evaluate_baseline.py embedding-compress-evaluate --embedding-model random --device mps
```

| 산출물 (SearchRanking 기준) | 내용 |
|---|---|
| `scripts/train_embedding.py` | 매칭 데이터 검증, Triplet·MNRL 학습, 체크포인트 검증 |
| `scripts/evaluate_baseline.py` | 모델별 인덱스 구축, 검색 평가, PCA/HNSW 구축 및 비교 |
| `models/bge_matched_triplet/{random,hard}/` | Triplet 학습 모델 |
| `models/bge_mnrl/` | MNRL 학습 모델 |
| `datasets/corpus_bge_{base,random,hard,mnrl}_flat384.index` | 모델별 전체 FlatIP 인덱스 |
| `datasets/corpus_bge_random_pca192_transform.npz` | PCA 평균 및 주성분 |
| `datasets/corpus_bge_random_pca192_flat.index` | PCA Exact Search 인덱스 |
| `datasets/corpus_bge_random_pca192_hnsw_m32.index` | PCA ANN 인덱스 |
| `results/embedding_matched_training.json` | Triplet 학습 설정 및 Step/Epoch 결과 |
| `results/embedding_mnrl_training.json` | MNRL 학습 설정 및 Step/Epoch 결과 |
| `results/embedding_index_{base,random,hard,mnrl}.json` | 인덱스 메타데이터 및 해시 |
| `results/embedding_comparison.json` | 기존 세 모델의 비교 및 질문별 상세 결과 |
| `results/embedding_comparison_all.json` | 네 모델의 전체 비교 결과 |
| `results/embedding_compressed_random.json` | PCA/HNSW 구축 결과 및 해시 |
| `results/embedding_compression_comparison_random.json` | 인덱스별 검색·ANN Recall·지연 시간 비교 |

## 10. 해석 범위 및 한계

- 62개 고유 질문으로 수행한 단일 Seed 실험이다. Hard/MNRL의 성능 저하가 과적합, 학습량, 하이퍼파라미터, False Negative 또는 기존 임베딩 표현 변화 중 무엇에 기인하는지는 확인되지 않았다.
- 개발 세트에서 모델 및 인덱스 구성을 선정했다. 독립 Blind Test, Seed 반복 실험, RAG 답변 정확도, 답변 불가능 질문의 거부 품질은 이 실험에서 측정하지 않았다.
- 알려진 참조 문서와 승인된 근거 청크를 기준으로 검색 품질을 측정했다. 미라벨 정답 근거의 존재 가능성이 남아 있다.
- 파일 크기와 지연 시간은 측정됐으나 실제 Peak RAM/VRAM은 측정되지 않았다. 지연 시간은 해당 Mac 환경 및 실행 상태에 종속된다.
- 자료 근거: 학습 및 전체 인덱스 구축·평가 실행 로그, `embedding_comparison.json` 상세 결과, `train_embedding.py` 및 `evaluate_baseline.py` 구현. 질문별 통계와 Bootstrap은 상세 JSON에서 재계산했으며, MNRL 및 PCA/HNSW의 전체 결과 수치는 제공된 실행 로그의 표시 정밀도를 사용했다. 그래프는 해당 수치로 생성했다.
