# Hard Negative Mining 및 비교 학습 데이터 구축

## 1. Hard Negative

Hard Negative는 검색 모델이 질문과 관련성이 높다고 판단하지만 실제로는 해당 질문의 정답 근거가 아닌 청크다. Random Negative는 코퍼스에서 무작위로 선택한 비관련 청크이며, Hard Negative는 검색 상위 후보에서 선택한다. 두 유형을 비교하기 위해 동일한 Anchor(질문)와 Positive(정답 근거 청크)에 서로 다른 Negative를 대응시켰다.

## 2. 후보 검색 (Candidate Mining)

| 항목 | 설정 |
|---|---|
| 입력 | `datasets/clean/train_positive_pairs.jsonl`, `train_evidence.jsonl` |
| 검색 코퍼스 | 111,023개 청크 |
| Sparse Retrieval | BM25, Top 50 |
| Dense Retrieval | `BAAI/bge-small-en-v1.5`, Top 50 |
| 임베딩 | 384차원 → PCA 192차원, L2 정규화 |
| FAISS | HNSW, M=32, efSearch=128, Inner Product |
| 실행 환경 | MacBook Air M2, Python 3.12 (`.venvmac`), CPU |
| Mining CPU Threads / Query Batch Size | 1 / 1 |
| 학습 질문 | 340개 (정제된 단일 근거 질문 341개 중 `TRAIN_Q049` 제외) |

BM25와 Dense 검색을 각각 수행하고 동일한 `(query_id, chunk_id)` 후보를 통합한다. 각 검색 채널의 순위와 원본 점수는 별도로 보존한다. Validation 질문은 Mining 입력에서 제외하지만, 검색 인덱스는 전체 코퍼스를 유지한다.

코퍼스와 BM25 저장 원문의 ID·파일명·텍스트 및 행 순서를 대조하고, Positive 매핑 및 기준선의 코퍼스·HNSW SHA-256을 확인한다. 초기 일괄 인코딩 실행에서 장시간 반환되지 않는 현상이 있었으며, CPU 스레드와 배치 크기를 1로 제한한 후 정상 완료됐다. 정확한 정지 원인은 확인되지 않았다.

| 측정 항목 | 테스트 (10개 질문) | 전체 (340개 질문) |
|---|---:|---:|
| BM25 후보 | 500 | 17,000 |
| Dense 후보 | 500 | 17,000 |
| 두 채널 공통 후보 | 132 | 5,341 |
| 통합 후보 | 868 | 28,659 |
| Positive Hit 질문 | 8 | 257 |
| Positive Hit 비율 | 80.00% | 75.59% |

전체 질문당 통합 후보는 평균 84.29개다. Positive Hit는 두 검색 채널의 합집합에 알려진 Positive 청크가 하나 이상 포함된 질문의 비율이다. 문서 단위 Hit@K나 최종 Reranking 성능과는 다른 지표다.

## 3. 후보 필터링 및 RRF

서로 다른 검색 점수 척도를 직접 합산하지 않고 순위 기반 Weighted Reciprocal Rank Fusion을 적용한다.

$$
\mathrm{RRF}(d)=\sum_{c\in\{\mathrm{BM25},\mathrm{Dense}\}:d\in R_c}\frac{w_c}{k+r_c(d)}
$$

- $k=10$, $w_{\mathrm{BM25}}=0.5$, $w_{\mathrm{Dense}}=1.0$.
- $r_c(d)$는 해당 채널에서 청크의 1부터 시작하는 순위다. 검색되지 않은 채널은 점수를 더하지 않는다.
- RRF 내림차순, 동점은 코퍼스 행 번호 오름차순으로 정렬한다.

정답 근거 ID, 질문 참조 문서, Validation 참조 문서, 정규화된 참조 원문과 동일한 텍스트, 정답 문자열을 포함한 텍스트, 질문 내 중복 텍스트를 제외한다. 각 후보는 최초 제외 사유로 한 번만 집계한다. 동일 문서의 청크에 검토가 집중되지 않도록 문서당 하나의 청크를 선택해 질문별 최대 10개를 의미 검토 대상으로 구성한다.

| 제외 사유 | 후보 수 |
|---|---:|
| 정답 근거 청크 | 260 |
| 질문의 참조 문서 | 314 |
| Validation 참조 문서 | 104 |
| 정답 문자열 포함 | 300 |
| 중복 후보 텍스트 | 206 |
| **합계** | **1,184** |

| 결과 | 수량 |
|---|---:|
| 입력 후보 | 28,659 |
| 유지 후보 | 27,475 |
| 제외율 | 4.13% |
| 후보 확보 질문 | 339 / 340 |
| 의미 검토 후보 | 3,390 |

`TRAIN_Q015`는 필터링 후 후보가 남지 않았다. 유지 후보와 의미 검토 후보는 모두 아직 확정된 Negative가 아니다.

![Hard Negative 후보 선별 결과](images/hard_negative_pipeline.png)

## 4. 의미적 관련성 검증

### 4.1 표본 검토

상위 후보에서 Seed 42로 추출한 30개를 질문·정답·후보 청크 기준으로 LLM 의미 검토했다. 대체 정답 또는 부분 근거를 포함한 후보는 제외하거나 보류했다.

| 승인 | 제외 | 판단 보류 | 합계 |
|---:|---:|---:|---:|
| 23 | 3 | 4 | 30 |

### 4.2 CrossEncoder 자동 선별

`cross-encoder/ms-marco-MiniLM-L6-v2`를 MPS에서 실행했다. Max Length 512, Batch Size 8이며 활성화 함수 없이 원시 Logit을 사용했다. Positive가 여러 개일 때 가장 낮은 Positive 점수를 기준으로 삼았다.

$$
s_p=\min_{p\in P(q)} f(q,p),\qquad s_n=f(q,n),\qquad \Delta=s_p-s_n
$$

초기 자동 통과 조건은 $s_p>0$, $s_n\leq0$, $\Delta\geq3$이다. 질문과 정답에 등장하는 CVE, 지정된 APAR 접두사, 명시적 SQLCODE와 후보의 식별자가 겹치거나 질문·정답 불일치 보류 대상이면 위험 후보로 처리한다. 기존 제외·보류 판정은 유지한다.

| 초기 자동 선별 상태 | 수량 |
|---|---:|
| Risk Holdout | 2,916 |
| Screened Pending | 464 |
| Review Approved (자동 통과 포함) | 3 |
| Review Rejected | 3 |
| Review Uncertain | 4 |
| **합계** | **3,390** |

기존 승인 23개 중 자동 통과는 3개, 기존 제외 3개 중 자동 통과는 0개였다. 자동 통과 및 기존 승인 상태의 후보를 확보한 질문은 124/339개(36.58%)다. 자동 검사는 신규 승인 라벨을 생성하지 않는다.

### 4.3 점수 분포 및 임계값 비교

저장된 `train_hard_semantic.jsonl` 3,390개 레코드의 점수 분포다.

| 점수 | Q1 (25%) | Median | Q3 (75%) |
|---|---:|---:|---:|
| Positive 최소 Logit | -0.73 | 2.76 | 5.79 |
| Candidate Logit | -0.91 | 1.65 | 3.82 |
| Margin | -1.51 | 0.97 | 3.57 |

다음 표는 저장된 점수에서 Positive Logit 양수, 공통 식별자 없음, 불일치 문항 제외 조건을 고정하고 후보 Logit 상한 및 Margin 하한을 바꾼 오프라인 비교 결과다. 기존 의미 검토 상태를 적용하기 전의 점수 기준 통과 수이며, 질문 커버리지 분모는 검토 대상 339개다.

| Max Candidate Logit | Min Margin | 통과 후보 | 질문 수 | 질문 커버리지 | 기존 승인 통과 (23개 중) |
|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 467 | 124 | 36.58% | 3 |
| 2 | 2 | 790 | 160 | 47.20% | 5 |
| 3 | 1 | 1,072 | 183 | 53.98% | 6 |
| 4 | 1 | 1,198 | 189 | 55.75% | 7 |
| 6 | 1 | 1,379 | 205 | 60.47% | 8 |
| 6 | 0 | 1,640 | 215 | 63.42% | 12 |
| 6 | -2 | 1,981 | 226 | 66.67% | 15 |

![CrossEncoder 임계값과 후보 커버리지](images/semantic_thresholds.png)

초기 기준은 의미 검토에서 승인된 Hard Negative까지 대부분 제외했다. CrossEncoder는 질문과 문서의 관련성을 점수화하므로 높은 관련성이 정답 제공을 보장하지 않는다. 반대로 낮은 점수만 선별하면 어려운 Negative가 줄어들 수 있다.

기존 기준(0, 3)에서 미검토 통과 후보 30개, 완화 기준(2, 2)에서 추가 통과한 후보 30개를 검토했다.

| 표본 | 승인 | 제외 | 판단 보류 | 승인율 |
|---|---:|---:|---:|---:|
| 기존 기준 | 26 | 0 | 4 | 86.67% |
| 완화 기준에서 추가 통과 | 22 | 1 | 7 | 73.33% |

(2, 2)는 추가 검토 후보를 선별하는 실험 기준으로 사용했다. 전체 CrossEncoder 추론을 해당 설정으로 재실행한 결과가 아니며, 코드 기본값도 (0, 3)으로 유지돼 있다. Margin -2는 오프라인 비교에만 포함됐고 CLI에서는 음수 Margin을 허용하지 않는다.

### 4.4 최종 의미 검토 라벨

| 상태 | 후보 수 |
|---|---:|
| Approved | 71 |
| Rejected | 4 |
| Uncertain | 15 |
| Pending | 3,300 |
| **합계** | **3,390** |

총 90개를 LLM으로 의미 검토했다. 71개 승인 후보는 62개 질문에 해당하며 기존 자동 선별 상태와 별개로 관리한다. 미검토 3,300개를 부정 라벨로 확정하지 않는다.

## 5. Matched Hard / Random Triplet

최종 승인 후보만 Hard Negative로 사용한다. 정답 근거 및 Validation 참조 문서 제외 조건을 재검사한다. Random Negative는 동일 Anchor·Positive 쌍에 대응되는 기존 무작위 Triplet에서 선택하되 검색 후보와 정규화 텍스트가 겹치지 않도록 제한한다. Seed 42, Positive당 최대 3개 조건을 적용한다. `TRAIN_Q049`와 `DEV_Q243`는 질문·정답 불일치 가능성으로 제외했다.

| 항목 | Hard | Random |
|---|---:|---:|
| 질문 수 | 62 | 62 |
| Positive 쌍 | 62 | 62 |
| Triplet | 71 | 71 |
| 의미 검토 승인 | 71 | 71 |
| 매칭 실패 | 0 | 0 |

각 비교 쌍의 `match_id`, `query_id`, `anchor`, `answer`, `positive_chunk_id`, `positive`가 동일하도록 검사하며 Negative만 다르게 구성한다. Random 71개를 별도 의미 검토해 모두 승인했다. 승인 파일에서 `match_id` 71개가 고유함을 확인했다.

대표 필드: `match_id`, `anchor`, `positive`, `negative`, `positive_chunk_id`, `negative_chunk_id`, `negative_type`, `negative_review_status`. Hard에는 RRF 순위 및 CrossEncoder 점수도 저장한다.

## 6. 실행 및 산출물

`SearchRanking/scripts/negative_sampling.py`의 `--mode`로 실행 기능을 구분한다. 프로젝트 루트 기준 명령어다.

```bash
python -u IBMTechSupport/SearchRanking/scripts/negative_sampling.py --mode hard-candidates --split train
python -u IBMTechSupport/SearchRanking/scripts/negative_sampling.py --mode hard-filter --split train --audit-size 30
python -u IBMTechSupport/SearchRanking/scripts/negative_sampling.py --mode hard-semantic --split train --audit-size 30
python -u IBMTechSupport/SearchRanking/scripts/negative_sampling.py --mode hard-triplets --split train
```

`hard-semantic` 실행에는 표본 의미 검토가 반영된 `train_hard_review_partial.jsonl`, `hard-triplets` 실행에는 `train_hard_semantic_reviewed.jsonl`이 필요하다. 이 검토 파일들은 모델 점수만으로 자동 생성되지 않는다.

모든 아래 파일은 `datasets/clean/` 기준이다.

| 파일 | 내용 |
|---|---|
| `train_hard_candidates.jsonl` | BM25/Dense 통합 후보 |
| `train_hard_filtered.jsonl` | 1차 필터링 후 질문별 후보 |
| `train_hard_review.jsonl` | 질문별 상위 검토 후보 |
| `train_hard_filter_audit.jsonl` | 초기 표본 30개 |
| `train_hard_filter_audit_reviewed.jsonl` | 초기 표본 판정 |
| `train_hard_review_partial.jsonl` | 초기 표본 판정 반영 |
| `train_hard_semantic.jsonl` | CrossEncoder 점수 및 자동 선별 상태 |
| `train_hard_semantic_audit.jsonl` | 자동 선별 통과 표본 |
| `train_hard_threshold_reviewed.jsonl` | 임계값 비교 표본 60개 판정 |
| `train_hard_semantic_reviewed.jsonl` | 누적 의미 검토 라벨 |
| `train_hard_triplets.jsonl` | 승인된 Hard Triplet 71개 |
| `train_random_matched_triplets.jsonl` | 대응 Random Triplet 71개 (생성 시 pending) |
| `train_random_matched_review.jsonl` | Random 검토 입력 |
| `train_random_matched_reviewed.jsonl` | 최종 승인된 Random Triplet 71개 |

비교 학습에는 Hard Triplet 파일과 최종 검토가 반영된 Random `reviewed` 파일을 사용한다.

## 7. 결과 해석

- 자동 필터링과 CrossEncoder 점수는 False Negative 위험을 줄이기 위한 선별 수단이다. 의미적 정답 여부의 완전한 판정이나 전문가 검증을 대체하지 않는다.
- 71개 비교 Triplet은 340개 Mining 질문 중 62개(18.24%)만 포함하므로 학습 데이터 규모와 대표성에 한계가 있다. 소규모 통제 실험용이며 전체 후보 품질을 나타내지 않는다.
- 후보 수, 필터링 통과율, 검토 승인율은 검색·랭킹 모델의 성능 개선율이 아니다. 이 실험에서는 모델 학습을 수행하지 않았다.
- 기존 Validation은 완전히 독립적인 최종 Test 데이터로 간주할 수 없다.

수치는 실제 로컬 실행 출력, 저장된 CrossEncoder 점수 파일, 의미 검토 JSONL 및 `negative_sampling.py`의 구현을 기준으로 정리했다. 전체 원본 코퍼스 및 인덱스를 이 문서 작성 시 재실행한 것은 아니다.
