# CrossEncoder 학습 및 재정렬 평가

## 1. 실험 목적

기존 `cross-encoder/ms-marco-MiniLM-L6-v2`를 IBM 기술지원 질문과 청크의 관련성 레이블로 Fine-tuning하고, 동일한 Hybrid 검색 후보에서 재정렬 품질 변화를 측정했다. 기존 Embedding Model과 후보 생성 정책은 고정했다.

## 2. 학습 데이터

2~3단계에서 검증한 `datasets/clean/train_hard_triplets.jsonl`과 `train_random_matched_reviewed.jsonl`을 재사용했다. 중복 Positive를 제거하고 질문-청크 Pair에 Positive=1, Negative=0 레이블을 부여했다.

| 항목 | 수량 |
|---|---:|
| 질문 | 62 |
| Positive | 62 |
| Hard Negative | 71 |
| Random Negative | 71 |
| 전체 Pair | 204 |

Match ID, Negative 승인 상태, Validation 중복 검사를 통과했다. 승인된 Negative는 기존 의미 검토 결과를 재사용했으며, 전문 인력의 전수 검증을 의미하지 않는다.

## 3. 모델 및 학습 방법

질문과 문서를 함께 토큰화하여 MiniLM Encoder와 Classification Head에 입력한다. 모델은 Pair별 하나의 Logit을 출력한다. Pointwise BCEWithLogitsLoss를 적용하여 Sigmoid와 BCE를 수치적으로 안정하게 계산하고 전체 모델 파라미터를 업데이트했다.

$$
L=\frac{1}{N}\sum_{i=1}^{N}\left[\max(z_i,0)-y_i z_i+\log(1+e^{-|z_i|})\right]
$$

| 설정 | 값 |
|---|---|
| 실행 환경 | MacBook Air M2, MPS, `.venvmac` |
| 학습 파라미터 | 22,713,601 / 22,713,601 |
| Optimizer | AdamW |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Batch Size / Gradient Accumulation | 2 / 4 |
| Epoch / Seed | 2 / 42 |
| Max Length / Gradient Clipping | 512 / 1.0 |

### 3.1 학습 동작 검증

| 검증 | 결과 |
|---|---|
| Forward Pass | 입력 (3, 512), Logit (3,), 정상 |
| BCE / Backward | 평균 Loss 0.412022, Gradient Tensor 105개, L2 Norm 14.498753 |
| Smoke Test | 4개 질문, 12개 Pair, Optimizer Step 4회 |
| Smoke Test 학습 전/후 Loss | 0.956739 → 0.669415 |
| Smoke 체크포인트 저장·재로드 | 성공, 추론 일치 |

### 3.2 전체 학습

| 항목 | 측정값 |
|---|---:|
| 학습 전 Train-set Eval Loss | 0.510814 |
| Epoch 1 Train Loss | 0.476619 |
| Epoch 2 Train Loss | 0.315998 |
| 학습 후 Train-set Eval Loss | 0.258491 |
| Train-set Eval Loss 상대 감소 | 49.40% |
| Optimizer Step | 52 |
| Epoch 실행 시간 합계 | 30.41초 |
| Classifier Max Weight Change | 0.00035857 |

![CrossEncoder 학습 Loss](images/crossencoder_loss.png)

체크포인트 저장 및 재로드, 추론 결과 일치 검사를 통과했다. Loss 감소는 학습 데이터 적합도를 나타내며 일반화 성능의 개선을 보장하지 않는다.

| 입력 유형 | Pair | 최대 토큰 수 | 잘림 발생 |
|---|---:|---:|---:|
| Positive | 62 | 601 | 3 |
| Hard | 71 | 625 | 4 |
| Random | 71 | 755 | 5 |
| 전체 | 204 | 755 | 12 (5.88%) |

Positive 3개에서 입력 잘림이 관찰됐으나 실제 정답 근거가 제거됐는지는 확인하지 않았다.

## 4. 고정 후보 재정렬 평가

`results/baseline.json`에 저장된 기존 Hybrid Top 10을 그대로 사용했다. 기존 모델과 학습 모델을 동일한 후보에 적용하고, 문서 관련성과 승인 근거 청크 관련성을 분리하여 평가했다. 문서 평가 77개, 근거 청크 평가 74개이며 답변 불가능 질문과 승인 근거가 없는 질문은 해당 평가 범위에서 제외했다. MPS, Max Length 512, Batch Size 8, 워밍업 이후 3회 반복 조건이다. 기존 모델의 순위는 저장된 Baseline과 77/77개 일치했다.

### 4.1 문서 단위 (77개 질문)

| 모델 | Hit@5 | MRR@10 | NDCG@5 | Hit@10 |
|---|---:|---:|---:|---:|
| Hybrid | 0.7792 | 0.6662 | 0.6755 | 0.8961 |
| Base | 0.8442 | 0.6603 | 0.6935 | 0.8961 |
| Fine-tuned | 0.8442 | 0.6403 | 0.6776 | 0.8961 |

### 4.2 근거 청크 단위 (74개 질문)

| 모델 | Hit@5 | MRR@10 | NDCG@5 | Hit@10 |
|---|---:|---:|---:|---:|
| Hybrid | 0.6486 | 0.5585 | 0.4930 | 0.7432 |
| Base | 0.7162 | 0.5639 | 0.5135 | 0.7432 |
| Fine-tuned | 0.7162 | 0.5402 | 0.4990 | 0.7432 |

![고정 후보 재정렬 성능 비교](images/crossencoder_ranking.png)

Fine-tuned는 Base 대비 Hit@5를 유지했지만 MRR@10과 NDCG@5가 모두 감소했다. 동일한 후보 10개를 재정렬하므로 Hit@10은 변경되지 않는다.

### 4.3 재정렬 지연

| 모델 | p50 (ms) | p95 (ms) |
|---|---:|---:|
| Base | 156.38 | 201.16 |
| Fine-tuned | 156.19 | 193.89 |

측정값 차이만으로 Fine-tuning에 따른 속도 향상을 확정할 수 없다. 두 모델의 반복 추론에서 순위 변경은 관찰되지 않았다.

## 5. 대응 질문별 오류 분석

질문별 Fine-tuned − Base 차이를 계산하고 질문 단위 복원추출 10,000회(Seed 42)로 탐색적 percentile Bootstrap 95% 신뢰구간을 계산했다.

| 범위 | 지표 | 개선 | 유지 | 하락 | 평균 차이 | 95% CI |
|---|---|---:|---:|---:|---:|---|
| 문서 | Hit@5 | 0 | 77 | 0 | 0.0000 | [0.0000, 0.0000] |
| 문서 | MRR@10 | 5 | 66 | 6 | -0.0200 | [-0.0472, +0.0023] |
| 문서 | NDCG@5 | 4 | 67 | 6 | -0.0159 | [-0.0362, +0.0007] |
| 근거 | Hit@5 | 0 | 74 | 0 | 0.0000 | [0.0000, 0.0000] |
| 근거 | MRR@10 | 3 | 65 | 6 | -0.0236 | [-0.0514, -0.0011] |
| 근거 | NDCG@5 | 3 | 65 | 6 | -0.0145 | [-0.0324, -0.0000] |

![질문별 순위 지표 변화](images/crossencoder_rank_changes.png)

![대응 Bootstrap 신뢰구간](images/crossencoder_bootstrap.png)

문서 MRR/NDCG 구간은 0을 포함한다. 근거 MRR의 구간은 음수에 위치한다. 근거 NDCG의 상한은 출력 정밀도로 인해 0과의 관계를 확정하지 않았다. 이 구간은 독립 질문을 가정한 탐색적 분석이며 다중 비교 보정이나 독립 Test 결과가 아니다.

77개 질문 중 65개에서 전체 후보 순서가 변경됐다. 문서와 근거 MRR 하락 질문은 `DEV_Q154`, `TRAIN_Q075`, `DEV_Q186`, `TRAIN_Q583`, `TRAIN_Q071`, `DEV_Q147`이다. 개별 후보 텍스트와 Logit을 확인하지 않았으므로 하락의 의미적 원인을 확정하지 않았다.

| 후보 한계 | 질문 수 | 비율 |
|---|---:|---:|
| 참조 문서 Candidate Miss | 8/77 | 10.39% |
| 승인 근거 청크 Candidate Miss | 19/74 | 25.68% |

후보에 알려진 정답이 없다면 재정렬만으로 정답을 복구할 수 없다. 미라벨 후보가 실제 근거일 가능성은 남아 있다.

## 6. 결론 및 한계

- 현재 Validation 기준으로 기존 CrossEncoder를 유지하는 것이 합리적이다. 학습된 체크포인트는 후속 통제 실험용으로 보존한다.
- 제한된 학습 질문 수, 과적합, Pointwise 학습 목적과 Ranking 지표의 차이, 학습·추론 후보 분포 차이, 입력 잘림은 가능한 원인이다. 각각의 인과관계는 별도 실험 없이 확정할 수 없다.
- 이번 비교는 기존 Hybrid 후보에 대한 CrossEncoder 독립 효과(V3에 해당하는 고정 후보 실험)이며, 학습된 Embedding과의 결합 및 RAG End-to-End 품질은 평가하지 않았다.
- Validation은 모델 선택에 사용되는 개발 데이터이며 독립 최종 테스트가 아니다.

## 7. 재현 명령 및 산출물

프로젝트 루트에서 실행한다.

```bash
python -u IBMTechSupport/SearchRanking/scripts/build_reranker_dataset.py
python -u IBMTechSupport/SearchRanking/scripts/train_reranker.py --mode loss
python -u IBMTechSupport/SearchRanking/scripts/train_reranker.py --mode smoke
python -u IBMTechSupport/SearchRanking/scripts/train_reranker.py --mode train
python -u IBMTechSupport/SearchRanking/scripts/evaluate_reranker.py
python -u IBMTechSupport/SearchRanking/scripts/analyze_reranker.py
```

| 산출물 (`SearchRanking/` 기준) | 내용 |
|---|---|
| `datasets/clean/train_reranker_pairs.jsonl` | 학습 Pair |
| `models/smoke/reranker/` | Smoke 체크포인트 |
| `models/reranker_bce/` | 전체 학습 체크포인트 |
| `results/reranker_training.json` | 학습 결과 |
| `results/reranker_comparison.json` | 고정 후보 비교 |
| `results/reranker_error_analysis.json` | 질문별 오류 분석 |

자료 근거: 사용자가 제공한 로컬 실행 로그와 생성 스크립트의 구현. 실제 로컬 결과 JSON은 이 문서 작성 시 제공되지 않았으므로 표시된 정밀도의 수치를 사용했다. 원본 결과 JSON 및 개별 하락 사례의 의미 검토는 포함하지 않았다.

그래프는 제공된 실행 로그의 표시 정밀도 수치로 생성했다. 근거 NDCG@5 신뢰구간 상한은 반올림된 0으로 표시했다.
