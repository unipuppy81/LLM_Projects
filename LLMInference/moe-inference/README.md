# MoE Inference

## 실험 목적

단일 GPU에서 학습된 Sparse Mixture of Experts(MoE)의 토큰 라우팅, Expert 부하 분포, 생성 재현성 및 실행 비용을 측정한다. 전체 모델 추론과 단일 MoE 블록의 Top-K 제어 실험을 분리하여 분석한다. 분산 실행 및 GPU 간 통신은 실험 범위에 포함하지 않는다.

## 이론 및 구현 원리

입력 토큰 벡터 $x$에 대해 Router가 Expert 점수 $s=W_rx$를 계산하고, 상위 $K$개 Expert 집합 $S(x)$를 선택한다. Granite의 선택된 점수에 대한 정규화 가중치는 $g_i=\exp(s_i)/\sum_{j\in S(x)}\exp(s_j)$이며, MoE 출력은 $y=\sum_{i\in S(x)}g_i E_i(x)$이다. Expert FFN은 gate/up projection, 활성화 및 원소별 곱, down projection으로 구성된다.

Granite는 선택된 Expert 인덱스를 정렬하고 토큰을 Expert별로 그룹화한다. Expert별 입력을 분할해 선형 연산을 실행한 후 Routing Weight를 곱하고 `index_add`로 원래 토큰 위치에 합산한다. 토큰당 선택 Expert는 K개지만 요청 전체에서 활성화되는 Expert는 더 많을 수 있다. 본 실험은 모든 Expert 가중치를 GPU에 상주시켰다.

### 설치된 Transformers 소스 비교

| 구현 | Router | Dispatch / Combine |
|---|---|---|
| Mixtral | FP32 Softmax 후 Top-K, 선택 가중치 재정규화 | One-hot mask, 선택 Expert 순회, `index_add_` |
| Qwen3-MoE | FP32 Softmax 후 Top-K, 설정에 따른 재정규화 | One-hot mask, 선택 Expert 순회, `index_add_` |
| DeepSeek-V3 | Sigmoid, 그룹 제한 Top-K, 가중치 정규화 옵션 및 scaling | Expert mask, `index_add_`, shared Expert 출력 추가 |
| Granite-MoE | Top-K logits 선택 후 Softmax 및 입력 dtype 변환 | Expert별 정렬·분할, 가중합 `index_add` |

소스 비교는 설치된 Transformers 4.57.3의 [추출 자료](results/source_review/inventory.json)를 기준으로 한다. 실제 모델 실행은 Granite에 한정한다. 다른 모델의 성능이나 품질은 비교하지 않는다.

### 라우팅 측정

24개 레이어의 Router 출력에 Hook을 부착한다. 실제 dispatch 순열, 토큰 인덱스, Expert별 할당 수, 가중치를 복원한다. Expert ID의 범위와 중복 여부, 순열, 토큰별 가중치 합(절대 허용 오차 0.01), 레이어별 호출을 검증한다. Prefill은 입력 전체를 처리하는 최초 forward이며 Decode는 KV cache를 이용한 후속 단일 토큰 forward이다. 최초 생성 토큰은 Prefill에서 얻으므로 Decode 횟수는 생성 토큰 수보다 하나 작다.

레이어별 할당 횟수 $n_i$에 대해 전체 할당 $A=\sum_i n_i=MK$, 활성 Expert 수 $|\{i:n_i>0\}|$, 균등 부하 $\mu=A/E$, 모집단 변동계수 $CV=\sqrt{\sum_i(n_i-\mu)^2/E}/\mu$, 최대 부하 비율 $\max_i n_i/\mu$를 산출한다. Prefill/Decode 분포 차이는 Expert별 할당 비율의 총변동거리 $TV=\frac12\sum_i|p_i-q_i|$로 측정한다. `ALL` 집계는 입력별 결과를 합친 것이므로 두 집계 수준을 중복 합산하지 않는다.

### 전체 모델 성능 및 재현성

Hook 없이 batch 1, Greedy Decoding, KV cache, 최대 16개 생성 토큰으로 측정한다. 6개 입력 각각 워밍업 3회와 반복 10회를 사용한다. CPU `perf_counter_ns`와 단계별 CUDA 동기화로 TTFT(최초 생성 단계), TPOT(후속 단계 평균), 요청 지연시간, 출력 처리량을 계산한다. 토큰화, 모델 로딩, 워밍업과 문자열 디코딩은 제외한다. 네트워크 또는 서버 요청 TTFT가 아니다. GPU 메모리는 PyTorch allocator의 allocated/reserved 및 증가량이다.

기본 설정과 결정적 알고리즘 설정을 비교한다. `index_add` 등 GPU 연산에서 합산 순서가 달라질 수 있으며 BF16 반올림과 Greedy 선택이 출력 차이로 이어질 수 있다. 본 실험은 결정성 설정 전체의 영향을 비교하며 특정 연산의 단독 인과 효과를 검증하지 않는다.

### Top-K 및 프로파일링

학습된 Granite Layer ID 1(0부터 시작)의 단일 MoE 블록을 사용한다. 동일한 고정 합성 hidden states에 대해 M=1,16,128,512와 K=1,2,4,8,16,32를 교차 비교한다. 직접 구현은 `bincount`로 Expert 크기를 집계하고 Expert별 FFN과 가중 결합을 수행한다. 결정적 모드에서 Router logits와 블록 출력을 비교하고, 성능은 결정적 알고리즘을 비활성화한 상태에서 측정한다. 각 조건은 구현별 워밍업 10회와 반복 30회이며 반복 내 구현 순서를 고정 seed로 섞는다. K 변경은 블록 실험으로 제한되며 모델 품질에 대한 결론을 도출하지 않는다.

Nsight Systems는 M=1,512와 K=1,8,32의 두 구현을 수집한다. NVTX 조건별 10회 호출 구간을 사용하고 CUDA API, GPU 커널, GPU 작업을 구분한다. 커널 실행 시간 합계는 CPU 대기 및 커널 간 공백을 포함하는 벽시계 시간과 다르다.

## 주요 결과

Router의 Expert 할당 43,968건을 분석했다. Prefill 평균 CV는 0.6763, Decode 평균 CV는 0.5601이었다. 직접 구현은 수치 검증을 통과했으나 대부분의 조건에서 Transformers보다 느렸다.

## 실행 및 재현

실행 명령과 상세 설정은 [ENVIRONMENT.md](ENVIRONMENT.md)를 참조한다.

## 자료 구성

- `scripts/`: 실제 실험 스크립트와 라우팅 분석 코드.
- `results/`: 환경, 소스 추출, Router 원시 기록, 요청별·단계별 성능 표본, Top-K 검증 및 측정, Nsight 원본 리포트와 SQLite.
- `results/derived/`: 원시 데이터에서 재산출한 통계와 커널 집계.
- `analysis/`: CPU 기반 검증 및 그래프 재현 코드.
- `images/`: 실측 기반 그래프.
- `constraints.txt`: 원본 가상환경 패키지 목록.
- `SHA256SUMS.txt`: 전달받은 원본 파일의 해시.

## 상세 문서

- [실험 환경](ENVIRONMENT.md)
- [측정 결과](RESULTS.md)
