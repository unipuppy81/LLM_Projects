# 실험 결과: LoRA·QLoRA SFT 및 vLLM Adapter Serving

동일 Qwen2.5-1.5B-Instruct snapshot과 IBM 기술지원 QA를 이용한 실측 결과다. 학습·생성 평가는 Unsloth 및 Transformers + PEFT, API Serving은 vLLM 0.10.2에서 수행했다. 단위는 GPU 메모리 GiB(2³⁰ bytes), 지연 ms 또는 s, 처리량 tokens/s를 사용한다.

## 학습 실험

### 학습 비용 및 체크포인트

| 항목 | BF16 LoRA | NF4 QLoRA |
|---|---:|---:|
| 학습 예제 / Epoch / Step | 548 / 3 / 207 | 548 / 3 / 207 |
| 학습 파라미터 | 18,464,768 | 18,464,768 |
| Base 로딩 시간 (s) | 2.829 | 6.516 |
| Base 로딩 Allocated (GiB) | 2.909 | 1.135 |
| 학습 + 검증 시간 (s) | 229.171 | 230.750 |
| Trainer runtime (s) | 211.147 | 212.568 |
| Trainer samples/s | 7.786 | 7.734 |
| Trainer steps/s | 0.980 | 0.974 |
| 평균 Train Loss | 1.815902 | 1.842034 |
| 학습 + 검증 Peak Allocated (GiB) | 7.133 | 5.386 |
| 학습 + 검증 Peak Reserved (GiB) | 24.027 | 23.455 |
| Adapter 체크포인트 파일 | 약 71 MiB | 약 71 MiB |

Allocated 기준 QLoRA의 Base 로딩 메모리는 61.0%, 학습·검증 Peak는 24.5% 감소했다. 학습 및 검증 총 시간은 약 0.69% 증가하여 이번 실행에서는 학습 속도 차이가 작았다. Peak Reserved는 두 실험 모두 물리 VRAM 12 GiB를 초과했으므로 실제 GPU 상주량으로 해석할 수 없다. WSL 및 할당자 계측의 영향 가능성이 있으나 초과 원인은 검증되지 않았다. 메모리 절감률은 Allocated 값만 이용한다.

![Allocated memory across workloads](figures/allocated_memory.png)

### Validation Loss 및 일반화

| Epoch | Optimizer step | LoRA Eval Loss | QLoRA Eval Loss |
|---:|---:|---:|---:|
| 0 (학습 전) | 0 | 2.674 | 2.728 |
| 1 | 69 | **2.244** | **2.270** |
| 2 | 138 | 2.258 | 2.279 |
| 3 | 207 | 2.379 | 2.405 |

![Validation loss](figures/validation_loss.png)

Epoch 1에서 LoRA는 학습 전 대비 16.1%, QLoRA는 16.8% Loss가 감소했다. 이후 Epoch 3까지 Validation Loss가 각각 6.0%, 5.9% 증가했다. 학습 로그의 Train Loss 감소 흐름과 함께 보면 과적합 징후에 해당한다. 다만 생성 지표의 악화 여부는 별도로 검증해야 한다. 최저 Loss의 Step 69 Adapter와 최종 Step 207 Adapter를 모두 생성 평가에 사용했고, Serving에는 Step 69를 사용했다.

## Closed-book 생성 평가

### 평가 방법 및 원본 검증

모델별 동일 Test 120문항(답변 가능 80, 불가능 40)을 사용했다. 720개 JSONL 응답을 원본 질문, 정답, ID, 답변 가능 여부 및 순서와 대조했다. 모든 모델의 입력 토큰 수 및 데이터 SHA-256이 일치했다. 평가 JSON의 Token F1 평균도 원본 문항별 값에서 재계산하여 일치를 확인했다.

Token F1은 소문자화(casefold)한 문자열을 `\w+|[^\w\s]` 정규식으로 분리한 뒤 토큰 다중집합 교집합 크기 $c$로 계산한다. 문장부호도 토큰으로 유지한다.

$$F_1=\frac{2c}{|P|+|R|}$$

이는 LLM tokenizer의 토큰 정확도가 아니라 lexical overlap이다. Normalized EM은 동일 정규화 토큰 시퀀스의 완전 일치 여부다. 두 지표 모두 답변 가능 80개에 대해 평균한다. 답변 불가능 40개에 대해서는 대소문자 및 앞뒤 공백을 무시한 `INSUFFICIENT_INFORMATION` 완전 일치만 집계했다. 거부 지시가 없는 프롬프트이므로 해당 마커는 실제 거부율의 충분한 지표가 아니다.

### 품질 지표

| 모델 | Token F1 | Normalized EM | 불가능 마커율 | 가능 마커율 | 512 토큰 한도 도달 | 빈 응답 |
| --- | --- | --- | --- | --- | --- | --- |
| Base BF16 | 0.245431 | 0% | 0% | 0% | 12 | 0 |
| Base NF4 | 0.237985 | 0% | 0% | 0% | 13 | 0 |
| LoRA E1 | 0.240672 | 0% | 0% | 0% | 6 | 0 |
| QLoRA E1 | 0.231865 | 0% | 0% | 0% | 6 | 0 |
| LoRA E3 | 0.235910 | 0% | 0% | 0% | 5 | 0 |
| QLoRA E3 | 0.232507 | 0% | 0% | 0% | 4 | 0 |

![Test lexical F1](figures/test_f1.png)

Base BF16의 F1이 0.245431로 가장 높았고, LoRA E1은 0.240672, QLoRA E1은 0.231865였다. 모든 조건에서 EM과 지정 마커 일치율은 0%다. 이 결과만으로 실제 기술 정답률이 0% 또는 답변 거부가 전혀 없었다고 해석할 수 없다.

### 문항별 대응 Bootstrap

동일한 답변 가능 80문항의 F1 차이(후보 - 기준)를 계산하고, 문항 인덱스를 복원 추출하여 20,000회 재표본화했다. NumPy `default_rng(42)`의 percentile 95% 신뢰구간(2.5%, 97.5%)을 사용했다.

| 비교 | F1 변화 (%p) | 95% CI (%p) |
| --- | --- | --- |
| Base BF16 → LoRA E1 | -0.476 | [-3.527, +2.653] |
| Base NF4 → QLoRA E1 | -0.612 | [-3.510, +2.305] |
| LoRA E1 → LoRA E3 | -0.476 | [-2.496, +1.565] |
| QLoRA E1 → QLoRA E3 | +0.064 | [-1.929, +2.078] |

![Paired bootstrap confidence intervals](figures/f1_bootstrap.png)

모든 구간이 0을 포함한다. 이 표본과 재표본화 가정에서는 Fine-tuning의 lexical F1 개선·악화를 통계적으로 뒷받침하지 못한다. 신뢰구간이 0을 포함한다는 사실이 두 모델의 동등성을 입증하는 것은 아니다. 문항이 서로 독립적인 표본이라는 가정 및 기존 Test 재사용의 한계가 있다.

### 생성 비용

| 모델 | 생성 총시간 (s) | 중앙값 (s) | 생성 토큰 합계 | tok/s | 문항당 토큰 |
| --- | --- | --- | --- | --- | --- |
| Base BF16 | 728.03 | 6.364 | 36,845 | 50.61 | 307.0 |
| Base NF4 | 999.88 | 8.559 | 39,768 | 39.77 | 331.4 |
| LoRA E1 | 396.56 | 1.940 | 9,552 | 24.09 | 79.6 |
| QLoRA E1 | 541.59 | 2.368 | 10,087 | 18.62 | 84.1 |
| LoRA E3 | 438.31 | 2.132 | 10,433 | 23.80 | 86.9 |
| QLoRA E3 | 530.18 | 3.115 | 8,968 | 16.92 | 74.7 |

| 모델 | 로딩 시간 (s) | Loaded Allocated (GiB) | Peak Allocated (GiB) | 가능 문항 평균 토큰 | 불가능 문항 평균 토큰 |
| --- | --- | --- | --- | --- | --- |
| Base BF16 | 1.203 | 2.875 | 2.901 | 323.7 | 273.7 |
| Base NF4 | 2.598 | 1.101 | 1.140 | 348.0 | 298.2 |
| LoRA E1 | 2.566 | 2.944 | 2.969 | 72.6 | 93.7 |
| QLoRA E1 | 2.455 | 1.169 | 1.208 | 84.9 | 82.4 |
| LoRA E3 | 2.104 | 2.944 | 2.969 | 78.2 | 104.4 |
| QLoRA E3 | 2.436 | 1.170 | 1.210 | 79.0 | 66.2 |

![Generated tokens per question](figures/generation_length.png)

전체 생성 시간은 3634.55초(약 60.6분)이며 모델 로딩 및 warmup은 제외한다. LoRA E1은 Base BF16 대비 평균 생성 토큰 74.1% 감소, QLoRA E1은 Base NF4 대비 74.6% 감소했다. 두 Adapter 모두 토큰당 생성 처리량은 낮지만 출력 길이가 크게 감소해 전체 응답 시간이 단축됐다. QLoRA E1의 Peak Allocated는 LoRA E1 대비 59.3% 감소했다.

### 기술 응답 사례 분석

원본 생성 응답의 의미와 기준 정답을 직접 비교한 사례다. 전체 720개의 의미 기반 채점은 수행하지 않았으므로 아래 사례에서 전체 정확도·환각률을 추정하지 않는다.

#### DB2 for z/OS Lock Suspension — `FRESH_A0057`

기준 정답의 핵심은 Performance Trace Class 6, 7 및 Lock Suspension/Resume의 IFCID 44, 45다. 예시 명령은 `-START TRACE(PERFM) CLASS(6,7) AUTHID(myauth)`이다. Base와 Adapter의 Transformers 생성 응답 모두 핵심 Trace 설정을 누락했다. 이 질문은 별도의 Serving 기능 검증에도 사용했다.

#### 명령어 정확성 — `FRESH_A0041`

| 기준 정답 | QLoRA E1 실제 생성 |
|---|---|
| `net stop "Clementine Server 10.1"` | `clementine-server -stop` |
| `net start "Clementine Server 10.1"` | `clementine-server -start` |

QLoRA E1의 문항 F1은 0.521739이지만 정답에 명시된 명령어 및 서비스명과 불일치한다. 명령어·버전·설정값의 정확성은 lexical F1만으로 평가할 수 없다.

#### 정보 부족 및 근거 없는 생성 — `FRESH_U0148`

실제 DataPower 설치 로그가 주어지지 않은 상태에서 최초 udev 오류의 정확한 시각을 묻는 질문이다.

| 모델 | 관찰된 생성 응답 |
|---|---|
| Base BF16 | 답변 유보 |
| Base NF4 | 특정 상황·로그에 접근할 수 없다고 설명한 뒤 일반 조언 |
| LoRA E1 | `2016-03-14T15:17:08+00:00` 생성 |
| QLoRA E1 | `2015-03-14T16:47:18+00:00` 생성 |
| LoRA E3 | 관련 없는 시스템 로그 예시 생성 |
| QLoRA E3 | `14:28:57 UTC on 30 April 2016` 생성 |

답변 가능한 예시만 사용한 SFT가 응답 형식을 바꾸고 기존 답변 유보 행동을 약화시켰을 가능성이 있다. 단일 사례로 원인 또는 전체 발생률을 단정할 수 없다. 모델 크기, 학습 데이터 규모, Closed-book 설정도 분리 실험하지 않았다.

## vLLM Adapter Serving

### 실제 API 요청 검증

서버별 `/v1/models`에서 Base 및 Adapter의 모델 ID, Adapter의 parent 관계, 체크포인트 경로를 확인했다. 동일 DB2 질문으로 `/v1/chat/completions` 생성 요청을 보냈다.

| 모델 ID | 입력 토큰 | 출력 토큰 | Finish reason | 기준 정답과 비교 |
|---|---:|---:|---|---|
| `base-bf16` | 44 | 270 | stop | 핵심 Trace 설정 누락 |
| `lora-e1` | 44 | 73 | stop | 핵심 Trace 설정 누락 |
| `base-nf4` | 44 | 397 | stop | 핵심 Trace 설정 누락 |
| `qlora-e1` | 44 | 95 | stop | 핵심 Trace 설정 누락 |

LoRA·QLoRA Adapter 생성 길이는 각각 Base 대비 73.0%, 76.1% 감소했다. 두 서버에서 Base와 Adapter 요청이 정상 처리됐음을 확인했지만 단일 문항으로 품질 개선을 주장할 수 없다.

### 고정 출력 길이 성능 벤치마크

조건별 16개 측정 요청, 128개 출력 토큰 고정, Concurrency 1(C1)·8(C8), Base·Adapter·Mixed 구성이다. Mixed는 Base와 Adapter가 각각 8개 요청이다. 서버마다 96개, 전체 192개 본 측정 요청을 처리했다. 각 조건의 wall time 및 총 생성 토큰 2,048개를 기준으로 처리량을 계산했다.

표의 Adapter는 BF16 서버에서는 LoRA E1, NF4 서버에서는 QLoRA E1을 의미한다. TTFT·TPOT·E2E는 클라이언트 관측 시간이다. TPOT는 스트리밍 chunk 기반 추정값이다.

| Precision | 구성 | Wall (s) | Output tok/s | req/s | TTFT p50 (ms) | TPOT p50 (ms) | E2E p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16 | Base C1 | 16.779 | 122.06 | 0.954 | 16.70 | 7.99 | 1030.84 |
| BF16 | Adapter C1 | 21.274 | 96.27 | 0.752 | 18.94 | 10.15 | 1308.57 |
| BF16 | Mixed C1 | 18.788 | 109.01 | 0.852 | 17.49 | 9.04 | 1165.68 |
| BF16 | Base C8 | 2.499 | 819.52 | 6.403 | 24.17 | 9.60 | 1243.80 |
| BF16 | Adapter C8 | 2.869 | 713.84 | 5.577 | 35.67 | 10.99 | 1429.07 |
| BF16 | Mixed C8 | 2.882 | 710.68 | 5.552 | 32.74 | 11.07 | 1437.66 |
| NF4 | Base C1 | 14.610 | 140.18 | 1.095 | 23.58 | 7.01 | 913.30 |
| NF4 | Adapter C1 | 18.291 | 111.97 | 0.875 | 26.09 | 8.80 | 1145.85 |
| NF4 | Mixed C1 | 16.421 | 124.72 | 0.974 | 24.60 | 8.00 | 1040.90 |
| NF4 | Base C8 | 5.443 | 376.25 | 2.939 | 44.84 | 21.06 | 2715.48 |
| NF4 | Adapter C8 | 5.658 | 361.99 | 2.828 | 51.17 | 21.84 | 2821.50 |
| NF4 | Mixed C8 | 5.678 | 360.72 | 2.818 | 45.71 | 21.96 | 2827.25 |

### 지연시간 P95

| Precision | 구성 | TTFT p95 (ms) | TPOT p95 (ms) | E2E p95 (ms) |
| --- | --- | --- | --- | --- |
| BF16 | Base C1 | 19.21 | 8.84 | 1139.26 |
| BF16 | Adapter C1 | 21.47 | 11.35 | 1461.37 |
| BF16 | Mixed C1 | 19.60 | 10.35 | 1333.54 |
| BF16 | Base C8 | 37.78 | 9.70 | 1270.28 |
| BF16 | Adapter C8 | 36.45 | 11.04 | 1438.18 |
| BF16 | Mixed C8 | 34.90 | 11.11 | 1443.88 |
| NF4 | Base C1 | 25.76 | 7.28 | 949.72 |
| NF4 | Adapter C1 | 28.87 | 8.86 | 1151.13 |
| NF4 | Mixed C1 | 27.20 | 8.99 | 1169.03 |
| NF4 | Base C8 | 48.80 | 21.10 | 2728.21 |
| NF4 | Adapter C8 | 55.44 | 21.90 | 2836.41 |
| NF4 | Mixed C8 | 53.67 | 22.03 | 2852.32 |

P95는 nearest-rank 방식이다. 각 조건의 요청 수가 16개이므로 `ceil(0.95×16)=16`번째, 즉 관측 최대값과 같다. 장시간 부하의 tail latency 분포를 충분히 추정할 수 있는 표본 크기는 아니다.

![Serving throughput](figures/serving_throughput.png)

![Serving median E2E latency](figures/serving_latency.png)

### Precision별 처리량 변화

| 구성 | NF4 vs BF16 C1 | NF4 vs BF16 C8 | BF16 C8/C1 | NF4 C8/C1 |
| --- | --- | --- | --- | --- |
| Base | +14.8% | -54.1% | 6.71× | 2.68× |
| Adapter | +16.3% | -49.3% | 7.42× | 3.23× |
| Mixed | +14.4% | -49.2% | 6.52× | 2.89× |

NF4는 C1에서 BF16 대비 약 14~16% 높은 처리량을 보였지만 C8에서는 약 49~54% 낮았다. BF16은 C1→C8 처리량 증가가 6.52~7.42배였고, NF4는 2.68~3.23배였다. NF4의 가중치 메모리 대역폭 절감은 단일 요청에서 이점을 줄 수 있지만, 배치 증가 시 역양자화 및 커널 효율 차이가 병목으로 작용할 가능성이 있다. 이 가설은 Kernel Profiling으로 분리 검증하지 않았다. NF4 초기화 로그에는 BitsAndBytes 최적화가 제한적이라는 경고가 존재한다.

### Adapter 적용 오버헤드

동일 Precision 내 Base-only 대비 Adapter-only 상대 변화율이다. Base-only는 이미 LoRA 기능을 활성화한 서버에서 측정했으므로 LoRA 기능 자체를 비활성화한 엔진과의 차이를 나타내지 않는다.

| 지표 | LoRA C1 | QLoRA C1 | LoRA C8 | QLoRA C8 |
| --- | --- | --- | --- | --- |
| TTFT p50 | +13.4% | +10.6% | +47.6% | +14.1% |
| TPOT p50 | +27.1% | +25.7% | +14.5% | +3.7% |
| E2E p50 | +26.9% | +25.5% | +14.9% | +3.9% |
| Output throughput | -21.1% | -20.1% | -12.9% | -3.8% |

Adapter 연산은 두 Precision 모두 처리량 감소 및 지연 증가를 발생시켰다. C8에서 QLoRA의 상대 손실률이 작지만 절대 Throughput은 LoRA가 약 1.97배 높았다. Mixed 요청도 정상 처리됐으며 C8에서 각각 BF16 710.68 tok/s, NF4 360.72 tok/s를 기록했다.

## GPU 메모리 및 KV Cache

### 전체 GPU 사용량 (nvidia-smi)

| 상태 | 사용량 (MiB) | 잔여 (MiB) | 사용률 |
|---|---:|---:|---:|
| BF16 서버 종료 후 | 1,643 | 10,645 | 13.4% |
| BF16 + LoRA 서버 | 10,510 | 1,778 | 85.5% |
| NF4 + QLoRA 서버 | 10,772 | 1,516 | 87.7% |

NF4 서버의 전체 VRAM 사용량은 BF16 서버보다 262 MiB 높다. `nvidia-smi`의 값은 Windows/WSL 및 서버가 사용하는 전체 GPU 메모리 스냅샷이며 PyTorch allocated peak나 모델 가중치 크기와 동일한 지표가 아니다. 서버 종료 전후 8,867 MiB 차이는 전체 GPU 측정 차이로서 서버 단독 정확한 비용을 나타내지는 않는다.

### NF4 서버 초기화 메모리 구성

| 구성 | 로그 값 (GiB) |
|---|---:|
| Model loading | 1.1879 |
| Weight (반올림) | 1.19 |
| Peak activation | 1.39 |
| Non-torch memory | 0.02 |
| Available KV Cache memory | 5.20 |
| CUDA Graph capture | 0.89 |
| Weight + activation + non-torch + KV Cache + graph (반올림 합계) | 8.69 |

![NF4 server memory accounting](figures/nf4_memory.png)

Model loading과 Weight는 같은 가중치 메모리의 서로 다른 정밀도 표기이며 중복 합산하지 않는다. Peak activation은 프로파일링 최대값이므로 위 합계는 동시점 실측 상주량이 아니다. 로그상 GPU memory utilization 0.65에 따른 목표는 7.8 GiB이며, 가중치·activation·non-torch·KV Cache의 반올림 합계가 7.80 GiB다. CUDA Graph 메모리 0.89 GiB가 추가로 기록되었다. `gpu-memory-utilization`은 전체 GPU 사용량의 하드 리밋이 아니다.

### NF4 KV Cache 수용량

| 항목 | 실제 초기화 로그 / 파생값 |
|---|---:|
| KV Cache bytes | 5,584,945,152 |
| KV Cache (GiB) | 5.20 |
| GPU cache blocks | 12,174 |
| GPU cache tokens | 194,784 |
| Block size (tokens, 파생) | 16 |
| Max sequence length | 2,048 |
| Max concurrency (cache capacity 기준) | 95.11× |

Block size = 194,784 / 12,174 = 16 tokens. KV Cache 용량 / 최대 시퀀스 길이 = 194,784 / 2,048 = 95.109375이다. 이 수치는 캐시 기반 이론적 수용량이며 실제 95개 동시 요청의 성능이나 안정성이 검증됐다는 의미는 아니다.

로그는 현재 KV Cache 5,584,945,152 bytes에 대해 목표 메모리 내 조정값으로 `--kv-cache-memory=4467163136`을 제시했다. 이 설정 변경은 실행하지 않았다. 현재 비교는 두 서버 모두 utilization 0.65 설정에 대한 결과다. BF16 상세 초기화 로그가 없어 Precision별 실제 KV Cache 용량 차이와 전체 VRAM 262 MiB 차이의 원인을 확정할 수 없다.

### NF4 초기화 시간 및 최적화 경로

| 항목 | 관찰값 |
|---|---:|
| Model loading | 2.332418 s |
| torch.compile | 24.49 s |
| CUDA Graph capture | 8 s |
| Engine init (profile, cache, warmup) | 33.98 s |
| 벤치마크 로그에서 관측된 최대 Running requests | 8 |
| 관측 로그의 최대 GPU KV Cache usage | 0.6% |
| 마지막 Prefix Cache hit rate | 66.0% |

Engine init에는 compile·graph capture 작업이 포함되어 단순 합산할 수 없다. KV Cache 사용률 0.6%는 주기적 로그에서 확인한 값이며 실제 순간 최대값을 의미하지 않는다. Prefix Cache hit rate 66.0%는 서버 누적 로그의 마지막 값으로, 각 조건별 cache hit rate는 분리하지 않았다.

V1 Engine, Flash Attention, PunicaWrapperGPU, Chunked Prefill, Prefix Caching, CUDA Graph 및 torch.compile 사용을 확인했다. FlashInfer는 설치되지 않아 top-k/top-p sampling의 PyTorch-native fallback이 기록됐다. `pin_memory=False` (WSL), BitsAndBytes 최적화 경고, 모델 generation config 기본값 적용도 기록되어 있다.

## 기술적 결론 및 실험 한계

- **학습:** BF16 LoRA와 NF4 QLoRA 모두 동일한 학습 조건에서 완료됐다. QLoRA는 학습 Peak Allocated를 24.5% 줄였고 두 모델의 Validation Loss는 Epoch 1에서 최소였다. 학습 시간 차이는 작았다.
- **생성:** 720개 응답에서 SFT 후 출력 길이가 크게 감소했지만 Token F1 개선은 통계적으로 확인되지 않았다. 전체 기술 정답률 및 환각률은 측정하지 않았으며, 구체적 오류 사례를 통해 lexical F1의 한계를 확인했다.
- **Serving:** 동일 서버의 Base·Adapter 요청 및 혼합 처리에 성공했다. NF4는 C1에서 처리량이 높았지만 C8에서는 BF16보다 약 절반 수준이었다. 양자화의 메모리 효율과 배치 처리 효율은 독립적으로 측정할 필요가 있다.
- **메모리:** QLoRA E1의 Transformers Peak Allocated는 LoRA E1 대비 59.3% 감소했다. vLLM은 가중치 외에 KV Cache와 CUDA Graph 메모리를 확보하므로 전체 GPU 사용량이 모델 가중치 감소만큼 줄어들지 않는다. BF16 상세 로그 부재로 KV Cache 차이는 확인하지 못했다.

학습·평가에 사용한 데이터는 영어이며 한국어 SFT 성능은 측정 대상이 아니다. Test 재사용 및 의미적 중복 미검증, 답변 불가능 학습 예시 부재, 단일 GPU·모델·버전, 벤치마크 조건당 1회 실행, 16개 요청의 제한된 P95 표본, Prefix Cache 미통제 및 GPU Kernel Profiling 부재가 결과의 적용 범위를 제한한다. 학습과 Serving의 BitsAndBytes 버전 및 CUDA 빌드도 서로 다르다.

## 측정 근거

- `train_sft_v2.py`: 학습 조건·quantization assertion·checkpoint 정책·메모리 계측 방식. 학습 수치는 기록된 실행 로그의 요약값이며 원본 `loss_history.json`, `metrics.json`은 이 문서 작성에 별도로 제공되지 않았다.
- `sft_evaluation.zip`: 6개 모델의 `predictions.jsonl`, `experiment.json`, `metrics.json`, `comparison.json` 및 원본 Test JSON. 원본 720개 문항별 결과를 검증하고 Bootstrap을 재계산했다.
- `evaluate_sft.py`: F1, EM, 지정 마커, 생성 토큰 및 GPU allocated 측정 방식.
- `benchmark_lora_serving.py`: 고정 128-token 출력, warmup, SSE 타이밍 및 P95 집계 방식. NF4 실행은 모델 ID와 출력 경로만 변경했다. Serving 표는 BF16·NF4의 실제 터미널 집계값을 전사했으며 요청별 원본 JSON은 제공되지 않았다.
- NF4 서버 초기화 및 요청 로그: 가중치, KV Cache, CUDA Graph, 최대 수용량, 캐싱 및 최적화 기능의 직접 기록. BF16 상세 초기화 로그는 제공되지 않았다.

## Base·Adapter 범용 품질 평가

고정 MMLU-Pro 70문항 및 HumanEval 20문항을 모델별로 적용한 540건의 원본을 검산했다. 문항 ID·입력·정답·순서 및 평가 설정·Docker 이미지·채점 코드 해시가 일치했다. Runner 오류는 없었다. HumanEval은 저장된 테스트 판정 기록을 사용했으며 재실행하지 않았다.

| 모델 | MMLU-Pro | HumanEval | MMLU 파싱 실패 / 길이 제한 | HE 파싱 실패 / 길이 제한 |
|---|---:|---:|---:|---:|
| Base BF16 | 19/70 (27.14%) | 10/20 (50%) | 0 / 0 | 0 / 0 |
| LoRA E1 | 17/70 (24.29%) | 7/20 (35%) | 0 / 0 | 0 / 1 |
| LoRA E3 | 14/70 (20.00%) | 7/20 (35%) | 0 / 0 | 0 / 0 |
| Base NF4 | 12/70 (17.14%) | 11/20 (55%) | 13 / 9 | 1 / 1 |
| QLoRA E1 | 14/70 (20.00%) | 9/20 (45%) | 2 / 1 | 0 / 2 |
| QLoRA E3 | 16/70 (22.86%) | 7/20 (35%) | 4 / 3 | 0 / 3 |

![General quality](figures/common_quality_peft.png)

### 동일 정밀도 Base 대비 문항별 변화

| 비교 | MMLU 개선 / 악화 | MMLU 변화 (%p) | HE 개선 / 악화 | HE 변화 (%p) |
|---|---:|---:|---:|---:|
| BF16 → LoRA E1 | 5 / 7 | -2.86 | 1 / 4 | -15 |
| BF16 → LoRA E3 | 5 / 10 | -7.14 | 1 / 4 | -15 |
| NF4 → QLoRA E1 | 8 / 6 | +2.86 | 1 / 3 | -10 |
| NF4 → QLoRA E3 | 10 / 6 | +5.71 | 0 / 4 | -20 |

개선은 기존 오답이 정답으로, 악화는 기존 정답이 오답으로 전환된 문항 수다. 4단계 FP16과 Base BF16은 90문항의 정오답 여부가 모두 동일했다(원문 응답까지 동일하다는 의미는 아님). BF16 LoRA의 MMLU-Pro는 E1→E3에서 하락했고, NF4 QLoRA의 MMLU-Pro는 상승했다. HumanEval은 LoRA에서 35%로 유지되고 QLoRA에서 45→35%로 하락했다.

![MMLU-Pro output format](figures/common_quality_format.png)

Base NF4의 파싱 실패 13건은 QLoRA E1에서 2건, E3에서 4건으로 감소했다. 출력 길이 제한 도달도 9건에서 1건 및 3건으로 감소했다. 두 종류의 실패는 중복될 수 있다. QLoRA MMLU 점수 개선에는 형식 준수의 변화가 기여했을 수 있으며 지식·추론 자체의 개선을 분리 검증하지 않았다.

### 가변 출력 추론 지표

| 모델 | Task | TTFT p50/p95 (ms) | TPOT p50/p95 (ms) | E2E p50/p95 (ms) | 평균 E2E (ms) | 평균 출력 tokens |
|---|---|---:|---:|---:|---:|---:|
| base-bf16 | mmlu_pro | 29.99 / 122.64 | 6.00 / 21.07 | 77.28 / 289.53 | 110.72 | 6.60 |
| base-bf16 | humaneval | 26.43 / 88.95 | 7.67 / 10.63 | 580.52 / 1948.74 | 783.48 | 92.50 |
| lora-e1 | mmlu_pro | 41.11 / 163.81 | 0.00 / 0.00 | 51.74 / 253.58 | 91.31 | 2.29 |
| lora-e1 | humaneval | 52.83 / 115.68 | 9.71 / 10.84 | 1197.94 / 2817.25 | 1347.59 | 129.40 |
| lora-e3 | mmlu_pro | 41.18 / 146.45 | 0.00 / 0.00 | 51.75 / 179.26 | 84.80 | 2.00 |
| lora-e3 | humaneval | 48.39 / 106.84 | 9.63 / 10.83 | 1208.89 / 2412.57 | 1148.27 | 109.65 |
| base-nf4 | mmlu_pro | 47.64 / 169.81 | 6.08 / 14.85 | 145.27 / 298.98 | 167.44 | 14.10 |
| base-nf4 | humaneval | 49.46 / 146.17 | 6.49 / 7.45 | 924.46 / 1810.16 | 1030.90 | 141.50 |
| qlora-e1 | mmlu_pro | 77.68 / 205.08 | 0.00 / 8.15 | 94.35 / 282.65 | 132.59 | 3.70 |
| qlora-e1 | humaneval | 79.32 / 146.59 | 8.35 / 9.23 | 1058.25 / 4390.04 | 1326.25 | 143.95 |
| qlora-e3 | mmlu_pro | 66.27 / 193.88 | 0.00 / 8.64 | 85.72 / 331.21 | 128.63 | 4.40 |
| qlora-e3 | humaneval | 72.56 / 177.31 | 8.42 / 9.23 | 1187.97 / 4595.00 | 1593.80 | 174.00 |

짧은 출력의 TPOT 0은 SSE chunk 기반 측정 한계다. 출력 길이와 캐시 상태가 조건마다 달라 위 수치를 기존 고정 출력 성능 비교와 직접 합치지 않는다. 평가 종료 시 전체 VRAM 스냅샷은 BF16 9,926 MiB, NF4 9,819 MiB였으며 최대 사용량이나 모델 전용 사용량이 아니다.

### 기존 도메인 평가와의 종합 해석

IBMTechSupport Test의 lexical F1은 Base BF16 0.245431, LoRA E1 0.240672, E3 0.235910, Base NF4 0.237985, QLoRA E1 0.231865, E3 0.232507이었다. 기존 대응 Bootstrap에서 유의한 F1 개선은 확인되지 않았다. 이번 공통 평가에서도 모든 Adapter의 HumanEval 점수가 각 Base보다 낮았다. 따라서 이 데이터·모델·학습 조건에서 도메인 정확도 개선과 범용 능력 보존을 동시에 입증하지 못했다. 소규모 고정 표본, 단회 생성, 채점 방식과 학습 데이터의 특성을 고려하면 catastrophic forgetting이나 통계적 유의성을 확정하지 않는다.

원본: [범용 평가 결과](../model-routing/results/supplemental_quality/stage7/), 재현 설정은 [ENVIRONMENT.md](ENVIRONMENT.md).
