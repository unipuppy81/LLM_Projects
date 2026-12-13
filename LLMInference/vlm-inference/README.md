# VLM Inference

Qwen2.5-VL-3B-Instruct의 이미지 처리 비용과 단일 GPU 멀티모달 추론을 분석한다. 이미지 해상도와 장수에 따른 시각 토큰 수, Vision Encoder 및 LLM Prefill/Decode 지연시간, 메모리 사용량, 프롬프트 응답 품질과 vLLM HTTP 서빙 성능을 실측한다.

## 실험 목적 및 이론

### 시각 토큰과 언어 모델 입력

VLM은 이미지의 패치 특징을 언어 모델의 임베딩 공간으로 변환한다. 이 모델은 14×14 공간 패치와 2×2 spatial merge를 사용한다. 입력이 한 프레임의 정사각형 이미지이고 해상도 R이 28의 배수라면 이미지 n장의 최종 시각 토큰 수는 다음과 같다.

$$N_{visual}=n(R/28)^2$$

실제 처리된 `image_grid_thw`와 `image_token_id`의 개수를 모두 검증한다. 텍스트, 이미지 경계 및 대화 템플릿 토큰은 시각 토큰 외에 별도로 추가된다. 동일한 시각 토큰 수라도 전체 프롬프트 길이 및 이미지별 attention 경계가 다를 수 있다.

### 구현 원리

실제 Transformers 4.57.3 설치 소스에서 확인한 동작이다. [소스 원문](results/modeling_qwen2_5_vl.py.txt)과 [클래스 위치 및 해시](results/source_review.json)를 보존한다.

| 구성 요소 | 구현 및 역할 |
|---|---|
| `Qwen2_5_VisionPatchEmbed` (L67–90) | Conv3d로 공간·시간 패치 투영 |
| `Qwen2_5_VisionTransformerPretrainedModel` (L306–464) | Window index 재배열, rotary position embedding, window/full attention 블록 및 merger 실행 |
| `Qwen2_5_VLPatchMerger` (L107–120) | RMSNorm 이후 2×2 패치 그룹을 연결하고 MLP로 언어 모델 차원에 투영 |
| `Qwen2_5_VLModel` (L926–1326) | 이미지 특징 추출 후 이미지 placeholder 위치를 `masked_scatter`로 교체하고 language model 호출 |
| `Qwen2_5_VLTextModel` (L768–923) | 언어 모델 본체, attention과 KV cache 처리 |
| `Qwen2_5_VLForConditionalGeneration` (L1358–1721) | LM head와 생성 인터페이스 |

이미지는 최초 Prefill에서 처리하고, 이후 Decode는 KV cache를 재사용한다. 실제 고정 길이 실험에서 각 요청의 Vision 호출 1회, 언어 모델 호출 16회(첫 Prefill 1회 + Decode 15회)를 검증한다.

## 실험 설계

| 조건 | 이미지 수 | 해상도 | 시각 토큰 | 전체 입력 토큰 (성능 질문) |
|---|---:|---|---:|---:|
| R224_I1 | 1 | 224×224 | 64 | 111 |
| R448_I1 | 1 | 448×448 | 256 | 303 |
| R672_I1 | 1 | 672×672 | 576 | 623 |
| R896_I1 | 1 | 896×896 | 1,024 | 1,071 |
| R448_I2 | 2 | 448×448 | 512 | 561 |
| R448_I4 | 4 | 448×448 | 1,024 | 1,077 |

백색 배경에 상대 크기가 동일한 색상 사각형을 생성한다. 이미지 순서에 따라 red, blue, green, yellow를 사용한다. [입력 PNG](results/benchmark/inputs/)를 품질 재검증, 프로파일링 및 vLLM 요청에 재사용한다. 정답은 영문 단어를 소문자로 정규화한 순서 있는 색상 목록의 완전 일치로 판정한다. 합성 색상 문제이며 일반 VLM 품질 벤치마크가 아니다.

- Transformers: 조건별 2회 워밍업, 10회 측정, Greedy, BF16/SDPA, 16개 생성 토큰 고정, 배치 1.
- 품질 검증: 원래 질문과 이미지 수에 맞춘 질문, 각 조건·질문 3회, 최대 16개 생성 토큰, EOS 허용.
- Nsight Systems: 조건별 2회 워밍업, 3회 수집, 동일 고정 길이 생성과 NVTX 구간.
- vLLM: 단일 동시 요청, 조건별 2회 워밍업과 10회 측정, Greedy, `ignore_eos=True`, 16개 생성 토큰. 품질 요청은 별도로 EOS 허용. Prefix 및 MM processor cache 비활성화, eager 실행.

Transformers와 vLLM 측정 순서는 반복별로 seed 42를 사용해 섞는다.

## 측정 방법

| 지표 | 정의 |
|---|---|
| Preprocess | CPU에서 PIL 이미지와 템플릿으로 입력 텐서를 준비하는 wall time |
| H2D | 입력의 GPU 전송과 동기화 wall time |
| Vision / LLM Prefill | 해당 모듈의 CUDA event 간격; LM head와 모듈 외부 작업 제외 |
| LLM Decode mean | 첫 language forward 제외, 나머지 15회 CUDA event 간격 평균 |
| Transformers TTFT | CPU 전처리 시작부터 첫 생성 토큰의 CPU streamer 도착까지 |
| TPOT | (마지막 토큰 도착 − 첫 토큰 도착) / 15 |
| Transformers Latency | 전처리 시작부터 생성 및 CUDA 동기화 종료까지 |
| vLLM First text | HTTP 요청 시작부터 첫 비어 있지 않은 SSE 텍스트까지 |
| vLLM Latency | HTTP 요청 시작부터 SSE 수신 완료까지; Base64 및 JSON 직렬화는 측정 이전 |
| Output throughput | 생성 토큰 수 / 전체 요청 지연시간(초) |
| Peak Allocated / Reserved | 요청별 PyTorch allocator peak; 장치 전체 사용량 아님 |

CUDA event와 CPU wall time은 측정 범위가 다르므로 단계별 중앙값을 단순 합산해 TTFT를 재구성하지 않는다. NVTX GPU projection은 최초~마지막 관련 GPU 작업의 투영 범위이고 순수 커널 실행 시간 합계가 아니다. SSE 텍스트 청크는 토큰과 일대일 대응하지 않아 vLLM의 토큰 단위 TTFT/TPOT는 측정하지 않는다.

## 주요 결과

시각 토큰 64~1,024개에서 Vision·Prefill 지연 증가를 확인했다. 동시 요청 1의 vLLM HTTP 요청당 출력 처리량 P50은 Transformers 대비 1.369–1.593배였다. 엔진별 전처리 및 측정 경계는 다르다.

## 실행 및 재현

실행 명령과 상세 설정은 [ENVIRONMENT.md](ENVIRONMENT.md)를 참조한다.

## 프로젝트 구성

| 경로 | 내용 |
|---|---|
| [scripts/](scripts/) | 실제 실험에 사용된 Python 스크립트 5개 |
| [results/smoke/](results/smoke/) | 이미지 추론 및 모델 적재 검증 |
| [results/benchmark/](results/benchmark/) | Transformers 원시·요약 데이터, 이미지, 품질 확인 |
| [results/quality_check/](results/quality_check/) | 질문 변형 및 EOS 재현 결과 |
| [results/profile/](results/profile/) | Nsight 원본 리포트, SQLite, 로그, 토큰 이벤트 |
| [results/serving/](results/serving/) | HTTP SSE 이벤트, 응답, 서버 로그 및 요약 |
| [results/derived/](results/derived/) | 검증 결과, 엔진 비교, 커널 분류 및 NVTX 집계 |
| [analysis/analyze.py](analysis/analyze.py) | 원시 데이터 검증 및 그래프 재생성 |
| [images/](images/) | 실측 기반 그래프 |
| [SHA256SUMS.txt](SHA256SUMS.txt) | 패키지 파일 해시(해시 목록 자체 제외) |

## 상세 문서

- [실험 환경](ENVIRONMENT.md)
- [측정 결과](RESULTS.md)
