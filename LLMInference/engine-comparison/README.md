# LLM 추론 엔진 비교

## 실험 목적

단일 NVIDIA RTX 3080 Ti에서 Qwen2.5-1.5B-Instruct를 FP16으로 구동하여 vLLM, llama.cpp, SGLang의 HTTP 서빙 성능과 접두사 캐시 재사용 효과를 비교한다. 동일한 합성 입력과 출력 토큰 수를 사용하고 서버를 순차 구동하여 GPU 동시 점유를 방지한다.

## 이론 및 구현 원리

| 엔진 | 실행 구조 | 접두사 재사용 방식 |
|---|---|---|
| vLLM | PagedAttention 기반 KV 블록 관리 및 연속 배치 | 동일 접두사의 KV 블록 재사용 |
| llama.cpp | GGUF 모델, CUDA 커널 및 슬롯 기반 배치 | 슬롯에 남은 공통 접두사 KV 재사용 |
| SGLang | 연속 배치, KV 토큰 풀 및 RadixAttention | radix tree를 이용한 접두사 KV 공유 |

Prefill은 입력 토큰의 KV를 생성하고, decode는 이를 참조하여 출력 토큰을 생성한다. 공통 접두사의 KV를 재사용하면 반복 prefill 연산을 줄일 수 있다. 동시 요청을 배치하면 GPU 활용률과 전체 처리량이 증가할 수 있지만 요청별 지연도 증가할 수 있다. 이 실험은 엔진별 실제 구성의 성능 비교이며, 개별 최적화 기법만의 인과 효과를 분리하는 실험은 아니다.

## 실험 설계

- HTTP `/v1/completions` SSE 스트리밍, 로컬 `127.0.0.1`, 동일 클라이언트 측 타이머.
- 토크나이저에서 단일 토큰으로 확인된 영어 단어로 합성 입력 생성, 서버가 반환한 입력 토큰 수까지 검증.
- `temperature=0`, `max_tokens=128`, `ignore_eos=true`, `stream_options.include_usage=true`.
- 성능 비교: 입력 512토큰에서 동시 요청 1/2/4/8/16/32, 동시 요청 1에서 입력 128/512/2048/4096토큰. 중복 조건 제외 9개/엔진, 조건마다 워밍업 1묶음과 본 측정 3묶음. 동시 시작 장벽 사용, 조건 순서 시드 기반 섞기. 캐시 비활성화.
- 캐시 비교: 입력 512/2048/4096토큰, 공통 접두사 384/1920/3968토큰과 서로 다른 128토큰 접미사. 신규 접두사 A 요청 직후 B 요청을 순차 전송한다. 반복별 새 접두사, ON/OFF 동일 입력, 조건별 워밍업 1쌍과 본 측정 5쌍. 동시 요청 1.
- 유효 요청: 오류 없음, `[DONE]` 수신, 비어 있지 않은 텍스트, 입력 토큰 수 일치, 출력 128토큰. 단순 산술 응답 검증과 달리 성능 실험의 유효성은 의미적 답변 품질을 평가하지 않는다.

### 측정 지표

| 지표 | 정의 |
|---|---|
| 첫 텍스트 시간 | 요청 시작부터 비어 있지 않은 첫 SSE 텍스트 도착까지 (TTFT 대용 지표) |
| TPOT 추정값 | (마지막 텍스트 도착 − 첫 텍스트 도착) / (출력 토큰 수 − 1) |
| 전체 지연 | HTTP 요청 시작부터 스트림 처리 종료까지 |
| 전체 처리량 | 묶음 출력 토큰 합 / (최종 종료 시각 − 최초 요청 시작 시각) |
| P50/P95 | 본 측정 요청 또는 묶음의 선형 보간 분위수 |
| VRAM | 약 0.5초 간격 `nvidia-smi` 장치 전체 사용량 중 관측 최대치 |

첫 텍스트 시간과 TPOT는 네트워크·클라이언트 처리 및 SSE 청크 경계의 영향을 포함한다. 실제 GPU 토큰별 실행 시간과 동일하지 않다. VRAM은 백그라운드 점유량을 포함하며 순간 최대치의 하한이다.

## 실행 및 분석

[실험 환경](ENVIRONMENT.md)에 기록된 공용 가상환경, 모델 캐시, llama.cpp 바이너리와 SGLang 전용 환경이 필요하다. 기존 환경을 사용하는 WSL 작업 디렉터리에서 아래 명령을 실행한다. `setup_sglang.py`는 전용 환경이 필요한 경우에만 사용한다. 스크립트는 로컬 인벤토리와 서버 검증 입력을 참조한다. 재실험은 원본 기록과 분리한 복사본에서 수행한다.

```bash
python scripts/inspect_engines.py
python scripts/check_engine_servers.py
python scripts/setup_sglang.py
python scripts/benchmark_engines.py --smoke
python scripts/benchmark_engines.py
python scripts/benchmark_prefix_cache.py --smoke
python scripts/benchmark_prefix_cache.py
```

GPU 없이 원본 집계를 검증하고 그래프를 재생성할 수 있다. 분석 의존성은 `analysis/requirements.txt`에 기록하였다.

```bash
python analysis/analyze.py
```

## 파일 구성

| 경로 | 내용 |
|---|---|
| [ENVIRONMENT.md](ENVIRONMENT.md) | 하드웨어, 소프트웨어, 모델 및 실행 설정 |
| [RESULTS.md](RESULTS.md) | 실측 비교표, 그래프, 분석 및 한계 |
| [constraints.txt](constraints.txt) | 공용 환경의 실제 pip freeze |
| [scripts/](scripts/) | 실제 실행한 원본 Python 코드 |
| [results/](results/) | 원본 환경 인벤토리, 로그, 입력, SSE 이벤트, 개별 요청·집계 CSV |
| [analysis/](analysis/) | 원본 검증, 파생 비교표, 캐시 근거 및 그래프 생성 코드 |
| [images/](images/) | 측정값 기반 PNG 그래프 |
| [SHA256SUMS.txt](SHA256SUMS.txt) | 패키지 파일 무결성 검증용 해시 |

모델 가중치와 가상환경은 포함하지 않는다. TensorRT-LLM 및 LMDeploy는 비교 범위에 포함하지 않았다.
