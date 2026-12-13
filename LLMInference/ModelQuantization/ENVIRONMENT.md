# Model Quantization — Environment

## 1. Hardware

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti |
| VRAM | 12288 MiB |
| GPU Power Limit | 200 W |
| CPU | Intel Core i7-14700 |
| CPU cores / threads | 20 / 28 |
| RAM | 31.77 GiB |
| Driver model | WDDM |

## 2. Software

| Component | Value |
|---|---|
| NVIDIA Driver | 610.88 |
| CUDA UMD Version | 13.3 |
| Python | 3.12.10 |
| Virtual Environment | `.venv` |
| datasets | 5.2.0 |
| Ollama | 0.40.19 |
| Docker CLI | 29.9.3 (build 5457199) |
| Docker Desktop | 4.100.1 (247138) |
| Docker Engine | 29.9.3 (build 70efc0e), linux/amd64 |
| Docker Engine API | 1.56 |
| containerd | 2.4.2 |
| runc | 1.5.3 |

| Docker Context | desktop-linux |
| HumanEval Docker image | `python:3.12-slim` |
| Ollama endpoint | localhost:11434 (`/api/tags` 응답 확인) |

CUDA UMD Version은 드라이버 보고값이며 CUDA Toolkit 설치 버전이 아니다. 이전 RTX 3060 Ti 환경 및 실행 기록은 [Model Evaluation 환경](../ModelEvaluation/ENVIRONMENT.md)을 참조한다.

## 3. Initial GPU Snapshot

| Field | Value |
|---|---|
| Memory Used / Total | 1393 / 12288 MiB |
| GPU Utilization | 0% |
| Power Draw / Limit | 32 / 200 W |
| Temperature | 54 °C |
| Performance State | P8 |
| Fan | 0% |

초기 GPU 상태의 단일 표본이다.

## 4. Model Inventory

세 모델은 GGUF, qwen2, 1.5B, 임베딩 길이 1536이다. 실험 컨텍스트는 4096이다.

| Model tag | Actual precision | Package size (GB) |
|---|---|---:|
| `qwen2.5:1.5b-instruct-fp16` | F16 | 3.094 |
| `qwen2.5:1.5b-instruct-q8_0` | Q8_0 | 1.647 |
| `qwen2.5:1.5b-instruct-q4_K_M` | Q4_K_M | 0.986 |

- `/api/tags`의 size는 모델 패키지 크기이며 순수 가중치 텐서 크기 또는 런타임 VRAM이 아니다. `details.runner`는 ggml로 보고되었으나 실행 시 runner와 적재 상태는 요청 기록에 해당한다.

## 5. Experiment Configuration

### 5.1 Quality evaluation (기존 프로토콜)

| Parameter | MMLU-Pro | HumanEval |
|---|---|---|
| Dataset | TIGER-Lab/MMLU-Pro | openai/openai_humaneval |
| Split | test | test |
| Samples | 70 (14개 분야 × 5) | 20 |
| Sampling Seed | 42 | 42 |
| Temperature | 0 | 0 |
| Generation Seed | 42 | 42 |
| Context Size | 4096 | 4096 |
| Max Output Tokens | 32 | 512 |
| Scoring | 기존 선택지 파서 v2 | 기존 Docker 채점, 5초 제한 |
| Dataset Revision / Sample hash | 기존 FP16 config.json에서 검증 | 기존 FP16 config.json에서 검증 |

기존 기준 실행 디렉터리 (`ModelEvaluation/results/` 기준):

- `mmlu_pro/20261203T141828_945250Z_qwen2.5_1.5b-instruct-fp16/`
- `humaneval/20261203T142656_140781Z_qwen2.5_1.5b-instruct-fp16/`

HumanEval Docker 이미지 식별자는 기준 실행 config 및 [재현성 메타데이터](document_metadata.json)에 기록한다.

### 5.2 Performance evaluation

| Parameter | Value |
|---|---|
| Concurrent Requests | 1 (스크립트 설계) |
| Context Size | 4096 (스크립트 설정) |
| Temperature / Seed | 0 / 42 (스크립트 설정) |
| Actual Prompt / Output tokens | 664 / 256, 모든 본 측정 동일 |
| Warm-up | 라운드별 모델 언로드 후 cold·warm 요청 각 64토큰 예산 (스크립트 설정) |
| Repetitions | 구성당 5회, 총 15회, 순서 교차 |
| GPU sampling interval | 요청값 100 ms (기본값), 실제 간격은 미확인 |
| Power Limit | 200 W |
| Placement | 전량 적재 검사 포함; 요청별 적재 상태는 미확인 |
| Memory scope | 전체 단계 최대 관측 VRAM 5004 MiB 이하, 8 GiB 참고 한도 이내 |

성능 측정 대표값은 정밀도별 5회 중앙값이다. 원본 성능 데이터: `results/performance/20261204T005512_768663Z/`.

### 5.3 Quantization demo

| Parameter | Value |
|---|---|
| Execution | CPU, Python 3.12.10 |
| Input | 합성 FP32 가중치 4096개 |
| Seed | 42 |
| Normal distribution | 평균 0, 표준편차 0.1 |
| Outlier distribution | 동일 입력의 256개 간격 위치를 ±2.0으로 치환 (16개) |
| Block size | 32 (128개 블록) |
| Quantization | 대칭 INT8 ±127, INT4 ±7 |
| Scale | FP16, 블록당 2바이트 |
| Rounding | nearest ties-to-even |
| Packing | INT8 1 byte/value, INT4 2 values/byte |

기본 인자는 실행 스크립트 기준이다. Self-test 및 전체 실험은 정상 종료했다. 합성 입력이며 실제 모델 가중치를 사용하지 않는다.

## 실행 및 재현

프로젝트 루트에서 실행한다.

```powershell
python LLMInference/ModelQuantization/scripts/evaluate_quantization.py --precision all
python LLMInference/ModelQuantization/scripts/benchmark_performance.py --precision all --repeats 5
python LLMInference/ModelQuantization/scripts/quantization_demo.py --self-test
python LLMInference/ModelQuantization/scripts/quantization_demo.py
```

[실험 개요](README.md) · [측정 결과](RESULTS.md)
