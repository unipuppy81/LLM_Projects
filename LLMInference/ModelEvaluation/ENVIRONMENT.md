# Model Evaluation — Environment

RTX 3060 Ti 환경의 모델 평가 및 채점 설정이다.

## 1. Hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Ti |
| VRAM | 8192 MiB (8 GiB) |
| CPU | AMD Ryzen 5 5600G with Radeon Graphics |
| CPU cores / threads | 6 / 12 |
| RAM | 31.87 GiB |

## 2. Software

| Component | Version / Configuration |
|---|---|
| OS | Microsoft Windows 11 Pro (10.0.26300) |
| NVIDIA Driver | 621.01 |
| CUDA UMD Version | 13.5 (CUDA Toolkit 설치 버전은 미확인) |
| Driver Model | WDDM |
| Python | 3.12.10 |
| pip | 26.3 (`python -m pip` 기준) |
| datasets | 5.2.0 |
| Virtual Environment | `.venv` |
| Ollama | 0.40.19 |
| Inference Runner | llama.cpp (기준 모델) |
| Docker Desktop | 4.100.1 |
| Docker CLI | 29.9.3, build 5457199 |
| Docker Engine | 29.9.3 |
| Docker API Version | 1.56 |
| Docker Context | desktop-linux |
| Docker Server OS/Arch | linux/amd64 |
| containerd | 2.4.2 |
| runc | 1.5.3 |
| Docker Engine Status | 정상 |

| Ollama API | `http://localhost:11434/api/chat` |

## 3. Model Configuration

| Model tag | Precision | Purpose |
|---|---|---|
| `qwen2.5:1.5b-instruct-fp16` | FP16 (F16 확인) | Baseline |
| `qwen2.5:1.5b-instruct-q4_K_M` | Q4_K_M | Size comparison |
| `qwen2.5:7b-instruct-q4_K_M` | Q4_K_M | Size comparison |
| `qwen2.5:14b-instruct-q4_K_M` | Q4_K_M | Size comparison |

7B Q4_K_M은 GPU 전량 적재, 14B Q4_K_M은 CPU/GPU 혼합 적재를 사용했다.

- 모델별 태그, digest, 실제 quantization 및 CPU/GPU 적재 상태는 실행 시 기록한다.

### Baseline Model Specification

| Parameter | Value |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Model tag | `qwen2.5:1.5b-instruct-fp16` |
| Architecture | qwen2 |
| Parameters | 1.5B |
| Precision | F16 |
| Max Context Length | 32768 |
| Embedding Length | 1536 |
| Runtime Context Length | 4096 |
| Template Source | go_template |
| Model package size | 3.09 GB |
| Loaded Model Size (`ollama ps`) | 3.3 GB |
| Processor | 100% GPU |
| Runner | llama.cpp |
| License | Apache 2.0 |

### GPU Memory Snapshot

- 전체 VRAM: 8192 MiB
- 사용 VRAM: 5460 MiB (66.65%)
- 가용 VRAM: 2732 MiB
- GPU Utilization: 19%
- GPU Temperature: 37°C

위 값은 장치 전체 GPU 메모리의 단일 스냅샷이다.

## 4. Evaluation Configuration

| 항목 | MMLU-Pro | HumanEval |
|---|---|---|
| Dataset | TIGER-Lab/MMLU-Pro | openai/openai_humaneval |
| Split | test | test |
| 전체 문항 | 12,032 | 164 |
| 평가 표본 | 70 (14개 분야 × 5) | 20 |
| Sampling seed | 42 | 42 |
| Temperature / Generation seed | 0 / 42 | 0 / 42 |
| Context size | 4096 | 4096 |
| Max output tokens | 32 | 512 |
| Generations per question | 1 | 1 |
| Metric | Accuracy | pass@1 |
| 채점 | 선택지 일치 | 공식 테스트 통과 |
| 코드 실행 timeout | — | 5초 |

HumanEval은 네트워크 비활성화, 비특권 실행, CPU·메모리·프로세스 수 제한 및 시간 제한을 적용한 Docker 컨테이너에서 채점한다.

## 5. Environment Verification

### Common commands

```bash
nvidia-smi
python --version
ollama --version
docker --version
docker info
ollama list
```

### Windows PowerShell (Windows인 경우)

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version | Format-List
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors | Format-List
Get-CimInstance Win32_ComputerSystem | Select-Object @{Name="RAM_GiB";Expression={[math]::Round($_.TotalPhysicalMemory / 1GB, 2)}} | Format-List
Get-PSDrive -PSProvider FileSystem | Format-Table -AutoSize
python -m pip --version
python -c "import datasets; print(datasets.__version__)"
git rev-parse HEAD
(Invoke-RestMethod http://localhost:11434/api/tags).models | Select-Object name, digest, size | Format-List
docker info --format '{{.ServerVersion}}'
```

### Linux / WSL (해당 환경인 경우)

```bash
uname -a
cat /etc/os-release
lscpu
free -h
df -h .
```

### Baseline model

```bash
ollama pull qwen2.5:1.5b-instruct-fp16
ollama show qwen2.5:1.5b-instruct-fp16
ollama run qwen2.5:1.5b-instruct-fp16
```

모델이 로드된 동안 별도 터미널에서 아래 명령으로 CPU/GPU 적재 상태를 확인한다.

```bash
ollama ps
nvidia-smi
```

`ollama show`의 실제 quantization이 F16인지 확인한다. 실험 기록에는 모델 태그와 `/api/tags`에서 확인한 digest를 남긴다.

## 6. Run Metadata

각 벤치마크 실행 시 모델 정보, 데이터셋, 생성 설정, 채점 정책 및 평가 결과를 기록한다.

### 6.1 MMLU-Pro Baseline Evaluation

#### Run Configuration

| Field | Value |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Model Tag | `qwen2.5:1.5b-instruct-fp16` |
| Precision | FP16 |
| GPU / CPU Placement | 기준 환경에서 100% GPU 확인 |
| Dataset | TIGER-Lab/MMLU-Pro |
| Evaluation Split | test |
| Evaluation Method | Zero-shot Direct Answer |
| Sampling Seed | 42 |
| Categories | 14 |
| Samples per Category | 5 |
| Total Samples | 70 |
| Temperature | 0 |
| Generation Seed | 42 |
| Context Size | 4096 |
| Max Output Tokens | 32 |
| Scoring | 선택지 일치 여부 |
| Run Command | `python LLMInference/ModelEvaluation/scripts/evaluate_mmlu_pro.py` |
| Results Path | `results/mmlu_pro/20261203T141828_945250Z_qwen2.5_1.5b-instruct-fp16/` |

### 6.2 HumanEval Baseline Evaluation

#### Run Configuration

| Field | Value |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Model Tag | `qwen2.5:1.5b-instruct-fp16` |
| Precision | FP16 |
| Dataset | `openai/openai_humaneval` |
| Evaluation Split | test |
| Total Dataset | 164 |
| Evaluation Samples | 20 |
| Sampling Seed | 42 |
| Evaluation Method | Zero-shot Code Generation |
| Temperature | 0 |
| Generation Seed | 42 |
| Context Size | 4096 |
| Max Output Tokens | 512 |
| Generations per Question | 1 |
| Metric | Pass@1 |
| Scoring Protocol | Docker check v1 |
| Docker Image | `python:3.12-slim` |
| CPU Limit | 1 Core |
| Memory Limit | 256 MiB |
| Process Limit | 32 |
| Execution Timeout | 5 seconds |
| Network | Disabled |
| Run Command | `python LLMInference/ModelEvaluation/scripts/evaluate_humaneval.py` |
| Results Path | `results/humaneval/20261203T142656_140781Z_qwen2.5_1.5b-instruct-fp16/` |

#### Evaluator Verification

| Test | Expected | Actual |
|---|---|---|
| Canonical Solution | passed | passed |
| Incorrect Solution | failed | failed |
| Infinite Loop | timeout | timeout |

## 실행 및 재현

프로젝트 루트의 PowerShell에서 `.venv`를 활성화하고 실행한다. Python 3.12.10, datasets 5.2.0, Ollama 0.40.19, Docker Desktop을 기준 환경으로 사용했다. 기존 Python 환경이 없는 경우 `python -m pip install datasets==5.2.0`으로 직접 의존성을 설치할 수 있다. 전체 전이 의존성 버전 고정은 별도 작업이다.

```powershell
# Docker 채점기 확인
python LLMInference/ModelEvaluation/scripts/evaluate_humaneval.py --self-test

# 기존 전체 표본 결과 검산 (재추론하지 않음)
python LLMInference/ModelEvaluation/scripts/compare_results.py

# 통합 Smoke Test (벤치마크별 3문항)
python LLMInference/ModelEvaluation/scripts/evaluate.py --model qwen2.5:7b-instruct-q4_K_M --limit 3

# 전체 표본 통합 평가 (MMLU-Pro 70, HumanEval 20)
python LLMInference/ModelEvaluation/scripts/evaluate.py --model qwen2.5:7b-instruct-q4_K_M

# 특정 벤치마크만 평가
python LLMInference/ModelEvaluation/scripts/evaluate.py --model qwen2.5:7b-instruct-q4_K_M --benchmark mmlu_pro
```

통합 실행기는 기존 FP16 기준 결과의 설정과 표본을 참조한다. 해당 두 실행 디렉터리와 기준 Docker 이미지 ID를 유지해야 한다. 설치 모델 태그를 정확히 지정하고, Ollama 서버 및 HumanEval용 Docker 엔진을 실행한다. `compare_results.py`의 기본 비교 대상은 기존 전체 표본 실행 8개이며 새 실행을 자동 추가하지 않는다. `evaluate.py`는 신규 실행의 기준 조건 비교에 검산 함수를 재사용한다.

## 재현성 메타데이터

[모델·데이터 리비전 및 체크섬](document_metadata.json)

[실험 개요](README.md) · [측정 결과](RESULTS.md)
