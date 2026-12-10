# Experimental Environment

## 하드웨어 및 소프트웨어

| 항목 | 실험 환경 |
|---|---|
| 실행 환경 | Windows Subsystem for Linux (WSL), Linux 셸 |
| GPU | NVIDIA GeForce RTX 3080 Ti |
| GPU 아키텍처 | Ampere, Compute Capability 8.6 |
| GPU 메모리 | 12,288 MiB (12 GiB) |
| GPU 드라이버 (`nvidia-smi`) | 610.57.01 (KMD 610.88) |
| 드라이버 표시 CUDA 지원 버전 | 13.3 |
| CUDA Toolkit (`nvcc`) | 12.8.93 |
| Python | 3.10.12 |
| PyTorch | 2.8.0+cu128 |
| PyTorch CUDA 빌드 버전 | 12.8 |
| Transformers | 4.57.3 |
| GPTQModel | 4.2.5 |
| Datasets | 3.6.0 |
| Accelerate | 1.15.0 |
| Triton | 3.4.0 |
| 추론 API | 로컬 Transformers `generate()` / GPTQModel 로더 |
| 양자화 Packing Kernel | TritonV2QuantLinear |
| 양자화 추론 Kernel | MarlinQuantLinear |

별도 Python 가상환경(`~/llm-workspace/layerwise-quantization/.venv`)에서 실행했다. 기존 vLLM 환경은 측정 경로에 사용하지 않았다. `pip check` 결과 의존성 오류가 없었으며 PyTorch CUDA 가용성 및 GPU 인식이 확인됐다.

CUDA 13.3은 드라이버가 표시한 지원 버전이며 실제 사용한 Toolkit 및 PyTorch 빌드의 CUDA 버전은 12.8이다. CPU, 시스템 RAM 등 확인되지 않은 하드웨어 사양은 기재하지 않는다.

## 모델 구조

| 항목 | 설정 / 실측 |
|---|---:|
| 모델 | Qwen/Qwen2.5-1.5B-Instruct |
| 모델 클래스 | Qwen2ForCausalLM |
| Decoder Block | 28 |
| Hidden Size | 1,536 |
| MLP Intermediate Size | 8,960 |
| Vocabulary Size | 151,936 |
| Attention Heads | 12 |
| KV Heads | 2 |
| 모델 설정 최대 위치 길이 | 32,768 |
| 벤치마크 입력+출력 토큰 한도 | 2,048 |
| `tie_word_embeddings` | True |
| 기본 정밀도 | BF16 |
| KV Cache | 활성화 |

모델 구조 확인 시 FP16으로 별도 로딩한 적이 있으나 본 비교 실험은 GPTQModel의 BF16 로딩 정밀도에 맞춰 BF16 기준선을 사용했다. 원본 모델은 `snapshot_download(..., local_files_only=True)`로 선택한 동일한 로컬 Hugging Face 스냅샷에서 로딩했다. 원본 calibration 및 벤치마크 JSON에 기록된 모델 스냅샷 리비전은 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`이다.

| Linear 모듈 | 가중치 형상 (out, in) |
|---|---:|
| `self_attn.q_proj` | (1536, 1536) |
| `self_attn.k_proj` | (256, 1536) |
| `self_attn.v_proj` | (256, 1536) |
| `self_attn.o_proj` | (1536, 1536) |
| `mlp.gate_proj` | (8960, 1536) |
| `mlp.up_proj` | (8960, 1536) |
| `mlp.down_proj` | (1536, 8960) |

Embedding 및 LM Head의 가중치 형상은 모두 `(151936, 1536)`이며 동일한 텐서를 공유한다.

## GPTQ 양자화 설정

| 설정 | 값 |
|---|---|
| `bits` | 4 |
| `group_size` | 128 |
| `sym` | True |
| `desc_act` | True |
| `damp_percent` | 0.05 |
| `damp_auto_increment` | 0.01 |
| `true_sequential` | True |
| `static_groups` | False |
| `act_group_aware` | False |
| `lm_head` | False |
| `pack_dtype` | int32 |
| 저장 포맷 | GPTQ |
| Calibration Batch Size | 1 |
| 모듈별 적용 | `QuantizeConfig.dynamic` 제외 규칙 |

GPTQModel 로그의 추정 4.2875 bits/weight는 양자화 설정에 대한 추정값이며 BF16으로 남은 가중치까지 포함한 전체 모델의 평균 비트 수가 아니다.

## Calibration 데이터

| 데이터 | 출처 / 설정 | 표본 수 |
|---|---|---:|
| MMLU-Pro | 기존 고정 validation 표본 | 28 |
| HumanEval | 테스트 문항과 분리된 기존 calibration 표본 | 10 |
| WikiText-2 | `Salesforce/wikitext`, `wikitext-2-raw-v1`, train split, 512-token 구간 무작위 추출 | 256 |
| 합계 | 동일 Calibration 파일 사용 | 294 |

- 샘플링 Seed: 42
- 평균 길이: 471.4422 tokens
- GPTQ 로그의 입력 토큰 수: 138,604
- Calibration 파일: `results/calibration.json`
- Calibration SHA256: `975a4922cdc8902ffa05a7318573a6dff561e9153d65927ab79ddadabd0f3926`

Early, Middle, Late, Full 양자화 로그에서 위 SHA256이 모두 일치했다. 평가용 test 표본은 calibration 입력에 직접 포함하지 않았다. WikiText 데이터 리비전은 `b08601e04326c79dfdd32d625aee71d232d685c3`이다.

## 정확도 평가 설정

| 항목 | MMLU-Pro | HumanEval |
|---|---|---|
| 데이터셋 | `TIGER-Lab/MMLU-Pro` | `openai/openai_humaneval` |
| 테스트 표본 | 70 | 20 |
| 최대 생성 토큰 | 32 | 512 |
| 점수 | Accuracy | pass@1 (문항당 1회 생성) |
| 채점 | 선지 파싱 및 정답 비교 | 코드 추출 후 Docker 단위 테스트 |

고정 데이터 파일은 `~/llm-workspace/model-routing/data/mmlu_humaneval_routing.json`이다. MMLU-Pro 리비전은 `3373e0b32277875b8db2aa555a333b78a08477ea`이며 기존 평가 모듈과의 일치를 검사했다. 평가 데이터 SHA256은 `d4809bcc284a91f23b1324c09fc2aaffae23c660536de549878755a9089032a9`이며 5개 모델에서 일치한다. HumanEval 리비전은 원본 평가 데이터 파일이 포함되지 않아 확인할 수 없다.

MMLU-Pro 파싱 실패는 오답에 포함한다. HumanEval의 테스트 제한 시간은 5초이며 채점 인프라 오류는 최대 3회 시도하도록 구성했다. 생성 코드의 호스트 직접 실행 대신 기존 `evaluate_humaneval.docker_check()`를 사용한다.

| 공통 생성 설정 | 값 |
|---|---|
| Seed (Python / NumPy / PyTorch) | 42 |
| Tokenizer / Chat Template | 동일 원본 모델 |
| `do_sample` | False |
| `use_model_defaults` | False |
| `repetition_penalty` | 1.0 |
| Temperature / Top-p / Top-k | 1.0 / 1.0 / 50 (Greedy에서 샘플링 미사용) |
| Batch Size | 1 |
| 동시 요청 | 1 |
| Docker 이미지 | `python:3.12-slim` |
| Docker 이미지 ID (확인값) | `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` |

## 성능 측정 조건

| 항목 | 설정 |
|---|---|
| 성능 입력 | 고정된 MMLU-Pro calibration 프롬프트 4개 |
| 반복 | 입력당 3회, 모델당 12회 |
| 워밍업 | 동일 입력 4개에 대한 생성, 측정 제외 |
| 출력 | 정확히 128 tokens (`min_new_tokens=max_new_tokens=128`) |
| 시간 측정 | `time.perf_counter()`, Transformers `BaseStreamer` |
| CUDA 동기화 | 생성 시작 전 및 생성 종료 후 |
| GPU 메모리 | `memory_allocated()`, `reset_peak_memory_stats()`, `max_memory_allocated()` |

토크나이징 및 입력 텐서 GPU 전송은 생성 시작 시각 이전에 수행된다. TTFT는 로컬 생성 호출부터 첫 생성 토큰의 streamer 수신까지의 시간이다. HTTP 전송 및 서빙 대기 시간은 포함하지 않으며 토큰의 CPU 수신과 Python 실행 오버헤드는 포함된다. 최대 GPU 할당은 정확도 평가 및 고정 길이 성능 측정에서 기록한 요청별 최대값 중 최댓값이다. CUDA 컨텍스트, OS 및 외부 GPU 프로세스가 사용하는 전체 VRAM과는 다르다.

## 실험 코드 및 원본 데이터

| 경로 (실험 루트 기준) | 내용 |
|---|---|
| `scripts/inspect_model.py` | 모델 구조 및 공유 가중치 확인 |
| `scripts/test_partial_quantization.py` | Layer 0 단독 양자화 검증 |
| `scripts/prepare_calibration.py` | 고정 Calibration 데이터 생성 |
| `scripts/quantize_layerwise.py` | GPTQ 양자화, 저장, 재로딩 및 구조 검증 |
| `scripts/benchmark_layerwise.py` | 정확도 평가, 성능 측정 및 결과 저장 |
| `results/calibration.json` | Calibration 입력, 스냅샷 경로 및 설정 |
| `results/{early,middle,late,full}_quantization.log` | 양자화 시간, 크기 및 검증 로그 |
| `results/{baseline,early,middle,late,full}_benchmark.json` | 문항별 평가 결과, 성능 측정 원본 및 집계 |
| `models/{early,middle,late,full}-int4/quant_log.csv` | 모듈별 GPTQ 양자화 로그 |

기존 평가 모듈은 `/mnt/c/Projects/LLM_Projects/LLMInference/ModelEvaluation/scripts`에서 참조했다. `scripts/`, `results/` 및 `constraints.txt`의 원본 파일은 실험 환경에서 수집한 내용을 그대로 보존했다. `analysis/summarize_results.py`는 원본 JSON과 로그를 읽어 집계 CSV/JSON, 문항별 대응 비교표 및 추가 그래프를 생성한다. 분석에는 NumPy 및 Matplotlib가 필요하며 GPU는 필요하지 않다.

독립 실행에는 위 경로의 기존 채점 모듈(`evaluate_mmlu_pro.py`, `evaluate_humaneval.py`), 고정 평가 입력 파일, 원본 모델 스냅샷, 양자화 모델 가중치 또는 이를 생성할 수 있는 실행 환경, Docker 이미지가 필요하다. 이들 외부 의존성 및 모델 가중치는 패키지에 포함하지 않는다. Calibration JSON은 포함되므로 동일 calibration 입력을 보존할 수 있다. 기존 결과 파일과 모델 경로는 덮어쓰지 않는 코드이므로 재현 실행은 별도 실험 디렉터리에서 수행한다.
