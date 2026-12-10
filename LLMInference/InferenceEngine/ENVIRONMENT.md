# vLLM 및 IBMTechSupport 실험 환경

## 하드웨어 및 소프트웨어

GPU 프로파일링 및 온라인 서빙은 RTX 3080 Ti 환경에서 수행하였다. RTX 3060 Ti는 추가 소스 빌드 및 추론 확인 환경이며 성능 측정에는 포함하지 않는다.

| 항목 | vLLM 프로파일링·서빙 | 추가 소스 빌드 |
|---|---|---|
| GPU | RTX 3080 Ti | RTX 3060 Ti |
| VRAM | 12 GiB | 8 GiB |
| Compute Capability | 8.6 | 8.6 |
| OS | WSL2 / Ubuntu 22.04 | WSL2 / Ubuntu 22.04 |
| WSL 가용 RAM / Swap | 약 15 GiB / 4 GiB | 약 15 GiB / 4 GiB |
| Python | 3.10.12 | 3.10.12 |
| CUDA Toolkit | 12.8.2 | 12.8.2 |
| PyTorch | 2.8.0+cu128 | 2.8.0+cu128 |
| Transformers | 4.57.3 | 4.57.3 |
| vLLM | 0.10.2 V1 | 0.10.2 V1 |
| Nsight Systems | 2024.6.2 / 2025.6.3 | 2024.6.2 |
| Nsight Compute | 2025.1.1 | 2025.1.1 |

Nsight Systems 2024.6.2에서는 CUDA API는 수집되었으나 GPU Kernel 기록이 누락되었다. 2025.6.3 추가 설치 후 별도의 CUPTI 설정 변경 없이 GPU Kernel 기록을 수집하였다. 다른 구성 요소는 변경하지 않았다.

## 소스 빌드 설정

| 항목 | 값 |
|---|---|
| Repository | `https://github.com/vllm-project/vllm` |
| Tag | `v0.10.2` |
| Commit | `01efc7ef781391e744ed08c3292817a773d654e6` |
| 설치 방식 | Editable source build (`pip install -e .`) |
| 빌드 옵션 | `--no-build-isolation --no-deps` |
| CMake Build Type | `RelWithDebInfo` |
| CUDA_HOME | `/usr/local/cuda-12.8` |
| CUDA Architecture | `8.6` |
| MAX_JOBS | RTX 3080 Ti: 3 / RTX 3060 Ti: 2 |
| NVCC_THREADS | 1 |

두 환경에서 소스 빌드 후 Python 모듈과 native extension import 및 텍스트 생성을 확인하였다.

## vLLM 추론 설정

| 항목 | 오프라인 프로파일링 | 온라인 서빙 |
|---|---|---|
| Model | `Qwen/Qwen2.5-1.5B-Instruct` | 동일 |
| Architecture | Qwen2ForCausalLM | 동일 |
| Decoder Layers / Hidden Size | 28 / 1536 | 동일 |
| dtype / Quantization | FP16 / None | 동일 |
| Attention Backend | FlashAttention | FlashAttention |
| TP / PP / DP | 1 / 1 / 1 | 1 / 1 / 1 |
| GPU Memory Utilization | 0.7 | 0.7 |
| Max Model Length | 2048 | 2048 |
| Chunked Prefill | Enabled (8192 tokens) | Enabled (2048 tokens) |
| Prefix Cache | Disabled | Disabled |
| CUDA Graph | Disabled (Eager) | Disabled (Eager) |
| Speculative Decoding | None | None |
| VLLM_USE_V1 | 1 | 1 |
| VLLM_ENABLE_V1_MULTIPROCESSING | 0 | API Server / EngineCore 별도 프로세스 |
| Prompt | `The capital of South Korea is` | 동일 |
| Max Output Tokens | 5 | 예비 5·128 / 기준선 128 |
| Temperature / Ignore EOS | 0.0 / True | 0.0 / True (요청 코드) |

공식 기준선 JSON에는 실제 전송한 Sampling 파라미터 전체와 서버 구성 텍스트가 보존되어 있지 않다. 재현 명령 및 스크립트 설정을 기록하되, 동일 Sampling 조건이라고 단정하지 않는다. 예비 5토큰 출력과 128토큰 기준선 출력의 앞부분이 일부 다르다.

## GPU 메모리 할당 (RTX 3080 Ti)

| 항목 | 오프라인 | 온라인 |
|---|---:|---:|
| 모델 가중치 (GiB) | 2.8876 | 2.8871 |
| Peak Activation (GiB) | 1.41 | 1.39 |
| KV Cache (GiB, 로그 표기) | 4.09 | 4.10 |
| KV Cache Token Capacity | 153,024 | 153,696 |
| CUDA Graph 메모리 (GiB) | 0.0 | 0.0 |
| 최대 길이 기준 이론적 동시 요청 수 | 74.72 | 75.05 |

온라인 KV Cache는 4,406,962,176 bytes, 9,606 blocks로 보고되었다. 실제 동시 요청 성능은 이론적 용량과 동일하지 않다.

## 프로파일링 설정

| 항목 | 값 |
|---|---|
| Nsight Systems | `/opt/nvidia/nsight-systems/2025.6.3/bin/nsys` |
| Trace | `cuda,nvtx,osrt` |
| CPU Sampling / Context Switch | `none` / `none` |
| 전체 실행 수집 | 초기화, 워밍업, 추론 포함 |
| 추론 구간 수집 | `--capture-range=cudaProfilerApi --capture-range-end=stop` |
| 단계별 구간 | NVTX `Prefill`, `Decode` |
| 통계 | `cuda_gpu_kern_sum`, `cuda_api_sum`, `cuda_gpu_mem_time_sum`, `cuda_gpu_mem_size_sum`, `nvtx_gpu_proj_sum`, `nvtx_kern_sum` |

WSL에서는 `pin_memory=False`가 적용되었고 FlashInfer 미설치에 따라 관련 Sampling은 PyTorch 기본 구현으로 대체되었다. Eager 단회 프로파일링은 온라인 서빙 벤치마크와 구분한다.

## IBMTechSupport V1 서빙 설정

| 항목 | 값 |
|---|---|
| OS / GPU Driver Model | Windows 11 / WDDM |
| GPU | RTX 3080 Ti, 12 GiB |
| Python | 3.12 계열 (실행 경로) |
| PyTorch | 2.10.0+cu126 |
| 생성 엔진 | Transformers `model.generate()` |
| 생성 모델 | Qwen2.5-1.5B-Instruct (`configs/rag/v3.yaml`) |
| 생성 장치 / 정밀도 | cuda:0 / FP16 |
| Embedding | BAAI/bge-small-en-v1.5 |
| Vector Index | FAISS HNSW, 111,023 vectors |
| PCA | 384 → 192 dimensions |
| HNSW M / efSearch | 32 / 128 |
| FAISS CPU threads | 4 |
| 서버 | FastAPI / Uvicorn, 127.0.0.1:8000 |
| 대기열 | FIFO, capacity 8, timeout 120초 |
| optimize_reads | False |
| 답변 공개 방식 | 검증 통과 후 최종 SSE 응답 |
| 질문 | `Does StoredIQ support TLS 1.2?` |

생성 필드별 제약 및 `max_new_tokens`는 `LocalModels.plan()` 내부에서 결정되며, 벤치마크의 공통 `output_tokens=128` 값은 IBM의 생성 길이 제한이 아니다. Transformers 버전은 별도 출력이 없어 확정하지 않는다.

## 서빙 벤치마크 환경 및 재현 명령

| 항목 | vLLM | IBM V1 |
|---|---|---|
| HTTP client | httpx 0.29.0 | httpx 0.28.1 |
| 동시 요청 | 1 | 1 |
| 워밍업 / 본 측정 | 5 / 30 | 5 / 30 |
| 클라이언트 timeout | 300초 | 300초 |
| GPU 샘플링 설정 | 0.2초 | 0.2초 |
| GPU 측정 범위 | 전체 장치, 다른 프로세스 포함 | 동일 |

WSL 서버 실행:

```bash
VLLM_USE_V1=1 vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 --dtype float16 --max-model-len 2048 \
  --gpu-memory-utilization 0.7 --no-enable-prefix-caching --enforce-eager
```

WSL 클라이언트 (저장소 루트, 가상환경 활성화):

```bash
python LLMInference/InferenceEngine/scripts/benchmark_serving.py model \
  --prompt "The capital of South Korea is" --warmup 5 --requests 30 \
  --output-tokens 128 --gpu-interval 0.2 \
  --output LLMInference/InferenceEngine/data/vllm_serving_baseline.json
```

Windows 서버 실행 (vLLM 종료 후):

```powershell
cd C:\Projects\LLM_Projects
.\.venv\Scripts\python.exe -m uvicorn agent.serve_agent:app --app-dir IBMTechSupport/scripts --host 127.0.0.1 --port 8000
```

Windows 클라이언트:

```powershell
.\.venv\Scripts\python.exe LLMInference/InferenceEngine/scripts/benchmark_serving.py ibm `
    --question "Does StoredIQ support TLS 1.2?" --warmup 5 --requests 30 `
    --gpu-interval 0.2 --output LLMInference/InferenceEngine/data/ibm_serving_baseline.json
```

## IBM 내부 계측 환경

`generation_timing.patch`가 적용된 소스에서 `IBM_GENERATION_TIMING_FILE` 환경 변수를 설정하면 Controller의 `generate()` 호출을 계측한다. 기존 서버를 종료하고 새 파일 경로를 사용한다. 동일 JSONL에 기존 실험이 남아 있으면 요청 단위 워밍업 제외가 달라질 수 있다.

```powershell
$env:PYTHONPATH = "$PWD\IBMTechSupport\scripts;$PWD"
.\.venv\Scripts\python.exe -m unittest discover -s IBMTechSupport/tests -p test_generation_timing.py -v
$env:IBM_GENERATION_TIMING_FILE = "$PWD\LLMInference\InferenceEngine\data\ibm_generation_timing.jsonl"
.\.venv\Scripts\python.exe -m uvicorn agent.serve_agent:app --app-dir IBMTechSupport/scripts --host 127.0.0.1 --port 8000
```

별도 클라이언트 PowerShell (저장소 루트):

```powershell
for ($i = 1; $i -le 2; $i++) {
    .\.venv\Scripts\python.exe IBMTechSupport/scripts/agent/check_streaming.py --question "Does StoredIQ support TLS 1.2?"
}
.\.venv\Scripts\python.exe LLMInference/InferenceEngine/scripts/summarize_generation_timing.py `
    --input LLMInference/InferenceEngine/data/ibm_generation_timing.jsonl `
    --skip-requests 1 --output LLMInference/InferenceEngine/data/ibm_generation_summary.json
```

단위 테스트 7개 통과. 계측은 CPU Streamer 수신 시각 기준이며 출력 EOS를 포함한다. 검증 분류 모델, 검색 및 토크나이징은 계측 범위 밖이다. 실험 로그상 GPU 전력 제한은 vLLM 초기 350W, 이후 200W로 다르게 관측되었다. 측정 전체 기간의 전력·클럭·백그라운드 부하는 고정되었다고 확인할 수 없다.

## 동시 요청 및 Long Context 서빙 설정

기존 RTX 3080 Ti / WSL2 / vLLM 0.10.2 V1 환경에서 동일 FP16 Qwen2.5-1.5B-Instruct 모델을 사용하였다. 아래 구성은 기존 단일 요청 서빙 기준선 및 오프라인 프로파일링과 구분한다.

| 항목 | 동시 요청 실험 | Long Context / Needle |
|---|---|---|
| 최대 모델 길이 | 2,048 | 32,768 |
| Max Num Batched Tokens | 2,048 (서버 로그) | 2,048 (명시 설정) |
| 클라이언트 동시 요청 상한 | 1, 2, 4, 8, 16, 32 | 1 |
| 목표 입력 토큰 | 1,024 | 1,920 / 3,968 / 8,064 / 16,256 / 32,640 |
| Random Benchmark 출력 토큰 / EOS | 128 / 무시 | 128 / 무시 |
| Random Benchmark 요청 수 | 조건별 128 | 조건별 16 |
| Dataset / Seed / Range Ratio | random / 42 / 0 | random / 42 / 0 |
| Request Rate | inf | inf |
| Needle 설정 | 해당 없음 | 10%, 50%, 90% 위치, 각 5회, temperature 0, 출력 한도 128, EOS 허용 |
| GPU Memory Utilization | 0.7 | 0.7 |
| Chunked Prefill / Prefix Cache | 활성 / 비활성 | 활성 / 비활성 |
| 실행 모드 | Eager | Eager |
| KV Cache Block Size / Block Count | 16 / 9,606 | 16 / 9,606 |
| Query Heads / KV Heads / Head Dimension | 12 / 2 / 128 | 동일 |
| Layer 수 / KV dtype | 28 / FP16 | 동일 |

토큰당 KV Cache는 28 KiB, Block당 448 KiB이다. 전체 9,606개 Block의 데이터 공간은 약 4.10 GiB이며, Null Block 하나를 제외한 사용 가능 Block 수는 9,605개다. `gpu-memory-utilization=0.7`은 vLLM 인스턴스의 메모리 예산이며 GPU 전체 점유율 제한이 아니다.

### 재현 서버 명령

WSL `~/llm-workspace`의 기존 가상환경에서 실행한다. 동시 요청 조건에서는 `L=2048`, Long Context 및 Needle에서는 `L=32768`을 사용한다. 기존 `scripts/serve_vllm.sh`에는 `--max-num-seqs 1`, `--max-num-batched-tokens 8192`가 명시되어 있으므로 아래 실험과 동일한 서버 설정이 아니다. 해당 기존 스크립트는 변경하지 않았다.

```bash
cd ~/llm-workspace
source .venv/bin/activate
L=32768  # 동시 요청 실험에서는 2048
VLLM_USE_V1=1 vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 --dtype float16 \
  --max-model-len "$L" --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.7 --no-enable-prefix-caching --enforce-eager
```

### 측정 범위

`vllm bench serve`의 HTTP/SSE 지연 및 전체 실행 시간 통계를 사용하였다. 실제 입력 토큰 수는 벤치마크에서 보고된 값을 기록한다. 모니터링은 `/metrics` 및 `nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits`를 사용하였고, 0.2초 대기 및 명령 실행 비용이 포함된다. 순간 최대값은 놓칠 수 있다. Needle Test는 Token ID 배열을 직접 전송하고 서버 `usage.prompt_tokens`와 비교하며 첫 비어 있지 않은 SSE 텍스트 수신을 TTFT로 정의한다. 기존 30회 기준선의 Token ID 수신 시각 계측과 완전히 동일하지 않다.

## FP16 공통 품질 평가 환경

MMLU-Pro Test 70문항(14개 범주별 5개)과 HumanEval Test 20문항을 Model Routing의 고정 Test에서 그대로 재사용했다. Calibration 문항은 평가에서 제외한다. 데이터셋 SHA-256은 `d4809bcc284a91f23b1324c09fc2aaffae23c660536de549878755a9089032a9`이다. 데이터셋 revision은 MMLU-Pro `3373e0b32277875b8db2aa555a333b78a08477ea`, HumanEval `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`이며 seed 42 고정 표본이다. MMLU-Pro는 선택지 문자/선택지 텍스트 파싱 후 Accuracy, HumanEval은 생성 코드 추출 및 공식 테스트 통과 여부의 pass@1을 사용한다. 파싱 실패는 오답으로 처리한다. HumanEval은 네트워크·호스트 마운트 없이 제한된 Docker 컨테이너에서 실행하며 코드 제한 시간은 5초다. 기록된 Docker 이미지 ID는 `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`이다.

| 요청 설정 | 값 |
|---|---|
| API | `/v1/chat/completions`, SSE, usage 포함 |
| 동시 요청 | 1 |
| temperature / top_p / top_k | 0 / 1 / -1 |
| repetition_penalty / seed | 1.0 / 42 |
| MMLU-Pro / HumanEval 출력 상한 | 32 / 512 tokens |
| EOS | 허용 (`ignore_eos=False`) |
| 워밍업 | 모델별 비측정 요청 1회 |

TTFT는 요청 시작부터 첫 비어 있지 않은 content 수신까지, E2E는 SSE 종료까지이며 Docker 채점 시간은 제외한다. TPOT는 첫·마지막 content 수신 시간 차를 생성 토큰 수-1로 나눈 근사값이다. 짧은 응답이 한 chunk로 수신되면 0이 될 수 있으므로 물리적 decode 시간이 0이라는 뜻이 아니다. 가변 출력 길이이므로 기존 고정 출력 벤치마크와 분리한다. Prefix Cache·GPU 상태는 별도 통제하지 않았다.

공통 평가 코드는 [benchmark_common_quality.py](../model-routing/scripts/benchmark_common_quality.py), 데이터와 원본은 [model-routing](../model-routing/)에 위치한다. 채점 코드는 `ModelEvaluation/scripts/evaluate_mmlu_pro.py`와 `evaluate_humaneval.py`를 사용하며 기록된 SHA-256은 각각 `b8c9d536ee08d7384e9ea20ba177103f27826d478d93ce37516f1157246b355f`, `93579bb2f4db39c8cdda560d74411a425f1ce154e1c5fa9ef33843ea5fd1308d`이다.

| 서버 설정 | 값 |
|---|---|
| GPU / vLLM | RTX 3080 Ti / 0.10.2 V1 |
| Model ID / repo | `base-fp16` / `Qwen/Qwen2.5-1.5B-Instruct` |
| dtype / quantization | FP16 / 없음 |
| Max model len / max num seqs | 2048 / 1 |
| Max num batched tokens | 8192 |
| GPU memory utilization | 0.70 |
| Prefix caching / CUDA Graph | 활성 / 활성 |
| Weight / KV Cache / Graph | 2.8876 / 4.98 / 0.69 GiB |
| KV Cache tokens | 186,368 |

이 실행의 FP16 snapshot revision은 서버 로그와 API metadata에 명시적으로 기록되지 않았다. 이전 Eager·Prefix Cache 비활성 성능 기준선과는 별도 조건이다.

```bash
source ~/llm-workspace/.venv/bin/activate
unset PYTHONPATH
vllm serve Qwen/Qwen2.5-1.5B-Instruct --served-model-name base-fp16 \
  --dtype float16 --max-model-len 2048 --max-num-seqs 1 \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.7 \
  --host 127.0.0.1 --port 8000
# 별도 클라이언트, 원본 결과가 없는 재현 작업공간
cd ~/llm-workspace/model-routing
python scripts/benchmark_common_quality.py --stage stage4 --model base-fp16
python scripts/benchmark_common_quality.py --stage stage4 --summary
```

원본: `../model-routing/results/stage4_fp16_server.log`, `../model-routing/results/supplemental_quality/stage4/`.
