# 실험 환경 및 재현 설정

## 하드웨어 및 운영 환경

| 항목 | 설정 |
|---|---|
| Host | Windows + WSL2 Ubuntu 22.04.5 LTS |
| Python | 3.10.12 |
| GPU | NVIDIA GeForce RTX 3080 Ti, 단일 GPU |
| VRAM | 12,288 MiB (12 GiB) |
| Compute Capability | 8.6, BF16 지원 |
| Windows KMD / CUDA UMD | 610.88 / 13.3 (`nvidia-smi`) |
| WSL NVIDIA-SMI | 610.57.01 |
| WSL RAM / Swap | 약 15 GiB / 4 GiB |
| 서버 미실행 GPU 사용량 | 1,643 MiB (전체 GPU 스냅샷) |

CUDA UMD 버전은 드라이버 지원 환경을 나타내며 PyTorch 빌드의 CUDA 버전과 동일한 의미가 아니다.

## 가상환경 및 패키지

| 패키지 | SFT / Transformers 평가 | vLLM Serving |
|---|---|---|
| 환경 | `~/venvs/finetuning` | `~/llm-workspace/.venv` |
| PyTorch | 2.8.0+cu126 | 2.8.0+cu128 |
| Transformers | 5.2.0 | — |
| Unsloth / Unsloth Zoo | 2026.3.3 / 2026.3.7 | — |
| PEFT | 0.18.1 | — |
| TorchAO | 0.13.0+cu126 | — |
| BitsAndBytes | 0.50.2 | 0.46.1 (NF4 서버) |
| Accelerate | 1.15.0 | — |
| xFormers | 0.0.32.post2 | — |
| Datasets / TRL | 4.3.0 / 0.24.0 | — |
| Triton | 3.4.0 | — |
| vLLM | — | 0.10.2 (editable source install) |

`—`는 해당 환경에서 사용하지 않거나 버전이 기록되지 않은 항목이다. 학습 환경과 Serving 환경을 분리했으며 `unset PYTHONPATH`로 소스 디렉터리 Import 충돌을 방지한다. PEFT 0.18.1 및 TorchAO 0.13.0 조합에서 학습이 실행됐으며, Serving 환경은 BitsAndBytes 0.46.1을 `--no-deps`로 설치한 뒤 `pip check` 및 CUDA Import 검사를 통과했다.

## 모델 및 데이터

| 항목 | 설정 |
|---|---|
| 원본 모델 | `unsloth/Qwen2.5-1.5B-Instruct` |
| Snapshot revision | `b2e27ed8774d78eb2ee474cfe99d2d3b5fae11e5` |
| 데이터 | 기존 IBMTechSupport 영어 QA |
| 학습 방식 | Closed-book SFT, 외부 문서·검색 미사용 |
| 필드 | `id`, `question`, `answer`, `is_impossible`, `contexts` |

| 파일 | 전체 | 답변 가능 | 답변 불가능 | 실제 사용 |
|---|---:|---:|---:|---|
| `train_clean_ver2.json` | 548 | 548 | 0 | 548개 학습 |
| `val_106.json` | 106 | 77 | 29 | 답변 가능 77개 Loss 검증 |
| `test_fresh_120.json` | 120 | 80 | 40 | 전체 120개 생성 평가 |

학습 데이터에는 질문 문자열 기준 중복 10건(고유 질문 538개)이 있으며 비교 조건 유지를 위해 포함했다. 분할 간 동일 ID·정규화 질문 중복이 없다는 기존 점검 결과가 있으나 의미적 중복 제거는 수행하지 않았다. Test는 기존 프로젝트에서 재사용한 세트로, 새로 수집한 독립 평가셋이 아니다. 답변 불가능 학습 예시는 포함하지 않았다.

### 데이터 SHA-256

```text
train_clean_ver2.json  e219212d32442ed13c0847b2c0712b19dcb3f360d1c38eb8c35e13178f792aba
val_106.json          51740842406b7f8e6814dc5a57c57d09da4b72fc0c94e62b430e8cf8ccfb45ae
test_fresh_120.json   b8258ce0fede666ac1b7714c6c3b2c83a41950e29bc8ca7215bcd560bf76ab34
```

Train/Validation 해시는 학습 코드의 강제 검증값이며, Test 해시는 실제 제공된 원본 파일에서 재계산해 일치를 확인했다.

## SFT 설정

| 설정 | LoRA | QLoRA |
|---|---|---|
| Base 가중치 | BF16 | NF4 4-bit |
| Double Quantization | 해당 없음 | True |
| Compute dtype | BF16 | BF16 |
| Rank / Alpha / Dropout | 16 / 32 / 0 | 동일 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | 동일 |
| Bias | none | 동일 |
| Trainable parameters | 18,464,768 (약 1.182%) | 동일 |
| 전체 파라미터 (학습 로그 기준) | 1,562,179,072 | 동일 |
| Max sequence length | 1024 | 동일 |
| 실제 인코딩 최대 길이 (train / val) | 857 / 573 | 동일 |
| Padding | dynamic, right | 동일 |
| Loss mask | Assistant + EOS만 학습, 나머지 -100 | 동일 |
| Train batch / Eval batch | 8 / 1 | 동일 |
| Gradient accumulation | 1 | 동일 |
| Epoch / Optimizer steps | 3 / 207 | 동일 |
| Optimizer | AdamW (torch), β1=0.9, β2=0.999, ε=1e-8 | 동일 |
| LR / Scheduler / Warmup | 2e-4 / linear / 0 | 동일 |
| Weight decay / Max grad norm | 0 / 1 | 동일 |
| Seed / Data seed | 42 / 42 | 동일 |
| Gradient checkpointing | Unsloth | 동일 |
| Eval / Save | 학습 전 평가, 매 Epoch 평가·저장 | 동일 |
| Best checkpoint 자동 복원 | False | 동일 |

Batch 8에서 Epoch당 `ceil(548/8)=69` step이며 체크포인트는 69, 138, 207이다. 생성 평가에는 Step 69(E1)와 Step 207(E3)을 사용하고 Serving에는 E1을 사용한다. 학습 시간은 CUDA synchronize와 `time.perf_counter()`를 이용한 Trainer 실행 전체(학습·검증·체크포인트 저장 포함)로 측정한다.

## Transformers 생성 평가 설정

| 항목 | 설정 |
|---|---|
| Backend | Transformers + PEFT (Unsloth patches 미사용) |
| Base snapshot | 학습과 동일 |
| Tokenizer | `results/lora_b8/checkpoints/checkpoint-69` 공통 사용 |
| 입력 | Qwen Chat Template, user 질문만 (별도 거부 지시 없음) |
| Batch size / Beam | 1 / 1 |
| Decoding | Greedy, `do_sample=False` |
| Max new tokens | 512 |
| Context guard | 입력 + 512 ≤ 1024 |
| EOS | `<|im_end|>` (151645) |
| Padding token | 151665 |
| KV Cache | 사용 |
| Warmup | 비측정 질문 1회 / 모델 |
| 평가 지표 | 답변 가능 80개 Token F1·Normalized EM, 전체 생성 비용, 지정 마커 일치율 |

## vLLM 서버 설정

| 항목 | BF16 서버 | NF4 서버 |
|---|---|---|
| Base model ID | `base-bf16` | `base-nf4` |
| Adapter ID | `lora-e1` | `qlora-e1` |
| Adapter 경로 | `results/lora_b8/checkpoints/checkpoint-69` | `results/qlora_b8/checkpoints/checkpoint-69` |
| Weight loading | auto (dense) | bitsandbytes |
| dtype | bfloat16 | bfloat16 |
| quantization | 없음 | bitsandbytes (NF4) |
| LoRA | enable, max rank 16, max loras 1 | 동일 |
| Max model len | 2048 | 동일 |
| GPU memory utilization | 0.65 | 동일 |
| Host / Port | 127.0.0.1 / 8000 | 동일 |

NF4 서버 로그에서 V1 Engine, Flash Attention, PunicaWrapperGPU, Chunked Prefill(max batched tokens 2048), Prefix Caching, CUDA Graph 및 torch.compile 활성화를 확인했다. WSL에서는 pin_memory=False였고 FlashInfer 미설치로 top-k/top-p sampling은 PyTorch-native 경로를 사용한다. Tensor/Pipeline/Data parallel size는 모두 1이다. NF4 서버의 Hugging Face generation config 기본값으로 repetition_penalty 1.1, top_k 20, top_p 0.8이 기록되어 있다. API 요청에서 temperature=0을 명시했으며 repetition penalty 등 별도 지정하지 않은 옵션은 서버 기본값에 따른다. 따라서 Transformers 평가와 vLLM의 생성 결과가 완전히 동일할 필요는 없다.

## Serving 벤치마크 방법

| 항목 | 설정 |
|---|---|
| 요청 데이터 | Test에서 답변 가능 질문 중 앞 16개, 모든 조건 동일 |
| 요청 유형 | Base only / Adapter only / Mixed (Base·Adapter 교대, 8개씩) |
| Concurrency | 1, 8 (ThreadPoolExecutor 최대 작업자 수) |
| 출력 | `max_tokens=128`, `min_tokens=128`, `ignore_eos=True` |
| Temperature | 0 |
| API | `/v1/chat/completions`, SSE stream, `include_usage=True` |
| Warmup | 조건별 활성 모델당 1회, 본 측정 제외 |
| 성공 조건 | 128 completion tokens, `finish_reason=length`, 유효한 usage 및 content |
| 반복 | 조건별 1회 (16개 요청) |
| 집계 | median, p95 (nearest-rank), wall-clock throughput |

96개 요청 × Precision 2종 = 192개 본 측정 요청, 24,576개 생성 토큰이다. 서버별 warmup 8개(전체 16개)는 별도다. TTFT는 클라이언트 요청 시작부터 첫 non-empty content 도착까지, TPOT는 첫·마지막 content 도착 시간 차를 127로 나눈 근사치, E2E는 요청 시작부터 SSE 종료까지다. Throughput은 해당 조건의 생성 토큰 합을 전체 wall time으로 나눈 값이다. Prefix Cache는 서버 설정 그대로 두어 효과를 분리하지 않았다.

## 실행 명령

작업공간 `~/llm-workspace/finetuning` 기준이다. 원본 모델 Snapshot 및 데이터가 존재하고 학습·평가 코드가 해당 `scripts/` 아래에 배치되어 있어야 한다.

### 학습 및 생성 평가

```bash
cd ~/llm-workspace/finetuning
source ~/venvs/finetuning/bin/activate
unset PYTHONPATH
python scripts/train_sft_v2.py --method lora
python scripts/train_sft_v2.py --method qlora
for model in base_bf16 base_nf4 lora_e1 qlora_e1 lora_e3 qlora_e3; do
  python scripts/evaluate_sft.py --model "$model" || break
done
python scripts/evaluate_sft.py --summary
```

학습 및 생성 스크립트는 기존 결과 디렉터리가 있으면 덮어쓰지 않는다. 실험 결과의 보존을 위해 별도 작업공간 또는 기존 결과 백업이 필요하다.

### BF16 / NF4 Serving

```bash
cd ~
source ~/llm-workspace/.venv/bin/activate
unset PYTHONPATH
BASE="$HOME/.cache/huggingface/hub/models--unsloth--Qwen2.5-1.5B-Instruct/snapshots/b2e27ed8774d78eb2ee474cfe99d2d3b5fae11e5"
ROOT="$HOME/llm-workspace/finetuning"
```

BF16 서버:

```bash
vllm serve "$BASE" --served-model-name base-bf16 \
  --dtype bfloat16 --enable-lora \
  --lora-modules "lora-e1=$ROOT/results/lora_b8/checkpoints/checkpoint-69" \
  --max-lora-rank 16 --max-loras 1 --max-model-len 2048 \
  --gpu-memory-utilization 0.65 --host 127.0.0.1 --port 8000
```

NF4 서버 (BF16 서버 종료 후 동일 포트에서 실행):

```bash
python -m pip install --no-deps bitsandbytes==0.46.1
python -m pip check
vllm serve "$BASE" --served-model-name base-nf4 \
  --dtype bfloat16 --quantization bitsandbytes --load-format bitsandbytes \
  --enable-lora \
  --lora-modules "qlora-e1=$ROOT/results/qlora_b8/checkpoints/checkpoint-69" \
  --max-lora-rank 16 --max-loras 1 --max-model-len 2048 \
  --gpu-memory-utilization 0.65 --host 127.0.0.1 --port 8000
```

별도 터미널에서 API 및 벤치마크 실행:

```bash
cd ~/llm-workspace/finetuning
source ~/llm-workspace/.venv/bin/activate
curl -s http://localhost:8000/v1/models | python -m json.tool
# BF16 서버에서
python scripts/benchmark_lora_serving.py
# NF4 서버에서
sed -e 's/base-bf16/base-nf4/g' -e 's/lora-e1/qlora-e1/g' \
    -e 's/lora_serving_benchmark.json/qlora_serving_benchmark.json/g' \
    scripts/benchmark_lora_serving.py > scripts/benchmark_qlora_serving.py
python scripts/benchmark_qlora_serving.py
```

## 원본 실험 산출물

| 경로 (finetuning 작업공간 기준) | 내용 |
|---|---|
| `configs/sft_base_snapshot.json` | 고정 Base revision |
| `results/{lora_b8,qlora_b8}/experiment.json` | 학습 설정 및 데이터 해시 |
| `results/{lora_b8,qlora_b8}/loss_history.json` | 학습·검증 Loss history |
| `results/{lora_b8,qlora_b8}/metrics.json` | 학습 시간·메모리 |
| `results/{lora_b8,qlora_b8}/checkpoints/checkpoint-{69,138,207}/` | Epoch별 Adapter 및 설정 |
| `adapters/{lora_b8,qlora_b8}/` | 최종 Adapter |
| `results/generation_test/{model}/` | `experiment.json`, `metrics.json`, `predictions.jsonl` |
| `results/generation_test/comparison.json` | 전체 생성 평가 집계 |
| `results/lora_serving_benchmark.json` | BF16 Serving 요청별 지표 및 집계 |
| `results/qlora_serving_benchmark.json` | NF4 Serving 요청별 지표 및 집계 |

생성 평가 ZIP 및 NF4 서버 초기화 로그는 원본을 확인했으며, 학습과 Serving의 요약 수치는 기록된 실행 출력 기준이다. BF16 초기화 상세 로그 및 Serving 요청별 JSON 원본은 이 문서 작성에 제공되지 않았다.

## Base·Adapter 공통 범용 평가 환경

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

| 설정 | BF16 서버 | NF4 서버 |
|---|---|---|
| Base | `unsloth/Qwen2.5-1.5B-Instruct` revision `b2e27ed8774d78eb2ee474cfe99d2d3b5fae11e5` | 동일 |
| dtype / quantization / load-format | BF16 / 없음 / auto | BF16 / bitsandbytes / bitsandbytes |
| Base ID | `base-bf16` | `base-nf4` |
| Adapter ID | `lora-e1`, `lora-e3` | `qlora-e1`, `qlora-e3` |
| Checkpoint | `lora_b8/checkpoints/checkpoint-{69,207}` | `qlora_b8/checkpoints/checkpoint-{69,207}` |
| Max lora rank / max loras / max cpu loras | 16 / 1 / 2 | 동일 |
| Max model len / max num seqs | 2048 / 1 | 동일 |
| Max num batched tokens / GPU utilization | 2048 / 0.65 | 동일 |
| Prefix caching / CUDA Graph | 활성 / 활성 | 동일 |
| Weight / KV Cache / Graph (GiB) | 2.9216 / 4.73 / 0.66 | 1.1879 / 6.43 / 0.71 |
| KV Cache tokens | 176,960 | 240,912 |

두 서버는 순차 실행했다. 기존 C1/C8 성능 실험과 별도이며 C1 품질 평가에서 E1·E3을 등록했다. 서버 로그의 모델 로딩 및 캐시 값은 전체 GPU 실측값이 아니다.

```bash
source ~/llm-workspace/.venv/bin/activate
unset PYTHONPATH
BASE="$HOME/.cache/huggingface/hub/models--unsloth--Qwen2.5-1.5B-Instruct/snapshots/b2e27ed8774d78eb2ee474cfe99d2d3b5fae11e5"
ROOT="$HOME/llm-workspace/finetuning"
# BF16
vllm serve "$BASE" --served-model-name base-bf16 --dtype bfloat16 \
  --enable-lora --lora-modules "lora-e1=$ROOT/results/lora_b8/checkpoints/checkpoint-69" \
  "lora-e3=$ROOT/results/lora_b8/checkpoints/checkpoint-207" \
  --max-lora-rank 16 --max-loras 1 --max-cpu-loras 2 --max-model-len 2048 \
  --max-num-seqs 1 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.65 --host 127.0.0.1 --port 8000
# NF4 (BF16 종료 후, 같은 환경)
vllm serve "$BASE" --served-model-name base-nf4 --dtype bfloat16 \
  --quantization bitsandbytes --load-format bitsandbytes \
  --enable-lora --lora-modules "qlora-e1=$ROOT/results/qlora_b8/checkpoints/checkpoint-69" \
  "qlora-e3=$ROOT/results/qlora_b8/checkpoints/checkpoint-207" \
  --max-lora-rank 16 --max-loras 1 --max-cpu-loras 2 --max-model-len 2048 \
  --max-num-seqs 1 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.65 --host 127.0.0.1 --port 8000
```

각 서버가 활성화된 동안 별도 클라이언트에서 해당 모델만 실행한다. 기존 원본 파일을 덮어쓰지 않는 재현 작업공간을 사용한다.

```bash
cd ~/llm-workspace/model-routing
# BF16 서버
for model in base-bf16 lora-e1 lora-e3; do
  python scripts/benchmark_common_quality.py --stage stage7 --model "$model" || break
done
# NF4 서버
for model in base-nf4 qlora-e1 qlora-e3; do
  python scripts/benchmark_common_quality.py --stage stage7 --model "$model" || break
done
python scripts/benchmark_common_quality.py --stage stage7 --summary
```

원본: `../model-routing/results/stage7_bf16_server.log`, `stage7_nf4_server.log`, `supplemental_quality/stage7/`.
