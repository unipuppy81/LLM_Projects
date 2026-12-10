# 실험 환경 및 재현 설정

## 하드웨어 및 소프트웨어

| 항목 | 설정 |
|---|---|
| Host / Guest | Windows / WSL2 Ubuntu-22.04 |
| GPU | RTX 3080 Ti 12 GiB, CC 8.6 |
| GPU 전력 제한 | 측정 스냅샷 200 W |
| NVIDIA-SMI / KMD / CUDA UMD | 610.57.01 / 610.88 / 13.3 |
| Python | 3.10, `~/llm-workspace/.venv` |
| vLLM | 0.10.2 V1, editable |
| PyTorch | 2.8.0+cu128 (기존 환경 기록) |
| datasets | 3.6.0 |
| Docker | Desktop 29.9.3 엔진, Linux x86_64 |
| 채점 이미지 | `python:3.12-slim` |
| 이미지 ID | `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` |

## 모델 및 고정 데이터

| 모델 | Repo | Snapshot revision | Port |
| --- | --- | --- | --- |
| 1.5B | Qwen/Qwen2.5-1.5B-Instruct-AWQ | 3ecffa0ceb27851800f45519bab9c457a04405e1 | 8001 |
| 3B | Qwen/Qwen2.5-3B-Instruct-AWQ | 3559b226e8ce77211e2c1bd7ddfb7686fec4d6dd | 8002 |
| 7B | Qwen/Qwen2.5-7B-Instruct-AWQ | b25037543e9394b818fdfca67ab2a00ecc7dd641 | 8003 |

모델은 FP16 연산, AWQ 가중치 양자화로 실행했다. 서버 로그에 AWQ-Marlin 사용 가능 안내가 있으나 비교를 위해 AWQ를 명시했다.

| 데이터셋 | Revision | Calibration | Test |
|---|---|---:|---:|
| TIGER-Lab/MMLU-Pro | `3373e0b32277875b8db2aa555a333b78a08477ea` | Validation 28 (분야별 2) | Test 70 (분야별 5) |
| openai/openai_humaneval | `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` | Test 중 최종 표본 제외 10 | Test 20 |

Seed 42, HumanEval calibration seed 43. 128문항의 ID 및 prompt 중복이 분할 간 없다. 입력+생성 한도 최대 1,079 tokens. 파일 `data/mmlu_humaneval_routing.json` SHA-256: `d4809bcc284a91f23b1324c09fc2aaffae23c660536de549878755a9089032a9`. 기존 ModelEvaluation과 동일 표본 추출 구현을 사용하나 과거 원본 표본과 해시 일치는 별도 검증 대상이다.

## 평가 및 계측

| 항목 | 설정 |
|---|---|
| 프롬프트 | 기존 ModelEvaluation의 zero-shot prompt 함수 |
| Decoding | temperature 0, top_p 1, top_k -1, repetition_penalty 1, seed 42 |
| 품질 출력 한도 | MMLU-Pro 32 / HumanEval 512, EOS 허용 |
| MMLU-Pro 채점 | 기존 선택지 추출 및 공식 정답 비교; 미추출 오답 |
| HumanEval | 문항당 1회 생성, 기존 Docker 격리 테스트, 내부 5초 제한 |
| 고정 길이 성능 | Calibration MMLU-Pro 16문항, 128 tokens 강제, C1/C8, 조건별 warmup |
| Live 품질 | 동일 Test 90문항, C1, 양 조건 동일 HTTP Proxy |
| Live 부하 | Calibration에서 8+8문항, C1/C2/C4, 16요청/조건, EOS 허용 |

TTFT는 첫 non-empty SSE content, TPOT는 첫·마지막 content 시각 차이/(completion_tokens−1), E2E는 SSE 종료까지의 클라이언트 시간이다. TPOT 0은 청크 묶음 및 EOS 계측 영향을 받는다. P95는 nearest-rank이며 16문항이면 최댓값이다. Throughput은 output tokens/wall time; HumanEval Docker 채점 시간은 E2E 제외. VRAM은 nvidia-smi 전체 GPU 스냅샷이다.

## 서버 설정

| 항목 | 개별 3종 | Live 7B | Live 1.5B |
|---|---:|---:|---:|
| max-model-len | 2048 | 2048 | 2048 |
| max-num-seqs | 8 | 2 | 2 |
| max-num-batched-tokens | 기본값 | 2048 | 512 |
| gpu-memory-utilization | 0.65 | 0.56 | 0.20 |
| kv-cache-memory-bytes | 자동 | 자동 | 268435456 |
| CUDA Graph | 활성 | 비활성 | 비활성 |
| Prefix caching / chunked prefill | 활성 | 활성 | 활성 |

Live 최초 1.5B 자동 KV 할당은 −1.08 GiB로 실패했다. 성공 구성은 KV cache 256 MiB 직접 지정, batched tokens 512, eager 모드다. Live Router는 127.0.0.1:8010에서 `X-Routing-Task`를 받고 SSE를 전달한다.

## 재현 명령

작업공간 `~/llm-workspace/model-routing`에서 실행한다. `configs/models.json` 경로는 실행 호스트에 맞춰야 한다. 완료 결과 파일은 보존하고 별도 작업공간에서 재실행한다.

```bash
source ~/llm-workspace/.venv/bin/activate
unset PYTHONPATH
cd ~/llm-workspace/model-routing
python scripts/benchmark_mmlu_humaneval_routing.py --prepare
python scripts/benchmark_mmlu_humaneval_routing.py --self-test
# 각 모델 서버를 한 번에 하나씩 실행 (small/medium/large, 8001/8002/8003)
SIZE=1.5B; NAME=small; PORT=8001
MODEL=$(python -c "import json; print(json.load(open('configs/models.json'))['$SIZE']['path'])")
vllm serve "$MODEL" --served-model-name "$NAME" --dtype float16 --quantization awq --max-model-len 2048 --max-num-seqs 8 --gpu-memory-utilization 0.65 --host 127.0.0.1 --port "$PORT"
# 별도 터미널에서 NAME을 해당 모델 ID로 설정
python scripts/benchmark_mmlu_humaneval_routing.py --model "$NAME"
python scripts/benchmark_mmlu_humaneval_routing.py --performance "$NAME"
# 세 모델 결과가 확보된 상태
python scripts/benchmark_mmlu_humaneval_routing.py --summary
python scripts/evaluate_routing_extensions.py --offline
```

Live 서버는 위 표에 맞춰 7B부터 실행하고 1.5B를 추가 실행한다. 각각 별도 터미널에서 `--enforce-eager`와 해당 메모리 설정을 지정한다. 이후 별도 터미널에서:

```bash
python scripts/live_model_router.py --serve
# 클라이언트 터미널
python scripts/live_model_router.py --smoke
python scripts/live_model_router.py --benchmark large
python scripts/live_model_router.py --benchmark router
python scripts/live_model_router.py --summary
python scripts/evaluate_routing_extensions.py --load
```
