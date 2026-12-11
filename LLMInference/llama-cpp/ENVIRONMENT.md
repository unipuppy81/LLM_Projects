# 실험 환경 및 설정 — 200 W FP16·BF16 비교

## 실행 환경

| 항목 | 설정 |
|---|---|
| OS | Windows 호스트 / WSL2 Ubuntu 22.04 |
| GPU | NVIDIA GeForce RTX 3080 Ti, 12 GiB VRAM |
| CUDA Compute Capability | 8.6 (Ampere, sm_86) |
| GPU 전력 제한 | 200 W |
| 기본 Power Limit | 350 W (Windows에서 조회) |
| CUDA Toolkit | 12.8, nvcc 12.8.93 (기존 빌드 설정) |
| llama.cpp | b7100, `c49daff5baf34cabe41b70f99cc42a9dec87c8ae` |
| 빌드 유형 | RelWithDebInfo |
| CUDA Backend | ON |
| CUDA Graphs | OFF |
| CUDA Architecture | 86 |
| Flash Attention | OFF |
| 가중치 | Qwen2.5-1.5B-Instruct, FP16 / BF16 GGUF |
| 모델 크기 | 각 2.88 GiB, 1.54 B parameters (벤치마크 출력) |
| KV Cache | K: FP16, V: FP16 |
| GPU Layer 설정 | `-ngl 99` |
| CPU Thread 설정 | `-t 14` |
| Batch / Microbatch | 512 / 512 |

GPU 종류, CC, 빌드 축약 SHA, 모델 크기, `ngl`, batch는 원본 벤치마크 로그에 나타난다. Power Limit는 모든 GPU CSV에서 검증했다. 나머지 빌드·모델 설정은 동일 실행 환경을 구성할 때의 설정이며, 이번 측정에서 드라이버 버전·CUDA Toolkit 버전을 별도로 다시 수집하지 않았다.

## 모델 및 소스 재현 정보

- 소스: [ggml-org/llama.cpp b7100](https://github.com/ggml-org/llama.cpp/tree/c49daff5baf34cabe41b70f99cc42a9dec87c8ae)
- 원본 모델: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)
- 모델 파일: `qwen2.5-1.5b-f16.gguf`, `qwen2.5-1.5b-bf16.gguf`
- GGUF SHA-256 (변환 당시 기록값; 이번 수집에서 재해시하지 않음):
  - FP16: `e17dc0c9a36c393a79cd00ba0d5409bda7e599e0cce52465f09131fd30100ba2`
  - BF16: `518bf0ded551089ef94fc71ee3a18b81010bbf2147103a567d54ec850615d2cd`

## 벤치마크 설정

| Workload | `-p` | `-n` | `-r` | 설명 |
|---|---:|---:|---:|---|
| Prefill (`pp512`) | 512 | 0 | 400 | 독립 프롬프트 처리 |
| Decode (`tg128`) | 0 | 128 | 20 | 독립 토큰 생성 |

기본 Warmup을 유지한다. `tg128`은 별도 프롬프트가 없는 합성 생성 벤치마크로, 실제 서비스의 TTFT·E2E latency·생성 품질을 측정하는 것은 아니다. 두 정밀도에서 같은 파라미터를 사용한다.

## 측정 절차

Windows 관리자 PowerShell에서 전력 제한을 적용한다.

```powershell
nvidia-smi -pl 200
nvidia-smi --query-gpu=power.limit,power.default_limit --format=csv
```

WSL의 기존 llama.cpp 소스 디렉터리에서 아래와 같은 방식으로 측정했다. 재현 명령의 저장 경로는 원본 덮어쓰기를 피하기 위해 `telemetry_reproduce_200w`로 분리한다.

```bash
cd ~/llm-workspace/llama-cpp/source
set -o pipefail
out=../results/telemetry_reproduce_200w
mkdir -p "$out"
for dtype in f16 bf16; do
  for phase in pp512 tg128; do
    if [ "$phase" = pp512 ]; then p=512; n=0; r=400
    else p=0; n=128; r=20; fi
    name="${dtype}_${phase}"
    nvidia-smi \
      --query-gpu=timestamp,memory.used,power.draw,power.limit,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu \
      --format=csv,nounits -lms 100 > "$out/${name}_gpu.csv" &
    monitor_pid=$!
    sleep 3
    ./build/bin/llama-bench \
      -m "../models/qwen2.5-1.5b-${dtype}.gguf" \
      -p "$p" -n "$n" -ngl 99 -b 512 -ub 512 \
      -ctk f16 -ctv f16 -fa 0 -t 14 -r "$r" \
      2>&1 | tee "$out/${name}_bench.log"
    status=$?
    kill "$monitor_pid"
    wait "$monitor_pid" 2>/dev/null
    [ "$status" -eq 0 ] || break 2
    sleep 10
  done
done
nvidia-smi --query-gpu=power.limit --format=csv
```

## 수집 및 집계 기준

- 샘플링: 100 ms 요청 간격. 원본 행 순서를 유지한다. 파일별 실제 인접 Timestamp 차이의 중앙값은 111~112 ms다.
- 초기 유휴 구간: 벤치마크 시작 전 3초 대기. Idle VRAM은 첫 20개 표본의 중앙값으로 정의한다.
- 부하 표본: VRAM이 해당 조건의 Idle보다 2,500 MiB 이상 증가하고 GPU Utilization이 80% 이상인 행. 초기화·종료 및 저부하 구간을 배제하기 위해 분석에서 정한 경험적 필터다. 정확한 커널 실행 경계와 같지는 않다.
- 평균 전력, 활용률, SM/Memory Clock은 부하 표본의 산술평균. Peak VRAM·최대 전력·최고 온도는 전체 표본의 최댓값.
- 처리량 및 표준편차는 `llama-bench` 출력값. 변동계수(CV)는 표준편차 / 평균 × 100.
- 추정 에너지 효율은 평균 처리량(tok/s) / 부하 평균 전력(W). 실제 추론 구간의 시간 적분값이 아니다.
- 데이터 유효성: Power Limit가 전 표본에서 200 W인지 검증하고, Timestamp 역행 횟수를 확인한다. Timestamp 보정이나 시간 적분은 하지 않는다.

GPU 모니터링은 프로세스 단독이 아니라 GPU 전체 상태를 관측한다. WSL의 측정 지원 범위와 센서 갱신 주기 때문에 표본이 실제 순간 전력과 일대일로 대응한다고 가정하지 않는다.
