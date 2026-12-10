# Experiment Environment

## 하드웨어 및 소프트웨어

| 항목 | 설정 |
|---|---|
| CPU | Intel Core i7-14700 |
| GPU | NVIDIA GeForce RTX 3080 Ti, 12 GiB, Compute Capability 8.6 |
| OS | WSL2 Ubuntu 22.04 |
| CUDA Toolkit (llama.cpp 빌드) | 12.8 |
| llama.cpp | b7100, `c49daff5baf34cabe41b70f99cc42a9dec87c8ae` |
| vLLM | 0.10.2, V1 engine |
| Nsight Systems | 2025.6.3 |

CPU/GPU는 벤치마크 JSON, 엔진 및 서버 설정은 원본 로그에서 확인했다. OS·CUDA 빌드 환경은 동일 작업 환경에서 확인된 설정이다.

## 모델

| 항목 | Target | Draft |
|---|---|---|
| Hugging Face 모델 | Qwen/Qwen2.5-1.5B-Instruct | Qwen/Qwen2.5-0.5B-Instruct |
| Snapshot | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `7ae557604adf67be50417f59c2c2f167def9a775` |
| llama.cpp 파일 | `qwen2.5-1.5b-f16.gguf` | `qwen2.5-0.5b-f16.gguf` |
| 정밀도 | FP16 GGUF | FP16 GGUF |
| 레이어 | 28 | 24 |
| Hidden size | 1536 | 896 |
| Attention heads / KV heads | 12 / 2 | 14 / 2 |
| 기본 context | 32768 | 32768 |
| GGUF SHA-256 | `e17dc0c9a36c393a79cd00ba0d5409bda7e599e0cce52465f09131fd30100ba2` | `5faa8f06848d0b07963cd8578ffdd3979669184137d8a2b8dc595adaf2b35ee2` |

vLLM은 동일 Target HF snapshot을 `--dtype float16`으로 적재한다. GGUF는 `convert_hf_to_gguf.py --outtype f16`으로 변환했으며 일부 norm/bias 텐서는 FP32다. 모델 가중치는 패키지에 포함하지 않는다.

## FlashAttention

- `llama-bench`: CUDA, `-ngl 99 -b 512 -ub 512 -ctk f16 -ctv f16 -t 14`, `-fa 0/1`.
- Prefill: `-p 512/2048/8192/16384 -n 0`; 8192는 조건별 5회, 나머지는 10회. Decode: `-p 0 -n 128 -d 0/512/2048/8192/16384`, 각각 10회. `-d`는 측정 시작 전 KV depth를 준비하고 초기 Prefill 시간을 측정 구간에서 제외한다.
- GPU 모니터링: `nvidia-smi --query-gpu=timestamp,power.limit,memory.used,power.draw,utilization.gpu,clocks.sm,temperature.gpu --format=csv,nounits -lms 100`. GPU 전체 자원 사용량의 표본이며 정확한 타이머 구간과 동기화되지 않는다.
- `llama-bench`의 `high_resolution_clock`을 `steady_clock`으로 변경한 뒤 512/2048/16384 Prefill 및 Decode를 측정했다. 8192 Prefill은 원래 타이머를 사용한 정상 측정이다. 원본 JSON의 실행 시간 범위와 반복 횟수를 확인했다.
- Nsight Systems: 8192 Prefill 및 8192 초기 depth의 128-token Decode, 각각 FA OFF/ON 3회; `--trace=cuda,nvtx,cublas --sample=none --cpuctxsw=none`. `cuda_gpu_kern_sum` CSV에서 이름별 Kernel 시간과 호출 수 집계. 초기화, warmup, KV 준비/복원을 포함한 전체 프로세스 추적이다.

소스 변경과 실행 명령은 [scripts/llama_cpp_commands.md](scripts/llama_cpp_commands.md)에 기록했다.

## Prefix Caching

| 항목 | 설정 |
|---|---|
| API | `/v1/completions`, stream=true, usage 포함 |
| 엔진 | vLLM V1, eager, chunked prefill |
| max model len | 16640 |
| max num seqs | 1 |
| max num batched tokens | 512 |
| block size | 16 |
| GPU memory utilization | 0.70 |
| Prefix 길이 | 512, 2048, 8192, 16384 |
| Suffix 길이 | 64 |
| 생성 길이 | 1, temperature=0, ignore_eos=true |
| 측정 | 각 길이 10쌍, 모드별 80개 요청 |

토큰 ID를 직접 전달하여 입력 길이를 고정한다. seed=42로 생성하며 각 쌍의 첫 토큰을 고유하게 설정하고 동일 Prefix 뒤에 서로 다른 Suffix를 붙인다. 모드별 4개 warmup 요청은 집계에서 제외한다. TTFT는 클라이언트 `perf_counter_ns`에서 첫 nonempty text 또는 종료 이벤트까지의 시간, E2E는 SSE 종료까지의 시간이다. `/metrics` 카운터 전후 차이로 전체 조회·적중 토큰을 계산한다.

실행 스크립트: `scripts/benchmark_prefix_cache.py`. 서버 실행 설정은 `scripts/llama_cpp_commands.md`의 vLLM 절과 `results/prefix_caching/server_*.log` 참조.

## Speculative Decoding

| 항목 | 설정 |
|---|---|
| 서버 | llama-server native `/completion`, nonstreaming |
| Target / Draft GPU layers | 99 / 99 |
| Context | 2048 (Target/Draft) |
| Batch / Microbatch | 512 / 512 |
| CPU threads | 14 |
| Slots / KV unified | 1 / false |
| FlashAttention | ON |
| Draft max / min | 4, 8, 16 / 0 |
| Sampling | temperature=0, top_k=1, seed=42 |
| 생성 요청 | 256 토큰, ignore_eos=true, cache_prompt=false, return_tokens=true |
| Prompt | 코드(merge sort), 가상 메모리 기술 설명, 번호 반복 패턴 |
| 반복 | 각 유형별 5회, 모드별 15개 측정 |

각 서버 기동 후 32-token warmup 1회를 제외한다. Baseline 서버가 기본 설정을 자동 변경하는 b7100 분기를 제거해 1 slot 및 kv_unified=false로 통일했다. 해당 분기는 Draft 모드에는 적용되지 않는다. 수정 Baseline 15개와 기존 Draft 45개를 최종 비교에 사용한다. 원본 명령 JSON 및 서버 로그를 보존했다. `predicted_n`은 서버 보고 수이며 실제 반환 토큰 배열 길이와 별도로 취급한다.

실행 코드: `scripts/benchmark_speculative.py`, `scripts/benchmark_speculative_baseline.py`. 소스 변경은 `scripts/llama_cpp_commands.md` 참조.
