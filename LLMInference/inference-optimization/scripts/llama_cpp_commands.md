# 실행 명령 및 소스 변경

아래 명령은 실제 측정 설정을 재현하기 위한 기록이다. llama.cpp 명령은 `~/llm-workspace/llama-cpp/source`에서 실행한다. 실험 실행 스크립트 및 명령은 WSL의 기존 빌드와 모델 파일을 사용한다. 출력은 별도의 디렉터리에 저장한다.

## 타이머 및 서버 설정 변경

`tools/llama-bench/llama-bench.cpp`의 `get_time_ns()`에서 다음 한 줄을 변경했다.

```diff
- using clock = std::chrono::high_resolution_clock;
+ using clock = std::chrono::steady_clock;
```

`tools/server/server.cpp`의 main 함수에서 Baseline 설정 자동 변경 분기를 제거했다.

```diff
- if (params.n_parallel == 1 && params.kv_unified == false && !params.has_speculative()) {
-     LOG_WRN("%s: setting n_parallel = 4 and kv_unified = true (add -kvu to disable this)\n", __func__);
-     params.n_parallel = 4;
-     params.kv_unified = true;
- }
+ // Preserve explicit benchmark settings.
```

```bash
cmake --build build --target llama-bench -j 3
cmake --build build --target llama-server -j 3
```

소스: [llama-bench.cpp](https://github.com/ggml-org/llama.cpp/blob/c49daff5baf34cabe41b70f99cc42a9dec87c8ae/tools/llama-bench/llama-bench.cpp#L35), [server.cpp](https://github.com/ggml-org/llama.cpp/blob/c49daff5baf34cabe41b70f99cc42a9dec87c8ae/tools/server/server.cpp#L5517). CUDA 연산 코드는 수정하지 않았다.

## FlashAttention

```bash
# Prefill 예시 (8192는 원본 측정에서 -r 5)
./build/bin/llama-bench -m ../models/qwen2.5-1.5b-f16.gguf \
  -p 16384 -n 0 -ngl 99 -b 512 -ub 512 -ctk f16 -ctv f16 \
  -fa 1 -t 14 -r 10 -o json -oe md
# Decode 예시
./build/bin/llama-bench -m ../models/qwen2.5-1.5b-f16.gguf \
  -p 0 -n 128 -d 8192 -ngl 99 -b 512 -ub 512 -ctk f16 -ctv f16 \
  -fa 1 -t 14 -r 10 -o json -oe md
```

전체 조건은 `scripts/run_flash_attention.sh` 참조. 원래 측정과 달리 재현 실행에서는 모든 조건을 현재 타이머로 실행한다.

```bash
NSYS=/opt/nvidia/nsight-systems/2025.6.3/bin/nsys
# Prefill/Decode 각각 FA 0, 1을 비교; 출력 이름은 조건별 지정
"$NSYS" profile --trace=cuda,nvtx,cublas --sample=none --cpuctxsw=none \
  --force-overwrite=true -o prefill_fa1 \
  ./build/bin/llama-bench -m ../models/qwen2.5-1.5b-f16.gguf \
  -p 8192 -n 0 -d 0 -ngl 99 -b 512 -ub 512 -ctk f16 -ctv f16 -fa 1 -t 14 -r 3
"$NSYS" stats --report cuda_gpu_kern_sum --format csv --output prefill_fa1 prefill_fa1.nsys-rep
```

Decode profiling은 `-p 0 -n 128 -d 8192`로 변경한다.

## vLLM Prefix Caching

서버 터미널에서 동일 환경의 `.venv`를 활성화한다.

```bash
MODEL=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306', local_files_only=True))")
VLLM_USE_V1=1 python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name qwen-prefix --dtype float16 \
  --max-model-len 16640 --gpu-memory-utilization 0.70 \
  --max-num-seqs 1 --max-num-batched-tokens 512 --block-size 16 \
  --enforce-eager --no-enable-prefix-caching --host 127.0.0.1 --port 8000
```

클라이언트에서 `python scripts/benchmark_prefix_cache.py --mode off --out results_reproduction/prefix_caching` 실행. 서버를 종료하고 `--no-enable-prefix-caching` 대신 `--enable-prefix-caching`으로 재기동한 후 `--mode on`으로 측정한다.

## Speculative Decoding

llama.cpp source 디렉터리에서 패키지 내 스크립트 경로를 지정한다.

```bash
python /path/to/scripts/benchmark_speculative.py --out ../results/speculative_reproduction
```

Baseline 전용 실행은 `benchmark_speculative_baseline.py --out ../results/speculative_baseline_reproduction`으로 수행한다. 실제 실험은 원래 Draft 측정 후 서버 설정을 수정하여 Baseline만 재측정했다.
