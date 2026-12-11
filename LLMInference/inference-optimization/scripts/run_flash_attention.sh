#!/usr/bin/env bash
# Run from llama.cpp source directory. New output only.
set -euo pipefail
out=${1:-../results/flash_attention_reproduction}
mkdir -p "$out"
if compgen -G "$out/*.json" >/dev/null; then echo "Output already exists: $out" >&2; exit 1; fi
monitor_pid=''
cleanup() { if [[ -n "$monitor_pid" ]]; then kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; monitor_pid=''; fi; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
run() {
  local name=$1 p=$2 n=$3 d=$4 fa=$5 reps=$6
  nvidia-smi --query-gpu=timestamp,power.limit,memory.used,power.draw,utilization.gpu,clocks.sm,temperature.gpu --format=csv,nounits -lms 100 > "$out/${name}_gpu.csv" &
  monitor_pid=$!; sleep 2
  ./build/bin/llama-bench -m ../models/qwen2.5-1.5b-f16.gguf -p "$p" -n "$n" -d "$d" -ngl 99 -b 512 -ub 512 -ctk f16 -ctv f16 -fa "$fa" -t 14 -r "$reps" -o json -oe md > "$out/${name}.json" 2> >(tee "$out/${name}.log" >&2)
  cleanup; sleep 5
}
for p in 512 2048 8192 16384; do
  reps=10; [[ $p != 8192 ]] || reps=5
  for fa in 0 1; do run "pp${p}_fa${fa}" "$p" 0 0 "$fa" "$reps"; done
done
for d in 0 512 2048 8192 16384; do
  for fa in 0 1; do run "tg128_d${d}_fa${fa}" 0 128 "$d" "$fa" 10; done
done
