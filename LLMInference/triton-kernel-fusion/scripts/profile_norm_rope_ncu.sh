#!/usr/bin/env bash
# RMSNorm + RoPE의 DRAM 접근량과 GPU 커널 실행 시간을 측정한다.
# 기존 Python 프로파일링 구현을 재사용하고 Nsight Compute 결과를 CSV로 추출한다.
set -euo pipefail

# 프로젝트 루트에서 기존 가상환경을 활성화한 상태로 실행한다.
script="scripts/benchmark_norm_rope.py"
output="results/ncu_norm_rope"
metrics="dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum"

if [[ ! -f "$script" || -z "${VIRTUAL_ENV:-}" ]]; then
    echo '오류: 프로젝트 루트에서 기존 가상환경을 활성화한 후 실행하세요.' >&2
    exit 1
fi
command -v ncu >/dev/null
mkdir -p "$output"

# 기존 수치 검증에서 사용한 정밀도 변환 보존 설정을 유지한다.
export TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1

# 두 입력 크기와 두 구현을 각각 3회 프로파일링한다.
for m in 1 4096; do
    for method in triton_unfused_prealloc triton_fused_prealloc; do
        base="$output/M${m}_${method}"
        # 이미 생성된 원본 리포트는 덮어쓰지 않는다.
        if [[ ! -s "${base}.ncu-rep" ]]; then
            ncu --profile-from-start off \
                --metrics "$metrics" \
                --export "$base" \
                python "$script" --mode profile --dtype bfloat16 \
                    --rows "$m" --method "$method" --repeats 3 \
                2>&1 | tee -a "${base}.log"
        else
            echo "기존 리포트 재사용: ${base}.ncu-rep"
        fi
        # 리포트가 생성되지 않으면 실패 처리하고 다음 측정으로 넘어가지 않는다.
        [[ -s "${base}.ncu-rep" ]]
        # CSV 추출 성공 후에만 결과 파일로 이동한다.
        ncu --import "${base}.ncu-rep" --page raw --csv \
            --print-units base > "${base}.csv.tmp"
        mv "${base}.csv.tmp" "${base}.csv"
    done
done

echo '프로파일링 및 CSV 추출 완료:'
ls -l "$output"/*.csv
