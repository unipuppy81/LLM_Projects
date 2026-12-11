"""Nsight Systems로 단일 Granite MoE 블록의 Top-K별 커널 실행을 추적한다.

일반 실행은 Nsight 수집 및 통계 추출을 자동화한다.
--stats-only는 기존 리포트에서 통계만 추출하며, --capture는 내부 수집용이다.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

# 기존 Top-K 벤치마크와 동일한 cuBLAS 설정을 유지한다.
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

ROWS = (1, 512)
TOPK = (1, 8, 32)
METHODS = ('transformers', 'direct_sparse')
LAYER = 1
WARMUP = 10
REPEATS = 10


def capture(output):
    """기존 구현과 고정 입력을 재사용하고 워밍업 이후만 수집한다."""
    import torch
    import torch.cuda.profiler
    import transformers
    from transformers import AutoModelForCausalLM
    from benchmark_moe_topk import sparse_moe, MODEL, REVISION, DEVICE

    if transformers.__version__ != '4.57.3' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('기존 Transformers 4.57.3 및 CUDA BF16 환경이 필요합니다.')
    torch.use_deterministic_algorithms(False)
    with torch.inference_mode():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation='sdpa',
            trust_remote_code=False, use_safetensors=True).to(DEVICE).eval()
        block = model.model.layers[LAYER].block_sparse_moe
        original_k = block.router.top_k
        hidden = block.input_size
        del model
        torch.cuda.empty_cache()
        # 원래 벤치마크의 난수 소비 순서를 보존하여 같은 M의 입력을 재현한다.
        rng = torch.Generator(device='cpu').manual_seed(42)
        inputs = {}
        for m in (1, 16, 128, 512):
            x = torch.randn((1, m, hidden), generator=rng)
            if m in ROWS:
                inputs[m] = x.to(device=DEVICE, dtype=torch.bfloat16)
        cases = []
        def run(x, k, method):
            block.router.top_k = k
            return block(x) if method == 'transformers' else sparse_moe(block, x, k)

        try:
            for m in ROWS:
                for k in TOPK:
                    for method in METHODS:
                        for _ in range(WARMUP):
                            run(inputs[m], k, method)
                        torch.cuda.synchronize()
                        cases.append(dict(rows=m, topk=k, method=method,
                                          nvtx=f'M{m}_K{k}_{method}', repeats=REPEATS))
            metadata = dict(model=MODEL, revision=REVISION, layer=LAYER,
                            torch_version=torch.__version__, transformers_version=transformers.__version__,
                            device=torch.cuda.get_device_name(0), dtype='bfloat16',
                            seed=42, warmup=WARMUP, repeats=REPEATS, rows=ROWS, topk=TOPK,
                            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                            cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                            scope='single trained MoE block; no full-model generation', cases=cases)
            (output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            try:
                for case in cases:
                    torch.cuda.nvtx.range_push(case['nvtx'])
                    try:
                        for _ in range(REPEATS):
                            run(inputs[case['rows']], case['topk'], case['method'])
                        torch.cuda.synchronize()
                    finally:
                        torch.cuda.nvtx.range_pop()
            finally:
                torch.cuda.profiler.stop()
        finally:
            block.router.top_k = original_k
        print(f'Profiling complete: {len(cases)} cases, {REPEATS} calls per case', flush=True)


def run_logged(command, logfile):
    """명령 출력을 터미널과 로그에 동시에 기록하고 실패를 전파한다."""
    with logfile.open('x', encoding='utf-8') as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            status = proc.wait()
        if status:
            raise subprocess.CalledProcessError(status, command)


def main():
    """기존 결과를 보존하고 한 번의 명령으로 리포트 및 통계를 생성한다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('results/topk_profile'))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--capture', action='store_true', help=argparse.SUPPRESS)
    modes.add_argument('--stats-only', action='store_true', help='기존 리포트에서 통계만 추출')
    args = p.parse_args()
    output = args.output.resolve()
    if args.capture:
        capture(output)
        return
    nsys = shutil.which('nsys')
    if not nsys:
        raise RuntimeError('PATH에서 nsys를 찾지 못했습니다.')
    prefix = output / 'moe_topk'
    report = prefix.with_suffix('.nsys-rep')
    stats_cmd = [nsys, 'stats', '--report', 'cuda_gpu_kern_sum,cuda_api_sum,nvtx_gpu_proj_sum',
                 str(report)]
    # 수집을 다시 실행하지 않고 기존 리포트의 통계만 복구한다.
    if args.stats_only:
        if not report.is_file() or report.stat().st_size == 0:
            raise FileNotFoundError(f'유효한 리포트 파일이 없습니다: {report}')
        run_logged(stats_cmd, output / 'stats.log')
        print(f'Output: {output}')
        return
    output.mkdir(parents=True, exist_ok=False)
    profile_cmd = [nsys, 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
                   '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                   '--kill=none', '-o', str(prefix), sys.executable,
                   str(Path(__file__).resolve()), '--capture', '--output', str(output)]
    (output / 'commands.json').write_text(json.dumps({'profile': profile_cmd, 'stats': stats_cmd}, indent=2), encoding='utf-8')
    run_logged(profile_cmd, output / 'profile.log')
    run_logged(stats_cmd, output / 'stats.log')
    print(f'Output: {output}')


if __name__ == '__main__':
    main()
