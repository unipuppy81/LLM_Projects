"""실제 Granite 가중치로 단일 MoE 블록의 Top-K 및 직접 구현 성능을 비교한다."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM
from benchmark_moe import MODEL, REVISION, DEVICE, percentile, write_csv


@torch.inference_mode()
def sparse_moe(block, x, k):
    """Router, Expert별 그룹화, FFN, 가중 결합을 PyTorch로 직접 구현한다."""
    flat = x.reshape(-1, x.shape[-1])
    logits = F.linear(flat, block.router.layer.weight).float()
    values, experts = logits.topk(k, dim=1)
    weights = values.softmax(dim=1).to(flat.dtype).flatten()
    # 동일 Expert로 전달되는 토큰을 연속된 구간으로 그룹화한다.
    selected = experts.flatten()
    _, order = selected.sort()
    counts = torch.bincount(selected, minlength=block.router.num_experts).tolist()
    token_index = order.div(k, rounding_mode='trunc')
    dispatched = flat[token_index]
    outputs = []
    offset = 0
    for expert, count in enumerate(counts):
        # 미선택 Expert의 FFN은 실행하지 않는다.
        if count:
            z = F.linear(dispatched[offset:offset+count], block.input_linear.weight[expert])
            gate, up = z.chunk(2, dim=-1)
            outputs.append(F.linear(block.activation(gate) * up, block.output_linear.weight[expert]))
        offset += count
    expert_output = torch.cat(outputs, dim=0) * weights[order, None]
    combined = torch.zeros_like(flat).index_add(0, token_index, expert_output)
    return combined.reshape_as(x), logits


def dump(path, obj):
    """JSON 형식으로 원본 측정값을 저장한다."""
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


@torch.inference_mode()
def main():
    """동일 가중치와 고정 입력에서 K만 변경하고 구현별 시간을 측정한다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('results/topk'))
    p.add_argument('--layer', type=int, default=1)
    p.add_argument('--rows', nargs='+', type=int, default=[1, 16, 128, 512])
    p.add_argument('--topk', nargs='+', type=int, default=[1, 2, 4, 8, 16, 32])
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeats', type=int, default=30)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f'기존 결과 보존: {args.output}')
    if min(args.rows+args.topk+[args.warmup, args.repeats]) < 1 or len(set(args.rows)) != len(args.rows) or len(set(args.topk)) != len(args.topk):
        p.error('양의 정수와 중복되지 않는 조건을 사용해야 합니다.')
    if transformers.__version__ != '4.57.3' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Transformers 4.57.3 및 CUDA BF16 지원 환경이 필요합니다.')
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa', trust_remote_code=False,
        use_safetensors=True).to(DEVICE).eval()
    if not 0 <= args.layer < len(model.model.layers):
        p.error('레이어 범위를 확인하세요.')
    block = model.model.layers[args.layer].block_sparse_moe
    n_experts = block.router.num_experts
    original_k = block.router.top_k
    hidden = block.input_size
    if max(args.topk) > n_experts:
        p.error('Top-K는 전체 Expert 수 이하여야 합니다.')
    # 전체 모델은 측정 대상이 아니므로 선택한 블록만 GPU에 남긴다.
    del model
    torch.cuda.empty_cache()
    rng = torch.Generator(device='cpu').manual_seed(42)
    inputs = {m: torch.randn((1, m, hidden), generator=rng).to(device=DEVICE, dtype=torch.bfloat16) for m in args.rows}
    order_rng = random.Random(42)
    samples, checks, summaries, loads = [], [], [], []
    methods = ['transformers', 'direct_sparse']
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output/'metadata.json', dict(model=MODEL, revision=REVISION, layer=args.layer,
        dtype='bfloat16', device=torch.cuda.get_device_name(0), torch_version=torch.__version__,
        transformers_version=transformers.__version__, hidden_size=hidden, intermediate_size=block.hidden_size,
        experts=n_experts, original_topk=original_k, rows=args.rows, topk=args.topk,
        warmup=args.warmup, repeats=args.repeats, seed=42, inputs='fixed synthetic normal hidden states, same tensor per M across K and methods',
        validation_deterministic=True, timing_deterministic=False, cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
        tolerance=dict(atol=.01, rtol=.02), timing='host perf_counter_ns with CUDA synchronization before and after; includes routing, host count transfer, FFN, combine; excludes validation, input generation and model load',
        memory='PyTorch allocated bytes above pre-call baseline; excludes other blocks', scope='single trained MoE block, no language-model generation or quality evaluation'))
    try:
        for m, x in inputs.items():
            for k in args.topk:
                block.router.top_k = k
                def run(method):
                    return block(x) if method == 'transformers' else sparse_moe(block, x, k)
                # 먼저 결정적 모드에서 두 구현의 결과를 비교한다.
                torch.use_deterministic_algorithms(True)
                ref, logits_ref = run('transformers')
                actual, logits_actual = run('direct_sparse')
                delta = (ref.float()-actual.float())
                passed = bool(torch.equal(logits_ref, logits_actual) and torch.allclose(ref, actual, atol=.01, rtol=.02))
                ids = logits_ref.topk(k, dim=1).indices
                counts = torch.bincount(ids.flatten(), minlength=n_experts).cpu().tolist()
                assert sum(counts) == m*k and max(counts) <= m
                checks.append(dict(rows=m, topk=k, passed=passed, exact=bool(torch.equal(ref, actual)),
                    max_abs=float(delta.abs().max()), rmse=float(delta.square().mean().sqrt())))
                loads.extend(dict(rows=m, topk=k, expert=i, assignments=n) for i,n in enumerate(counts))
                del ref, actual, logits_ref, logits_actual, delta, ids
                # 실사용 기본 알고리즘으로 성능 측정한다. cuBLAS 환경변수는 동일하게 유지한다.
                torch.use_deterministic_algorithms(False)
                if not passed:
                    print(f'M={m} K={k} validation=FAIL; timing skipped', flush=True)
                    continue
                for _ in range(args.warmup):
                    for method in methods:
                        run(method)
                torch.cuda.synchronize()
                group = {method: [] for method in methods}
                for repeat in range(args.repeats):
                    order = methods.copy()
                    order_rng.shuffle(order)
                    for method in order:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        baseline = torch.cuda.memory_allocated()
                        start = time.perf_counter_ns()
                        out = run(method)
                        torch.cuda.synchronize()
                        elapsed = (time.perf_counter_ns()-start)/1e6
                        peak = torch.cuda.max_memory_allocated()-baseline
                        del out
                        row = dict(rows=m, topk=k, method=method, repeat=repeat, latency_ms=elapsed, incremental_peak_bytes=peak)
                        samples.append(row)
                        group[method].append(row)
                medians = {}
                for method, data in group.items():
                    vals = [r['latency_ms'] for r in data]
                    peaks = [r['incremental_peak_bytes'] for r in data]
                    medians[method] = statistics.median(vals)
                    summaries.append(dict(rows=m, topk=k, method=method, repeats=len(vals), mean_ms=statistics.mean(vals),
                        p50_ms=medians[method], p95_ms=percentile(vals,.95), peak_incremental_bytes=max(peaks),
                        active_experts=sum(n>0 for n in counts), assignments=m*k,
                        cv=statistics.pstdev(counts)/(m*k/n_experts)))
                print(f'M={m:4d} K={k:2d} PASS active={sum(n>0 for n in counts):2d} '
                      f'HF={medians["transformers"]:.3f} ms direct={medians["direct_sparse"]:.3f} ms '
                      f'speedup={medians["transformers"]/medians["direct_sparse"]:.3f}x', flush=True)
    finally:
        block.router.top_k = original_k
        torch.use_deterministic_algorithms(False)
        for name, data in [('samples', samples), ('summary', summaries), ('validation', checks), ('expert_counts', loads)]:
            if data:
                write_csv(args.output/f'{name}.csv', data)
                dump(args.output/f'{name}.json', data)
    print(f'Validation={sum(r["passed"] for r in checks)}/{len(checks)}; samples={len(samples)}')
    if not all(r['passed'] for r in checks):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
