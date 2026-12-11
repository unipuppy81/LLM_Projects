"""Qwen3 구조의 Q/K RMSNorm과 RoPE 분리·융합 커널을 비교한다.

모델 전체나 실제 가중치를 로딩하지 않고 Q/K Projection 이후의 연산만 측정한다.
기존 Residual Add 벤치마크의 측정 함수, 허용 오차, 저장 함수와 정규화 연산을 재사용한다.
"""
import argparse
import json
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.cuda.profiler
import transformers
import triton
import triton.language as tl
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, apply_rotary_pos_emb

from benchmark_fusion import CHUNK, REPEATS, SEED, TOLS, WARMUP, measure, percentile, save_csv
from kernel_fusion import EPS, _normalize

# Qwen3-0.6B의 공개 모델 설정을 사용한다. 모델 가중치는 사용하지 않는다.
D = 128
Q_HEADS = 16
K_HEADS = 8
THETA = 1_000_000.0
ROWS = (1, 16, 128, 512, 2048, 4096)
METHODS = ('torch_eager', 'torch_native_fp32', 'torch_compiled',
           'triton_unfused_alloc', 'triton_fused_alloc',
           'triton_unfused_prealloc', 'triton_fused_prealloc')


@triton.jit
def _qwen_norm(x, w, H: tl.constexpr, EPSILON: tl.constexpr, DT: tl.constexpr):
    # Qwen3는 FP32 정규화 이후 입력 정밀도로 변환하고 가중치를 곱한다.
    n = _normalize(x, 1.0, H, EPSILON).to(DT).to(tl.float32)
    return (n * w).to(DT).to(tl.float32)


@triton.jit
def _rotate(n, c, s, col, H: tl.constexpr, DT: tl.constexpr):
    # rotate_half는 앞쪽 절반에 음수 부호를 적용한 뒤 두 절반을 교환한다.
    partner = tl.gather(n, col ^ (H // 2), axis=0)
    rotated = tl.where(col < H // 2, -partner, partner)
    # PyTorch Eager의 두 곱셈과 덧셈 사이의 정밀도 변환을 보존한다.
    a = (n * c).to(DT).to(tl.float32)
    b = (rotated * s).to(DT).to(tl.float32)
    return a + b


@triton.jit
def qk_rmsnorm_kernel(X, W, N, H: tl.constexpr, EPSILON: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, H)
    off = row * H + col
    x = tl.load(X + off).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    n = _qwen_norm(x, w, H, EPSILON, X.dtype.element_ty)
    tl.store(N + off, n)


@triton.jit
def qk_rope_kernel(N, C, S, Y, H: tl.constexpr, HEADS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, H)
    off = row * H + col
    # 입력은 [토큰, 헤드, 헤드 차원]이며 위치 임베딩은 토큰마다 공유한다.
    pos = (row // HEADS) * H + col
    n = tl.load(N + off).to(tl.float32)
    c = tl.load(C + pos).to(tl.float32)
    s = tl.load(S + pos).to(tl.float32)
    y = _rotate(n, c, s, col, H, N.dtype.element_ty)
    tl.store(Y + off, y)


@triton.jit
def qk_norm_rope_fused_kernel(X, W, C, S, Y, H: tl.constexpr,
                              HEADS: tl.constexpr, EPSILON: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, H)
    off = row * H + col
    pos = (row // HEADS) * H + col
    x = tl.load(X + off).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    c = tl.load(C + pos).to(tl.float32)
    s = tl.load(S + pos).to(tl.float32)
    # 정규화 결과를 저장하고 다시 읽는 대신 커널 내부에서 직접 회전한다.
    n = _qwen_norm(x, w, H, EPSILON, X.dtype.element_ty)
    y = _rotate(n, c, s, col, H, X.dtype.element_ty)
    tl.store(Y + off, y)


def launch(x, w, c, s, y, intermediate=None):
    """사전 할당한 버퍼가 있으면 분리 커널, 없으면 융합 커널을 실행한다."""
    tokens, heads, dim = x.shape
    grid = (tokens * heads,)
    # 곱셈과 덧셈의 FMA 결합을 금지하여 Eager 기준의 반올림 순서를 유지한다.
    opts = dict(num_warps=4, enable_fp_fusion=False)
    if intermediate is not None:
        qk_rmsnorm_kernel[grid](x, w, intermediate, dim, EPS, **opts)
        qk_rope_kernel[grid](intermediate, c, s, y, dim, heads, **opts)
    else:
        qk_norm_rope_fused_kernel[grid](x, w, c, s, y, dim, heads, EPS, **opts)
    return y


def make_case(rows, dtype, selected=METHODS):
    """동일한 Q/K 입력과 위치 임베딩을 공유하는 구현별 호출 함수를 생성한다."""
    q = torch.randn((rows, Q_HEADS, D), device='cuda', dtype=dtype)
    k = torch.randn((rows, K_HEADS, D), device='cuda', dtype=dtype)
    # 정규화 모듈은 실제 설치된 Transformers 구현을 기준으로 삼는다.
    qnorm = Qwen3RMSNorm(D, eps=EPS).to(device='cuda', dtype=dtype).eval()
    knorm = Qwen3RMSNorm(D, eps=EPS).to(device='cuda', dtype=dtype).eval()
    # 학습된 가중치를 대체하는 합성 입력이며, 실제 모델의 가중치 분포를 주장하지 않는다.
    for norm in (qnorm, knorm):
        norm.weight.copy_((1 + 0.1 * torch.randn(D, device='cuda')).to(dtype))
    wq, wk = qnorm.weight, knorm.weight
    inv_freq = THETA ** (-torch.arange(0, D, 2, device='cuda', dtype=torch.float32) / D)
    freq = torch.arange(rows, device='cuda', dtype=torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat((freq, freq), dim=-1)
    c, s = emb.cos().to(dtype).contiguous(), emb.sin().to(dtype).contiguous()

    def rotate_pair(a, b):
        # 배치 크기 1, [배치, 토큰, 헤드, 차원] 배치에서 실제 RoPE 함수를 호출한다.
        a, b = apply_rotary_pos_emb(a.unsqueeze(0), b.unsqueeze(0),
                                    c.unsqueeze(0), s.unsqueeze(0), unsqueeze_dim=2)
        return a.squeeze(0), b.squeeze(0)

    def eager():
        return rotate_pair(qnorm(q), knorm(k))

    def native():
        # PyTorch 내장 RMSNorm은 FP32로 실행하되 Qwen3의 가중치 곱셈 순서를 보존한다.
        a = wq * F.rms_norm(q.float(), (D,), None, EPS).to(dtype)
        b = wk * F.rms_norm(k.float(), (D,), None, EPS).to(dtype)
        return rotate_pair(a, b)

    oq, ok = torch.empty_like(q), torch.empty_like(k)
    nq, nk = torch.empty_like(q), torch.empty_like(k)

    def pair(fused, alloc):
        yq, yk = (torch.empty_like(q), torch.empty_like(k)) if alloc else (oq, ok)
        if fused:
            zq = zk = None
        else:
            zq, zk = (torch.empty_like(q), torch.empty_like(k)) if alloc else (nq, nk)
        return launch(q, wq, c, s, yq, zq), launch(k, wk, c, s, yk, zk)

    methods = {
        'torch_eager': eager,
        'torch_native_fp32': native,
        'triton_unfused_alloc': lambda: pair(False, True),
        'triton_fused_alloc': lambda: pair(True, True),
        'triton_unfused_prealloc': lambda: pair(False, False),
        'triton_fused_prealloc': lambda: pair(True, False),
    }
    if 'torch_compiled' in selected:
        torch._dynamo.reset()
        methods['torch_compiled'] = torch.compile(eager, backend='inductor', fullgraph=True,
                                                  dynamic=False, options={'triton.cudagraphs': False})
    return eager, {name: methods[name] for name in selected}


def compare(actual, reference, dtype):
    """Q와 K의 오차를 각각 계산하고 동일한 허용 오차로 검증한다."""
    rtol, atol = TOLS[dtype]
    record = dict(rtol=rtol, atol=atol)
    for name, a, b in zip(('q', 'k'), actual, reference):
        delta = a.float() - b.float()
        record.update({f'{name}_max_abs_error': delta.abs().max().item(),
                       f'{name}_rmse': delta.square().mean().sqrt().item(),
                       f'{name}_allclose': torch.allclose(a, b, rtol=rtol, atol=atol),
                       f'{name}_exact': torch.equal(a, b)})
    record['passed'] = record['q_allclose'] and record['k_allclose']
    return record


def prepare(rows, dtype, selected):
    """수치 검증과 워밍업을 공통으로 수행하여 측정 가능한 구현만 반환한다."""
    eager, methods = make_case(rows, dtype, selected)
    reference = eager()
    base = dict(dtype=str(dtype).split('.')[-1], rows=rows, head_dim=D,
                q_heads=Q_HEADS, k_heads=K_HEADS)
    # 두 사전 할당 구현은 버퍼를 공유하므로 첫 결과는 복제한 뒤 비교한다.
    pair_exact = None
    if all(n in methods for n in ('triton_unfused_prealloc', 'triton_fused_prealloc')):
        unfused = tuple(a.clone() for a in methods['triton_unfused_prealloc']())
        fused = methods['triton_fused_prealloc']()
        pair_exact = all(torch.equal(a, b) for a, b in zip(unfused, fused))
        del unfused, fused
    active, checks = {}, []
    for name, fn in methods.items():
        rec = dict(**base, implementation=name, pair_exact=pair_exact, rtol=TOLS[dtype][0],
                   atol=TOLS[dtype][1], q_max_abs_error=None, q_rmse=None, q_allclose=None,
                   q_exact=None, k_max_abs_error=None, k_rmse=None, k_allclose=None,
                   k_exact=None, passed=False, error='')
        try:
            actual = fn()
            rec.update(compare(actual, reference, dtype))
            del actual
            if not rec['passed']:
                rec['error'] = 'Numerical validation failed'
            else:
                for _ in range(WARMUP):
                    fn()
                torch.cuda.synchronize()
                active[name] = fn
        except Exception as exc:
            rec['passed'] = False
            rec['error'] = repr(exc)
            torch.cuda.synchronize()
        checks.append(rec)
        if not rec['passed']:
            print('FAIL', base, name, rec['error'], rec, flush=True)
    return base, active, checks, pair_exact


def benchmark(args):
    """기존 벤치마크와 동일한 CUDA 이벤트 측정 및 교차 실행 방식을 사용한다."""
    dest = Path(__file__).resolve().parents[1] / 'results' / 'norm_rope_benchmark'
    dest.mkdir(parents=True, exist_ok=False)
    (dest / 'metadata.json').write_text(json.dumps(dict(
        torch=torch.__version__, triton=triton.__version__, transformers=transformers.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), seed=SEED,
        warmup=WARMUP, repeats=REPEATS, chunk=CHUNK, epsilon=EPS, head_dim=D,
        q_heads=Q_HEADS, k_heads=K_HEADS, rope_theta=THETA, rows=args.rows,
        dtype=args.dtype, methods=list(METHODS), weights='synthetic near one; no checkpoint',
        layout='contiguous token-major Q/K, batch=1; no attention or projection',
        timer='CUDA events, microseconds, eager submission, no CUDA graphs',
        rounding='Qwen3 eager rounding; Triton FMA disabled'), indent=2))
    raw, summary, validation = [], [], []
    rng = random.Random(SEED)
    dtypes = list(TOLS) if args.dtype == 'all' else [getattr(torch, args.dtype)]
    for dtype in dtypes:
        for rows in args.rows:
            base, active, checks, exact = prepare(rows, dtype, METHODS)
            validation.extend(checks)
            samples = {name: [] for name in active}
            for round_id in range(REPEATS // CHUNK):
                order = list(active)
                rng.shuffle(order)
                for pos, name in enumerate(order):
                    for val in measure(active[name], CHUNK):
                        samples[name].append(val)
                        raw.append(dict(**base, implementation=name, repeat=len(samples[name]),
                                        round=round_id+1, order=pos+1, latency_us=val))
            for name, vals in samples.items():
                summary.append(dict(**base, implementation=name, samples=len(vals),
                                    mean_us=statistics.mean(vals), p50_us=statistics.median(vals),
                                    p95_us=percentile(vals, .95), min_us=min(vals), max_us=max(vals)))
            def speedup(suffix):
                a, b = (samples.get(f'triton_{kind}_{suffix}') for kind in ('unfused', 'fused'))
                return round(statistics.median(a) / statistics.median(b), 4) if a and b and statistics.median(b)>0 else None
            print(f"{base['dtype']:8s} M={rows:4d} valid={len(active)}/7 "
                  f"prealloc_speedup={speedup('prealloc')} alloc_speedup={speedup('alloc')} pair_exact={exact}", flush=True)
            for name, data in (('samples', raw), ('summary', summary), ('validation', validation)):
                save_csv(dest / f'{name}.csv', data)
            del active
    for name, data in (('samples', raw), ('summary', summary), ('validation', validation)):
        (dest / f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    passed = sum(r['passed'] for r in validation)
    print(f'Norm+RoPE benchmark validation: {passed}/{len(validation)} PASS; samples={len(raw)}', flush=True)
    if passed != len(validation):
        raise SystemExit(1)


def profile(args):
    """동일 구현을 재사용하고 CUDA 프로파일러 API로 측정 구간만 표시한다."""
    dtype = getattr(torch, args.dtype)
    selected = METHODS if args.method == 'all' else (args.method,)
    cases = []
    for rows in args.rows:
        base, active, checks, exact = prepare(rows, dtype, selected)
        if len(active) != len(selected):
            raise RuntimeError(f'프로파일링 전 수치 검증 실패: {base}')
        for name, fn in active.items():
            cases.append((f'{args.dtype}_M{rows}_D{D}_{name}', fn))
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        for label, fn in cases:
            torch.cuda.nvtx.range_push(label)
            try:
                for _ in range(args.repeats):
                    fn()
                torch.cuda.synchronize()
            finally:
                torch.cuda.nvtx.range_pop()
    finally:
        torch.cuda.profiler.stop()
    print(f'Profiling complete: {len(cases)} cases, {args.repeats} calls per case', flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['benchmark', 'profile', 'check'], default='benchmark')
    parser.add_argument('--dtype', choices=['all', 'float32', 'float16', 'bfloat16'], default='all')
    parser.add_argument('--rows', nargs='+', type=int)
    parser.add_argument('--method', choices=['all', *METHODS], default='all')
    parser.add_argument('--repeats', type=int, default=20)
    args = parser.parse_args()
    args.rows = args.rows or (list(ROWS) if args.mode == 'benchmark' else [1, 4096])
    if min(args.rows + [args.repeats]) < 1:
        parser.error('행 수와 반복 횟수는 양수여야 한다.')
    if args.mode == 'profile' and args.dtype == 'all':
        parser.error('프로파일링에서는 정밀도를 하나 지정해야 한다.')
    assert torch.cuda.is_available()
    torch.manual_seed(SEED)
    if args.mode == 'benchmark':
        benchmark(args)
    elif args.mode == 'profile':
        profile(args)
    else:
        # 본 측정 전에 동일한 구현의 수치 정확도를 먼저 확인한다.
        checks = []
        dtypes = list(TOLS) if args.dtype == 'all' else [getattr(torch, args.dtype)]
        for dtype in dtypes:
            for rows in args.rows:
                base, active, records, exact = prepare(rows, dtype, METHODS)
                checks.extend(records)
                print(f"{base['dtype']:8s} M={rows:4d} valid={len(active)}/7 pair_exact={exact}", flush=True)
                del active
        dest = Path(__file__).resolve().parents[1] / 'results'
        save_csv(dest / 'norm_rope_check.csv', checks)
        (dest / 'norm_rope_check.json').write_text(json.dumps(checks, indent=2, allow_nan=False))
        passed = sum(r['passed'] for r in checks)
        print(f'Norm+RoPE check: {passed}/{len(checks)} PASS', flush=True)
        if passed != len(checks):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
