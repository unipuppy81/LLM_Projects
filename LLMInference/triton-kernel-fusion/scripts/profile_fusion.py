"""Residual Add와 RMSNorm의 GPU 커널 호출 및 실행 시간을 추적한다.

기존 검증 및 벤치마크 구현을 그대로 사용하고, 워밍업 이후의 NVTX 구간만
Nsight Systems로 수집한다. 기본 설정은 BF16, H=1536, M=1과 4096이다.
"""
import argparse

import torch
import torch.cuda.profiler
from benchmark_fusion import native, TOLS
from kernel_fusion import torch_reference, triton_unfused, triton_fused


@torch.inference_mode()
def main():
    """동일 입력의 구현별 실행을 구분 가능한 NVTX 구간으로 표시한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='bfloat16')
    parser.add_argument('--hidden-size', type=int, default=1536)
    parser.add_argument('--rows', type=int, nargs='+', default=[1, 4096])
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--method', choices=['all', 'triton_unfused_prealloc', 'triton_fused_prealloc'], default='all')
    args = parser.parse_args()
    if min(args.rows + [args.hidden_size, args.repeats]) < 1:
        parser.error('입력 크기와 반복 횟수는 양수여야 한다.')
    torch.manual_seed(42)
    dtype = getattr(torch, args.dtype)
    rtol, atol = TOLS[dtype]
    cases = []
    # 모든 입력 조건의 초기화, 컴파일, 검증과 워밍업을 수집 전에 완료한다.
    for m in args.rows:
        h = args.hidden_size
        x = torch.randn((m, h), device='cuda', dtype=dtype)
        r = torch.randn_like(x)
        w = torch.randn(h, device='cuda', dtype=dtype)
        z, y = torch.empty_like(x), torch.empty_like(x)
        if args.method == 'all':
            # 기존 벤치마크와 동일한 컴파일 설정을 사용한다.
            compiled = torch.compile(torch_reference, backend='inductor', fullgraph=True,
                                     dynamic=False, options={'triton.cudagraphs': False})
            methods = {
                'torch_eager': lambda x=x, r=r, w=w: torch_reference(x, r, w),
                'torch_native_fp32': lambda x=x, r=r, w=w: native(x, r, w),
                'torch_compiled': lambda x=x, r=r, w=w, fn=compiled: fn(x, r, w),
                'triton_unfused_alloc': lambda x=x, r=r, w=w: triton_unfused(x, r, w, torch.empty_like(x), torch.empty_like(x)),
                'triton_fused_alloc': lambda x=x, r=r, w=w: triton_fused(x, r, w, torch.empty_like(x), torch.empty_like(x)),
            }
        else:
            methods = {}
        # 출력 버퍼를 사전 할당하여 커널 융합 자체의 효과를 분리한다.
        methods.update({
            'triton_unfused_prealloc': lambda x=x, r=r, w=w, z=z, y=y: triton_unfused(x, r, w, z, y),
            'triton_fused_prealloc': lambda x=x, r=r, w=w, z=z, y=y: triton_fused(x, r, w, z, y),
        })
        rz, ry = torch_reference(x, r, w)
        for name, fn in methods.items():
            if args.method != 'all' and name != args.method:
                continue
            a, b = fn()
            torch.testing.assert_close(a, rz, rtol=0, atol=0)
            torch.testing.assert_close(b, ry, rtol=rtol, atol=atol)
            del a, b
            for _ in range(50):
                fn()
            torch.cuda.synchronize()
            label = f'{args.dtype}_M{m}_H{h}_{name}'
            cases.append((label, fn))
            print(f'Warmup PASS: {label}', flush=True)
    # CUDA 프로파일러 API로 본 측정 구간의 시작과 종료를 표시한다.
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


if __name__ == '__main__':
    main()
