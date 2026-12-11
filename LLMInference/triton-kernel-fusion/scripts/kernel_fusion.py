"""Residual Add와 RMSNorm의 PyTorch 기준 구현, 분리 커널 및 융합 커널.

동일한 입력에서 정밀도별 수치 오차와 잔차 텐서의 일치 여부를 검증한다.
"""
import csv
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

# 제곱평균이 0에 가까울 때 수치 안정성을 확보하는 상수
EPS = 1e-6


@triton.jit
def _normalize(z, w, H: tl.constexpr, EPSILON: tl.constexpr):
    # 행의 제곱평균으로 역 RMS를 구하고 정규화에 사용한다.
    inv_rms = tl.rsqrt(tl.sum(z * z, axis=0) / H + EPSILON)
    return (z * inv_rms) * w


# 잔차 덧셈만 수행하는 분리 커널
@triton.jit
def residual_add_kernel(X, R, Z, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    off = row * H + col
    mask = col < H
    x = tl.load(X + off, mask, other=0).to(tl.float32)
    r = tl.load(R + off, mask, other=0).to(tl.float32)
    tl.store(Z + off, x + r, mask)


# 저장된 잔차 텐서를 다시 읽어 정규화하는 분리 커널
@triton.jit
def rmsnorm_kernel(Z, W, Y, H: tl.constexpr, BLOCK: tl.constexpr,
                   EPSILON: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    off = row * H + col
    mask = col < H
    z = tl.load(Z + off, mask, other=0).to(tl.float32)
    w = tl.load(W + col, mask, other=0).to(tl.float32)
    y = _normalize(z, w, H, EPSILON)
    tl.store(Y + off, y, mask)


# 잔차 덧셈과 정규화를 한 번의 커널 호출로 수행한다.
@triton.jit
def fused_kernel(X, R, W, Z, Y, H: tl.constexpr, BLOCK: tl.constexpr,
                 EPSILON: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    off = row * H + col
    mask = col < H
    x = tl.load(X + off, mask, other=0).to(tl.float32)
    r = tl.load(R + off, mask, other=0).to(tl.float32)
    w = tl.load(W + col, mask, other=0).to(tl.float32)
    # 분리 커널의 잔차 텐서와 동일한 정밀도로 반올림한다.
    z = (x + r).to(Z.dtype.element_ty).to(tl.float32)
    tl.store(Z + off, z, mask)
    # 잔차 텐서를 글로벌 메모리에서 다시 읽지 않고 커널 내부에서 재사용한다.
    y = _normalize(z, w, H, EPSILON)
    tl.store(Y + off, y, mask)


# PyTorch 기준 구현: 잔차는 입력 정밀도, 정규화는 FP32로 계산한다.
def torch_reference(x, r, w, eps=EPS):
    z = x + r
    z32 = z.float()
    y = (z32 * torch.rsqrt(z32.square().mean(-1, keepdim=True) + eps)) * w.float()
    return z, y.to(x.dtype)


def launch_config(x):
    rows, h = x.shape
    # 숨은 차원 이상인 2의 거듭제곱을 블록 크기로 선택한다.
    block = triton.next_power_of_2(h)
    # 블록 크기에 따라 프로그램당 워프 수를 설정한다.
    warps = 4 if block <= 4096 else 8
    return rows, h, block, warps


# 사전 할당한 출력 버퍼에 두 개의 커널을 순서대로 실행한다.
def triton_unfused(x, r, w, z, y, eps=EPS):
    rows, h, block, warps = launch_config(x)
    residual_add_kernel[(rows,)](x, r, z, h, block, num_warps=warps)
    rmsnorm_kernel[(rows,)](z, w, y, h, block, eps, num_warps=warps)
    return z, y


# 같은 출력 버퍼 규약으로 하나의 융합 커널을 실행한다.
def triton_fused(x, r, w, z, y, eps=EPS):
    rows, h, block, warps = launch_config(x)
    fused_kernel[(rows,)](x, r, w, z, y, h, block, eps, num_warps=warps)
    return z, y


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    assert torch.cuda.is_available()
    output = Path(__file__).resolve().parents[1] / 'results'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    # 정밀도별 상대 및 절대 허용 오차를 지정한다.
    tolerances = {
        torch.float32: (2e-6, 2e-6),
        torch.float16: (2e-3, 2e-3),
        torch.bfloat16: (1e-2, 1e-2),
    }
    # 정밀도, 숨은 차원, 토큰 행 수의 모든 조합을 검증한다.
    for dtype, (rtol, atol) in tolerances.items():
        for h in (1536, 4096, 8192):
            for rows in (1, 16, 128, 512, 2048, 4096):
                x = torch.randn((rows, h), device='cuda', dtype=dtype)
                r = torch.randn_like(x)
                w = torch.randn(h, device='cuda', dtype=dtype)
                # 동일한 입력으로 기준 출력과 비교할 버퍼를 준비한다.
                ref_z, ref_y = torch_reference(x, r, w)
                z, y = torch.empty_like(x), torch.empty_like(x)
                for name, fn in [('unfused', triton_unfused), ('fused', triton_fused)]:
                    fn(x, r, w, z, y)
                    torch.cuda.synchronize()
                    # 오차 지표는 FP32로 계산한다.
                    delta = y.float() - ref_y.float()
                    record = {
                        'dtype': str(dtype).replace('torch.', ''), 'rows': rows,
                        'hidden_size': h, 'implementation': name,
                        'residual_exact': torch.equal(z, ref_z),
                        'max_abs_error': delta.abs().max().item(),
                        'rmse': delta.square().mean().sqrt().item(),
                        'rtol': rtol, 'atol': atol,
                        'allclose': torch.allclose(y, ref_y, rtol=rtol, atol=atol),
                    }
                    # 잔차의 정확한 일치와 정규화 결과의 허용 오차를 모두 확인한다.
                    record['passed'] = record['residual_exact'] and record['allclose']
                    records.append(record)
                    print(f"{record['dtype']:8s} M={rows:4d} H={h:4d} {name:7s} "
                          f"max={record['max_abs_error']:.8g} rmse={record['rmse']:.8g} "
                          f"{'PASS' if record['passed'] else 'FAIL'}", flush=True)
                    del delta
                del x, r, w, ref_z, ref_y, z, y
    # 입력 조건별 원본 검증 결과를 JSON과 CSV로 보존한다.
    with (output / 'correctness.json').open('w') as f:
        json.dump(records, f, indent=2, allow_nan=False)
    with (output / 'correctness.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    passed = sum(r['passed'] for r in records)
    print(f'Correctness: {passed}/{len(records)} PASS')
    if passed != len(records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
