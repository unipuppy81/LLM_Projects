"""수치 검증을 마친 Residual Add와 RMSNorm 구현의 성능 측정.

PyTorch 및 Triton 구현을 동일한 입력 조건에서 비교하고 반복별 지연 시간과 검증 결과를 저장한다.
"""
import csv
import json
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
from kernel_fusion import EPS, torch_reference, triton_unfused, triton_fused

# 구현별 워밍업 횟수, 측정 반복 횟수, 교차 측정 묶음 크기 및 난수 시드
WARMUP = 50
REPEATS = 200
CHUNK = 20
SEED = 42
# 수치 정확도 검증에 사용하는 정밀도별 상대 및 절대 허용 오차
TOLS = {torch.float32: (2e-6, 2e-6), torch.float16: (2e-3, 2e-3),
        torch.bfloat16: (1e-2, 1e-2)}


# PyTorch 내장 RMSNorm에 FP32 잔차 및 가중치를 전달한다.
def native(x, r, w):
    z = x + r
    return z, F.rms_norm(z.float(), (z.shape[-1],), w.float(), EPS).to(x.dtype)


# 정렬한 표본에서 선형 보간으로 백분위수를 계산한다.
def percentile(values, q):
    s = sorted(values)
    p = (len(s)-1)*q
    i = int(p)
    return s[i] + (s[min(i+1, len(s)-1)]-s[i])*(p-i)


# 레코드의 필드 순서를 유지하여 CSV에 저장한다.
def save_csv(path, records):
    if not records:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


# 반복 실행마다 CUDA 이벤트를 기록하고 마이크로초 단위로 반환한다.
def measure(fn, n):
    # GPU 스트림 경과 시간을 측정하며, 호스트의 커널 제출 지연도 포함될 수 있다.
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(n)]
    # 측정 전에 CUDA 이벤트 핸들을 초기화하여 초기화 비용을 제외한다.
    for a, b in pairs:
        a.record(); b.record()
    torch.cuda.synchronize()
    for a, b in pairs:
        a.record()
        out = fn()
        b.record()
        del out
    torch.cuda.synchronize()
    return [a.elapsed_time(b)*1000 for a, b in pairs]


@torch.inference_mode()
def main():
    assert torch.cuda.is_available()
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    root = Path(__file__).resolve().parents[1] / 'results'
    root.mkdir(exist_ok=True)
    dest = root / 'benchmark'
    dest.mkdir(exist_ok=False)  # 기존 측정 결과를 덮어쓰지 않는다.
    print(f'Output: {dest}', flush=True)
    # 실제 라이브러리 버전과 측정 조건을 기록한다.
    meta = dict(torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), seed=SEED, warmup=WARMUP,
                repeats=REPEATS, chunk=CHUNK, epsilon=EPS,
                timer='CUDA events, microseconds, eager submission, no CUDA graphs',
                compiled='inductor/fullgraph/static; reference expression; reset per shape',
                native='F.rms_norm with FP32 inputs and weights then output cast',
                inputs='same contiguous random normal tensors for all methods within shape',
                torch_tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
    (dest/'metadata.json').write_text(json.dumps(meta, indent=2))
    raw, summaries, checks = [], [], []
    # 모든 정밀도와 입력 크기 조합에 대해 같은 입력으로 비교한다.
    for dtype, (rtol, atol) in TOLS.items():
        for h in (1536,4096,8192):
            for m in (1,16,128,512,2048,4096):
                base = dict(dtype=str(dtype).split('.')[-1], rows=m, hidden_size=h)
                x = torch.randn((m,h), device='cuda', dtype=dtype)
                r = torch.randn_like(x)
                w = torch.randn(h, device='cuda', dtype=dtype)
                rz, ry = torch_reference(x,r,w)
                z, y = torch.empty_like(x), torch.empty_like(x)
                # 호출마다 출력 텐서를 할당하는 방식의 비용을 함께 측정한다.
                def alloc(op):
                    return op(x,r,w,torch.empty_like(x),torch.empty_like(x))
                # 입력 크기별로 컴파일 상태를 초기화하고 정적 형상으로 컴파일한다.
                torch._dynamo.reset()
                compiled = torch.compile(torch_reference, backend='inductor', fullgraph=True,
                                         dynamic=False, options={'triton.cudagraphs': False})
                # PyTorch 세 가지 방식과 Triton 네 가지 방식을 비교한다.
                methods = {
                    'torch_eager': lambda: torch_reference(x,r,w),
                    'torch_native_fp32': lambda: native(x,r,w),
                    'torch_compiled': lambda: compiled(x,r,w),
                    'triton_unfused_alloc': lambda: alloc(triton_unfused),
                    'triton_fused_alloc': lambda: alloc(triton_fused),
                    'triton_unfused_prealloc': lambda: triton_unfused(x,r,w,z,y),
                    'triton_fused_prealloc': lambda: triton_fused(x,r,w,z,y),
                }
                # 분리 및 융합 구현의 출력 텐서를 직접 비교한다.
                uz, uy = methods['triton_unfused_alloc']()
                fz, fy = methods['triton_fused_alloc']()
                exact_z = torch.equal(uz,fz)
                exact_y = torch.equal(uy,fy)
                pair_max = (uy.float()-fy.float()).abs().max().item()
                del uz,uy,fz,fy
                # 수치 검증과 워밍업을 통과한 구현만 성능 측정 대상으로 등록한다.
                active = {}
                for name, fn in methods.items():
                    rec = dict(**base, implementation=name, passed=False,
                               residual_exact=None, allclose=None, max_abs_error=None,
                               rmse=None, pair_residual_exact=exact_z,
                               pair_output_exact=exact_y, pair_max_abs_error=pair_max, error='')
                    try:
                        a,b = fn()
                        delta = b.float()-ry.float()
                        rec.update(residual_exact=torch.equal(a,rz),
                                   allclose=torch.allclose(b,ry,rtol=rtol,atol=atol),
                                   max_abs_error=delta.abs().max().item(),
                                   rmse=delta.square().mean().sqrt().item())
                        del a,b,delta
                        rec['passed'] = rec['residual_exact'] and rec['allclose']
                        if rec['passed']:
                            # 컴파일 및 초기 실행 비용을 본 측정에서 제외한다.
                            for _ in range(WARMUP):
                                fn()
                            torch.cuda.synchronize()
                            active[name] = fn
                        else:
                            rec['error'] = 'Numerical validation failed'
                    # 검증 또는 워밍업 실패를 기록하고 다른 구현의 검증을 계속한다.
                    except Exception as exc:
                        rec['passed'] = False
                        rec['error'] = repr(exc)
                        torch.cuda.synchronize()
                    checks.append(rec)
                    if not rec['passed']:
                        print('FAIL',base,name,rec['error'],flush=True)
                # 구현별 측정 순서를 무작위로 섞어 순서에 따른 편향을 완화한다.
                samples = {name: [] for name in active}
                for round_id in range(REPEATS//CHUNK):
                    order = list(active)
                    rng.shuffle(order)
                    for position,name in enumerate(order):
                        vals = measure(active[name], CHUNK)
                        for value in vals:
                            samples[name].append(value)
                            raw.append(dict(**base, implementation=name,
                                            repeat=len(samples[name]), round=round_id+1,
                                            order=position+1, latency_us=value))
                # 반복별 원본 표본에서 평균, 중앙값, 상위 지연 및 최솟값/최댓값을 계산한다.
                for name, vals in samples.items():
                    summaries.append(dict(**base, implementation=name, samples=len(vals),
                                          mean_us=statistics.mean(vals), p50_us=statistics.median(vals),
                                          p95_us=percentile(vals,.95), min_us=min(vals),max_us=max(vals)))
                # 분리 구현과 융합 구현의 중앙 지연 시간 비율을 계산한다.
                def speedup(a,b):
                    if a in samples and b in samples and statistics.median(samples[b])>0:
                        return round(statistics.median(samples[a])/statistics.median(samples[b]),4)
                    return None
                print(f"{base['dtype']:8s} M={m:4d} H={h:4d} valid={len(active)}/7 "
                      f"prealloc_speedup={speedup('triton_unfused_prealloc','triton_fused_prealloc')} "
                      f"alloc_speedup={speedup('triton_unfused_alloc','triton_fused_alloc')} "
                      f"pair_exact={exact_z and exact_y}",flush=True)
                # 완료된 입력 조건의 결과를 CSV에 중간 저장하고 JSON은 마지막에 저장한다.
                save_csv(dest/'samples.csv',raw)
                save_csv(dest/'summary.csv',summaries)
                save_csv(dest/'validation.csv',checks)
                del methods,active,compiled,x,r,w,rz,ry,z,y
    # 전체 반복별 측정값, 집계값 및 수치 검증 기록을 JSON으로 보존한다.
    (dest/'samples.json').write_text(json.dumps(raw,indent=2,allow_nan=False))
    (dest/'summary.json').write_text(json.dumps(summaries,indent=2,allow_nan=False))
    (dest/'validation.json').write_text(json.dumps(checks,indent=2,allow_nan=False))
    passed = sum(c['passed'] for c in checks)
    print(f'Benchmark validation: {passed}/{len(checks)} PASS; samples={len(raw)}',flush=True)
    if passed != len(checks):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
