"""단일 GPU에서 Router Hook 없이 Granite MoE의 실제 추론 성능을 측정한다."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from measure_moe_routing import MODEL, PROMPTS, write_csv

REVISION = 'ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445'
DEVICE = 'cuda:0'


def percentile(values, q):
    """정렬된 표본에 선형 보간을 적용하여 백분위수를 계산한다."""
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


@torch.inference_mode()
def generate(model, input_ids, attention_mask, limit, eos_ids):
    """매 요청의 KV cache를 초기화하고 Greedy 생성 단계별 벽시계 시간을 측정한다."""
    ids, mask = input_ids, attention_mask
    cache = None
    generated, steps = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    start = time.perf_counter_ns()
    for step in range(limit):
        begin = time.perf_counter_ns()
        out = model(input_ids=ids, attention_mask=mask, past_key_values=cache,
                    use_cache=True, output_router_logits=False, logits_to_keep=1,
                    return_dict=True)
        token = int(out.logits[0, -1].argmax().item())
        cache = out.past_key_values
        generated.append(token)
        # 기존 라우팅 실험과 동일하게 EOS를 만나면 종료한다.
        if token not in eos_ids and step + 1 < limit:
            ids = torch.tensor([[token]], device=DEVICE, dtype=torch.long)
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
        torch.cuda.synchronize()
        steps.append(dict(step=step, phase='prefill' if step == 0 else 'decode',
                          input_tokens=input_ids.shape[1] if step == 0 else 1,
                          token_id=token, latency_ms=(time.perf_counter_ns()-begin)/1e6))
        if token in eos_ids:
            break
    elapsed = (time.perf_counter_ns()-start)/1e6
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    # 첫 생성 토큰은 Prefill에서 나오므로 Decode 분모에서 제외한다.
    decode_ms = sum(s['latency_ms'] for s in steps[1:])
    n_decode = len(generated)-1
    result = dict(prefill_tokens=input_ids.shape[1], generated_tokens=len(generated),
                  decode_tokens=n_decode, ttft_ms=steps[0]['latency_ms'],
                  decode_total_ms=decode_ms, tpot_ms=decode_ms/n_decode if n_decode else None,
                  request_ms=elapsed, output_tokens_per_s=len(generated)*1000/elapsed,
                  decode_tokens_per_s=n_decode*1000/decode_ms if n_decode else None,
                  baseline_allocated_bytes=baseline, peak_allocated_bytes=peak,
                  incremental_peak_bytes=peak-baseline, peak_reserved_bytes=reserved)
    return result, steps, generated


@torch.inference_mode()
def main():
    """캐시된 동일 모델과 기존 입력을 재사용하고 요청별 원시 표본을 저장한다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('results/benchmark'))
    p.add_argument('--routing-inputs', type=Path, default=Path('results/routing/inputs.json'))
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--max-new-tokens', type=int, default=16)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f'기존 결과 보존: {args.output}')
    if args.warmup < 1 or args.repeats < 1 or args.max_new_tokens < 2:
        p.error('warmup/repeats는 1 이상, max-new-tokens는 2 이상이어야 합니다.')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 지원 GPU가 필요합니다.')
    if transformers.__version__ != '4.57.3':
        raise RuntimeError('검증 대상 Transformers 버전은 4.57.3입니다.')
    # 다운로드를 차단하고 실제 라우팅 실험에서 사용한 revision을 고정한다.
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa', trust_remote_code=False,
        use_safetensors=True).to(DEVICE).eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    references = {r['prompt_id']: r for r in json.loads(args.routing_inputs.read_text(encoding='utf-8'))}
    inputs, samples, step_rows, summaries = [], [], [], []
    for label, prompt in PROMPTS:
        text = tok.apply_chat_template([{'role':'user','content':prompt}], tokenize=False, add_generation_prompt=True)
        enc = tok(text, add_special_tokens=False, return_tensors='pt')
        ids = enc.input_ids.to(DEVICE)
        mask = enc.attention_mask.to(DEVICE)
        ref = references[label]
        if ids[0].cpu().tolist() != ref['input_token_ids']:
            raise ValueError(f'기존 라우팅 입력과 불일치: {label}')
        for _ in range(args.warmup):
            generate(model, ids, mask, args.max_new_tokens, eos_ids)
        group = []
        reference_ids = ref['generated_token_ids']
        for repeat in range(args.repeats):
            result, steps, generated = generate(model, ids, mask, args.max_new_tokens, eos_ids)
            matches = generated == reference_ids[:args.max_new_tokens]
            row = dict(prompt=label, repeat=repeat, **result, routing_output_match=matches)
            samples.append(row)
            group.append(row)
            step_rows.extend(dict(prompt=label, repeat=repeat, **s) for s in steps)
            inputs.append(dict(prompt=label, repeat=repeat, generated_token_ids=generated,
                               routing_output_match=matches))
        summary = dict(prompt=label, prefill_tokens=ids.shape[1], repeats=len(group),
                       routing_output_matches=sum(r['routing_output_match'] for r in group))
        for field in ('ttft_ms','tpot_ms','request_ms','output_tokens_per_s','decode_tokens_per_s','peak_allocated_bytes','incremental_peak_bytes','peak_reserved_bytes'):
            vals = [r[field] for r in group if r[field] is not None]
            summary[field+'_mean'] = statistics.mean(vals) if vals else None
            summary[field+'_p50'] = percentile(vals,.5) if vals else None
            summary[field+'_p95'] = percentile(vals,.95) if vals else None
        summaries.append(summary)
        tpot = summary['tpot_ms_p50']
        tpot_str = f'{tpot:.3f}' if tpot is not None else 'N/A'
        print(f'{label:10s} TTFT P50={summary["ttft_ms_p50"]:.3f} ms '
              f'TPOT P50={tpot_str} ms output={summary["output_tokens_per_s_p50"]:.2f} tok/s '
              f'peak={summary["peak_allocated_bytes_p50"]/2**20:.2f} MiB '
              f'match={summary["routing_output_matches"]}/{len(group)}', flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(model=MODEL, revision=REVISION, torch_version=torch.__version__,
        transformers_version=transformers.__version__, gpu=torch.cuda.get_device_name(0),
        dtype=str(next(model.parameters()).dtype), attention=model.config._attn_implementation,
        batch_size=1, warmup=args.warmup, repeats=args.repeats, max_new_tokens=args.max_new_tokens,
        timing='host perf_counter_ns; cuda synchronized per generation step; model forward, greedy argmax, token/cache bookkeeping included; excludes tokenization, model loading, warmup and output text decoding',
        ttft='first generation step latency; not network or serving TTFT',
        tpot='mean latency of subsequent decode steps per request',
        memory='PyTorch allocator peak allocated/reserved; not total device VRAM',
        router_hooks=False, local_files_only=True, requests=len(samples), generation_steps=len(step_rows))
    for name, rows in [('samples', samples), ('steps', step_rows), ('summary', summaries)]:
        write_csv(args.output / f'{name}.csv', rows)
        (args.output / f'{name}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, obj in [('metadata', metadata), ('generated', inputs)]:
        (args.output / f'{name}.json').write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Benchmark: requests={len(samples)} generation_steps={len(step_rows)} '
          f'routing_output_matches={sum(r["routing_output_match"] for r in samples)}/{len(samples)}')
    print(f'Output: {args.output.resolve()}')


if __name__ == '__main__':
    main()
