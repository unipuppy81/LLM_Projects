"""Granite MoE의 실제 Router 선택과 Expert 부하를 단일 GPU에서 수집한다."""
import argparse
import csv
import hashlib
import inspect
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeTopKGating

MODEL = 'ibm-granite/granite-3.0-1b-a400m-instruct'
PROMPTS = [
    ('code', 'Write a Python function that merges two sorted lists. Explain the time complexity.'),
    ('math', 'Solve the equation 3x + 7 = 25 and explain each algebraic step.'),
    ('science', 'Explain how photosynthesis converts light energy into chemical energy.'),
    ('language', 'Translate the following sentence into Korean: The library closes at six in the evening.'),
    ('history', 'Explain two causes of the Industrial Revolution in Britain.'),
    ('general', 'Suggest a practical daily routine for learning a new language.'),
]


def unpack_assignments(output, tokens, experts, top_k):
    """실제 dispatch 순열을 역변환하여 토큰별 Expert와 가중치를 복원한다."""
    order, batch_index, gates, sizes, logits = output
    sizes = torch.as_tensor(sizes, dtype=torch.long, device='cpu')
    order = order.detach().cpu().long()
    batch_index = batch_index.detach().cpu().long()
    gates = gates.detach().cpu().float()
    if sizes.numel() != experts or (sizes < 0).any() or sizes.sum().item() != tokens * top_k:
        raise ValueError('Expert별 할당 개수 불일치')
    n = tokens * top_k
    if not torch.equal(order.sort().values, torch.arange(n)):
        raise ValueError('Dispatch 순열 불일치')
    if not torch.equal(batch_index, order // top_k):
        raise ValueError('토큰 인덱스 불일치')
    sorted_ids = torch.repeat_interleave(torch.arange(experts), sizes)
    ids = torch.empty(n, dtype=torch.long)
    weights = torch.empty(n, dtype=torch.float32)
    ids[order] = sorted_ids
    weights[order] = gates
    ids = ids.reshape(tokens, top_k)
    weights = weights.reshape(tokens, top_k)
    if logits.shape != (tokens, experts):
        raise ValueError('Router logits 형상 불일치')
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('유효하지 않은 Router 가중치')
    if not torch.allclose(weights.sum(-1), torch.ones(tokens), atol=0.01, rtol=0):
        raise ValueError('Router 가중치 합 불일치')
    if top_k > 1 and (ids.sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError('토큰 내 중복 Expert 선택')
    return sizes.tolist(), ids.tolist(), weights.tolist()


def metrics(counts):
    """할당 건수의 모집단 CV와 균등 부하 대비 최대 부하를 계산한다."""
    total = sum(counts)
    mean = total / len(counts)
    std = math.sqrt(sum((x - mean) ** 2 for x in counts) / len(counts))
    return dict(assignments=total, active_experts=sum(x > 0 for x in counts),
                min_count=min(counts), max_count=max(counts),
                cv=std / mean, max_mean_ratio=max(counts) / mean)


def write_csv(path, rows):
    """실제 수집한 데이터만 CSV로 저장한다."""
    if not rows:
        raise ValueError(f'빈 결과: {path}')
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    """학습된 모델을 로딩하고 Prefill 및 Greedy Decode 라우팅을 기록한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/routing'))
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--revision', default='main')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'기존 결과 보존: {args.output}. --output으로 다른 경로 지정')
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens는 1 이상이어야 합니다.')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 지원 GPU가 필요합니다.')
    if transformers.__version__ != '4.57.3':
        raise RuntimeError('검증 대상 Transformers 버전은 4.57.3입니다.')
    config = AutoConfig.from_pretrained(MODEL, revision=args.revision, trust_remote_code=False)
    revision = getattr(config, '_commit_hash', None) or args.revision
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, trust_remote_code=False)
    # accelerate 없이 CPU 로딩 후 기존 단일 GPU에 배치한다.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=revision, dtype=torch.bfloat16, attn_implementation='sdpa',
        trust_remote_code=False, use_safetensors=True).to('cuda:0').eval()
    experts, top_k, layers = config.num_local_experts, config.num_experts_per_tok, config.num_hidden_layers
    routers = [layer.block_sparse_moe.router for layer in model.model.layers]
    if len(routers) != layers or any(not isinstance(r, GraniteMoeTopKGating) or r.top_k != top_k for r in routers):
        raise RuntimeError('예상 Router 구조와 실제 모델이 다릅니다.')
    metadata = dict(model=MODEL, revision=revision, torch_version=torch.__version__,
                    transformers_version=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                    dtype=str(next(model.parameters()).dtype), attention=model.config._attn_implementation,
                    layers=layers, experts=experts, top_k=top_k, batch_size=1,
                    max_new_tokens=args.max_new_tokens, parameters=sum(p.numel() for p in model.parameters()),
                    router_source_sha256=hashlib.sha256(inspect.getsource(GraniteMoeTopKGating).encode()).hexdigest(),
                    measurement='actual_dispatch_hook', generation='greedy_stop_eos', timing_measured=False)
    print(f'{MODEL} revision={revision}', flush=True)
    print(f'Layers={layers} Experts={experts} Top-K={top_k} dtype={metadata["dtype"]}', flush=True)
    records, inputs, context, handles = [], [], {}, []

    def make_hook(layer_id):
        """실제 Router 출력값을 변경하지 않고 복사한다."""
        def hook(module, arguments, output):
            n = arguments[0].shape[0]
            counts, ids, weights = unpack_assignments(output, n, experts, top_k)
            records.append(dict(**context, layer=layer_id, tokens=n, counts=counts,
                                expert_ids=ids, gate_weights=weights))
        return hook

    for layer_id, router in enumerate(routers):
        handles.append(router.register_forward_hook(make_hook(layer_id)))
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    try:
        for label, prompt in PROMPTS:
            text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                 add_generation_prompt=True)
            encoded = tokenizer(text, add_special_tokens=False, return_tensors='pt')
            ids = encoded.input_ids.to('cuda:0')
            mask = encoded.attention_mask.to('cuda:0')
            if ids.shape[1] + args.max_new_tokens > config.max_position_embeddings:
                raise ValueError('입력 길이가 모델 최대 길이를 초과했습니다.')
            input_ids = ids[0].cpu().tolist()
            generated, cache = [], None
            for step in range(args.max_new_tokens):
                context.clear()
                context.update(prompt=label, phase='prefill' if step == 0 else 'decode', step=step)
                start = len(records)
                output = model(input_ids=ids, attention_mask=mask, past_key_values=cache,
                               use_cache=True, output_router_logits=False, logits_to_keep=1, return_dict=True)
                actual = records[start:]
                if [r['layer'] for r in actual] != list(range(layers)) or any(r['tokens'] != ids.shape[1] for r in actual):
                    raise ValueError('레이어별 실제 Router 호출 수 또는 토큰 수 불일치')
                token = int(output.logits[0, -1].argmax().item())
                generated.append(token)
                cache = output.past_key_values
                if token in eos_ids:
                    break
                ids = torch.tensor([[token]], device='cuda:0', dtype=torch.long)
                mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            inputs.append(dict(prompt_id=label, prompt=prompt, formatted_prompt=text, input_token_ids=input_ids,
                               generated_token_ids=generated, generated_text=tokenizer.decode(generated, skip_special_tokens=True),
                               prefill_tokens=len(input_ids), decode_forward_tokens=len(generated)-1))
            print(f'{label:10s} prefill={len(input_ids):3d} decode={len(generated)-1:2d} generated={len(generated):2d} PASS', flush=True)
            del output, cache
    finally:
        for handle in handles:
            handle.remove()
    grouped = defaultdict(lambda: [0] * experts)
    for r in records:
        for key in [(r['prompt'], r['phase'], r['layer']), ('ALL', r['phase'], r['layer'])]:
            counts = grouped[key]
            for i, n in enumerate(r['counts']):
                counts[i] += n
    counts_rows, summary_rows = [], []
    for (prompt, phase, layer), counts in sorted(grouped.items()):
        key = dict(prompt=prompt, phase=phase, layer=layer)
        total = sum(counts)
        summary_rows.append(dict(**key, tokens=total // top_k, **metrics(counts)))
        for expert, count in enumerate(counts):
            counts_rows.append(dict(**key, expert=expert, count=count, fraction=count/total))
    metadata['router_calls'] = len(records)
    metadata['total_assignments'] = sum(sum(r['counts']) for r in records)
    metadata['validation'] = 'PASS'
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('metadata', metadata), ('inputs', inputs), ('router_raw', records)]:
        (args.output / f'{name}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    write_csv(args.output / 'expert_counts.csv', counts_rows)
    write_csv(args.output / 'layer_summary.csv', summary_rows)
    for phase in ('prefill', 'decode'):
        subset = [r for r in summary_rows if r['prompt'] == 'ALL' and r['phase'] == phase]
        if subset:
            print(f'{phase}: assignments={sum(r["assignments"] for r in subset)}, '
                  f'layer CV range={min(r["cv"] for r in subset):.4f}..{max(r["cv"] for r in subset):.4f}, '
                  f'max/mean peak={max(r["max_mean_ratio"] for r in subset):.4f}', flush=True)
    print(f'Router calls={len(records)}; assignments={metadata["total_assignments"]}; validation=PASS')
    print(f'Output: {args.output.resolve()}')


if __name__ == '__main__':
    main()
