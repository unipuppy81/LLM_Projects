"""Paired closed-book generation evaluation, using one inference backend for all models.
Smoke uses validation only; full uses the previously reused test benchmark.
No training, retrieval, or automatic claim of technical correctness.
"""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
REVISION = 'b2e27ed8774d78eb2ee474cfe99d2d3b5fae11e5'
REPO = 'unsloth/Qwen2.5-1.5B-Instruct'
TEST_HASH = 'b8258ce0fede666ac1b7714c6c3b2c83a41950e29bc8ca7215bcd560bf76ab34'
VAL_HASH = '51740842406b7f8e6814dc5a57c57d09da4b72fc0c94e62b430e8cf8ccfb45ae'
CASES = {'base_bf16': (False, None), 'base_nf4': (True, None),
         'lora_e1': (False, ('lora_b8', 69)), 'qlora_e1': (True, ('qlora_b8', 69)),
         'lora_e3': (False, ('lora_b8', 207)), 'qlora_e3': (True, ('qlora_b8', 207))}
PACKAGES = ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate', 'torchao')
MAX_NEW = 512
MARKER = 'INSUFFICIENT_INFORMATION'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def tokens(text):
    # Keep punctuation, important for technical commands and version identifiers.
    return re.findall(r'\w+|[^\w\s]', text.casefold(), flags=re.UNICODE)


def f1(pred, ref):
    a, b = tokens(pred), tokens(ref)
    if not a or not b:
        return float(a == b)
    common = sum((Counter(a) & Counter(b)).values())
    return 2 * common / (len(a) + len(b))


def rate(xs):
    return sum(xs) / len(xs) if xs else None


def load_rows(smoke):
    p = ROOT/'data'/('val_106.json' if smoke else 'test_fresh_120.json')
    expected = VAL_HASH if smoke else TEST_HASH
    if sha(p) != expected:
        raise RuntimeError(f'Dataset hash mismatch: {p}')
    rows = read(p)
    pos = [r for r in rows if r['is_impossible'] is False]
    neg = [r for r in rows if r['is_impossible'] is True]
    if (len(rows), len(pos), len(neg)) != ((106,77,29) if smoke else (120,80,40)):
        raise RuntimeError('Unexpected dataset counts')
    if len({r['id'] for r in rows}) != len(rows):
        raise RuntimeError('Duplicate IDs')
    return (pos[:2]+neg[:2] if smoke else rows), expected


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=CASES)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--summary', action='store_true')
    args = p.parse_args()
    if args.summary:
        if args.model:
            p.error('--summary does not take --model')
        root = ROOT/'results'/('generation_smoke' if args.smoke else 'generation_test')
        all_metrics = {}
        for name in CASES:
            m = root/name/'metrics.json'
            if m.is_file():
                all_metrics[name] = read(m)
            else:
                print('Missing completed run:', name)
        print(json.dumps(all_metrics, ensure_ascii=False, indent=2))
        if len(all_metrics) == len(CASES):
            write(root/'comparison.json', all_metrics)
        return
    if not args.model:
        p.error('--model is required')

    # Intentionally do not import Unsloth: a common standard HF/PEFT inference backend.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig
    from peft import PeftModel
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Single CUDA BF16 GPU required')
    versions = {k: version(k) for k in PACKAGES}
    lora, qlora = (read(ROOT/'results'/m/'experiment.json') for m in ('lora_b8','qlora_b8'))
    for exp in (lora, qlora):
        if exp['base']['repo'] != REPO or exp['base']['revision'] != REVISION or exp['smoke']:
            raise RuntimeError('Unexpected experiment identity')
        for k, v in versions.items():
            if exp['package_versions'][k] != v:
                raise RuntimeError(f'Package drift: {k}: {v}')
    if lora['base'] != qlora['base'] or lora['data_sha256'] != qlora['data_sha256']:
        raise RuntimeError('Training comparison mismatch')
    base = Path(lora['base']['path'])
    if base.name != REVISION or not base.is_dir():
        raise RuntimeError('Original snapshot missing')
    quantized, spec = CASES[args.model]
    adapter = ROOT/'results'/spec[0]/'checkpoints'/f'checkpoint-{spec[1]}' if spec else None
    if adapter and not all((adapter/f).is_file() for f in ('adapter_config.json','adapter_model.safetensors')):
        raise RuntimeError(f'Adapter missing: {adapter}')
    # Same tokenizer for every model, from the actual training checkpoint.
    tokdir = ROOT/'results/lora_b8/checkpoints/checkpoint-69'
    tokenizer = AutoTokenizer.from_pretrained(str(tokdir), local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        raise RuntimeError('Training tokenizer missing pad token')
    eos = tokenizer.convert_tokens_to_ids('<|im_end|>')
    if eos is None or eos == tokenizer.unk_token_id:
        raise RuntimeError('Missing Qwen assistant EOS')
    rows, data_hash = load_rows(args.smoke)
    out = ROOT/'results'/('generation_smoke' if args.smoke else 'generation_test')/args.model
    out.mkdir(parents=True, exist_ok=False)
    kwargs = dict(dtype=torch.bfloat16, device_map={'':0}, local_files_only=True)
    if quantized:
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(str(base), **kwargs)
    if bool(getattr(model,'is_loaded_in_4bit',False)) != quantized:
        raise RuntimeError('Unexpected quantization state')
    if quantized:
        qc = model.config.quantization_config.to_dict()
        if qc['bnb_4bit_quant_type'] != 'nf4' or not qc['bnb_4bit_use_double_quant'] or 'bfloat16' not in str(qc['bnb_4bit_compute_dtype']):
            raise RuntimeError('Unexpected NF4 configuration')
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True)
        if not any('lora_' in n for n,_ in model.named_parameters()):
            raise RuntimeError('No adapter parameters loaded')
    model.eval()
    model.config.use_cache = True
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-start
    loaded_gib = torch.cuda.memory_allocated()/GIB
    generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=MAX_NEW,
        use_cache=True, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
    write(out/'experiment.json', {'model':args.model,'smoke':args.smoke,'base':lora['base'],
        'adapter':str(adapter) if adapter else None,'adapter_sha256':sha(adapter/'adapter_model.safetensors') if adapter else None,
        'precision':'NF4' if quantized else 'BF16','backend':'Transformers + PEFT (no Unsloth patches)',
        'package_versions':versions,'data_sha256':data_hash,'question_ids':[r['id'] for r in rows],
        'prompt':'Qwen chat template, user question only; no context or explicit refusal instruction',
        'tokenizer':str(tokdir),'generation':generation.to_dict(),'batch_size':1})

    def generate(question):
        prompt = tokenizer.apply_chat_template([{'role':'user','content':question}], tokenize=False, add_generation_prompt=True)
        inp = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to('cuda:0')
        n = inp['input_ids'].shape[1]
        if n+MAX_NEW > 1024:
            raise RuntimeError(f'Prompt plus generation exceeds 1024: {n}')
        if int(inp['input_ids'].max()) >= model.get_input_embeddings().num_embeddings:
            raise RuntimeError('Tokenizer input ID outside embedding vocabulary')
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**inp, generation_config=generation)
        torch.cuda.synchronize()
        duration = time.perf_counter()-t
        ids = out_ids[0,n:].tolist()
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        return text, len(ids), duration, len(ids)>=MAX_NEW and eos not in ids, n

    # Non-benchmark warmup; excluded from measurements.
    generate('What is a CPU?')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    results = []
    with (out/'predictions.jsonl').open('x', encoding='utf-8') as f:
        for i,r in enumerate(rows,1):
            pred,n,seconds,hit_limit,prompt_n = generate(r['question'])
            impossible = r['is_impossible']
            rec = dict(id=r['id'], question=r['question'], reference=r['answer'], prediction=pred,
                is_impossible=impossible, marker_exact=pred.strip().upper()==MARKER,
                token_f1=None if impossible else f1(pred,r['answer']),
                exact_match=None if impossible else tokens(pred)==tokens(r['answer']),
                generated_tokens=n, prompt_tokens=prompt_n, seconds=seconds, hit_token_limit=hit_limit)
            f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n'); f.flush()
            results.append(rec)
            print(f'{args.model}: {i}/{len(rows)} | {n} tokens | {seconds:.2f}s', flush=True)
    pos = [r for r in results if not r['is_impossible']]
    neg = [r for r in results if r['is_impossible']]
    secs = [r['seconds'] for r in results]
    metrics = dict(model=args.model, samples=len(results), answerable=len(pos), impossible=len(neg),
        answerable_token_f1=rate([r['token_f1'] for r in pos]),
        answerable_normalized_exact_match=rate([r['exact_match'] for r in pos]),
        impossible_exact_marker_rate=rate([r['marker_exact'] for r in neg]),
        answerable_exact_marker_rate=rate([r['marker_exact'] for r in pos]),
        hit_token_limit_count=sum(r['hit_token_limit'] for r in results),
        empty_predictions=sum(not r['prediction'] for r in results),
        generation_seconds=sum(secs), median_generation_seconds=statistics.median(secs),
        generated_tokens=sum(r['generated_tokens'] for r in results),
        generation_tokens_per_second=sum(r['generated_tokens'] for r in results)/sum(secs),
        model_load_seconds=load_seconds, loaded_allocated_gib=loaded_gib,
        peak_allocated_gib_generation=torch.cuda.max_memory_allocated()/GIB,
        scope='Lexical metrics and exact refusal marker only; no semantic correctness judgment')
    write(out/'metrics.json',metrics)
    print(json.dumps(metrics,ensure_ascii=False,indent=2), flush=True)

if __name__ == '__main__':
    main()
