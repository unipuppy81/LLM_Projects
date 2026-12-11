"""고정된 VLM 가중치로 이미지 해상도와 이미지 수에 따른 추론 성능을 측정한다."""
import argparse
import csv
import json
import random
import re
import statistics
import time
from pathlib import Path

from inspect_vlm import MODEL, ROOT, check_snapshot, save_json

COLORS = ('red', 'blue', 'green', 'yellow')
CASES = ((224, 1), (448, 1), (672, 1), (896, 1), (448, 2), (448, 4))
QUESTION = 'What colors are the squares in the images? List one English color per image in order, separated by commas. No other words.'
NEW_TOKENS = 16


def make_images(size, count):
    """해상도에 관계없이 동일한 상대 크기의 색상 사각형을 생성한다."""
    from PIL import Image, ImageDraw
    images = []
    for color in COLORS[:count]:
        image = Image.new('RGB', (size, size), 'white')
        ImageDraw.Draw(image).rectangle((size*3//14, size*3//14, size*11//14, size*11//14), fill=color)
        images.append(image)
    return images


def percentile(values, q):
    """선형 보간 분위수를 계산한다."""
    values = sorted(values)
    i = (len(values)-1)*q
    lo = int(i)
    return values[lo] + (values[min(lo+1, len(values)-1)]-values[lo])*(i-lo)


class TokenTimer:
    """프롬프트 전송을 제외하고 CPU에 도착한 생성 토큰의 시각을 기록한다."""
    def __init__(self):
        self.prompt_seen = False
        self.times = []
        self.ids = []
        self.ended = False

    def put(self, value):
        now = time.perf_counter()
        if not self.prompt_seen:
            self.prompt_seen = True
            return
        ids = value.reshape(-1).tolist()
        if len(ids) != 1:
            raise RuntimeError('단일 요청의 토큰별 스트리밍만 지원합니다.')
        self.times.append(now)
        self.ids.extend(ids)

    def end(self):
        self.ended = True


class StageTimer:
    """Vision Encoder와 언어 모델 본체의 CUDA 이벤트 구간을 기록한다."""
    def __init__(self, torch, model):
        self.torch = torch
        self.events = {'vision': [], 'language': []}
        self.handles = []
        for name, module in [('vision', model.model.visual), ('language', model.model.language_model)]:
            self.handles.append(module.register_forward_pre_hook(self.pre(name)))
            self.handles.append(module.register_forward_hook(self.post(name)))

    def pre(self, name):
        def hook(module, args):
            start = self.torch.cuda.Event(enable_timing=True)
            end = self.torch.cuda.Event(enable_timing=True)
            start.record()
            self.events[name].append((start, end))
        return hook

    def post(self, name):
        def hook(module, args, output):
            self.events[name][-1][1].record()
        return hook

    def reset(self):
        for values in self.events.values():
            values.clear()

    def durations(self):
        return {name: [a.elapsed_time(b) for a, b in events] for name, events in self.events.items()}

    def close(self):
        for handle in self.handles:
            handle.remove()


def write_csv(path, rows):
    """레코드와 원시 측정값을 CSV로 저장한다."""
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(processor, images):
    """이미지 개수에 맞춘 대화 템플릿과 CPU 입력을 생성한다."""
    messages = [{'role': 'user', 'content': [{'type': 'image'} for _ in images] +
                 [{'type': 'text', 'text': QUESTION}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], images=images, return_tensors='pt')


def validate_inputs(inputs, config, size, count):
    """실제 처리 해상도와 시각 토큰 수를 모델 설정과 대조한다."""
    grid = inputs['image_grid_thw'].tolist()
    patch = int(config.vision_config.patch_size)
    merge = int(config.vision_config.spatial_merge_size)
    actual = int((inputs['input_ids'] == config.image_token_id).sum())
    expected = sum(t*h*w//(merge*merge) for t,h,w in grid)
    if len(grid) != count or any(t != 1 or h*patch != size or w*patch != size for t,h,w in grid):
        raise RuntimeError(f'이미지 처리 해상도 불일치: {grid}, {size}, {count}')
    if actual != expected or actual != count*(size//(patch*merge))**2:
        raise RuntimeError(f'시각 토큰 불일치: {actual}, {expected}')
    return {'grid': grid, 'visual_tokens': actual, 'input_tokens': inputs['input_ids'].shape[1]}


def measure(torch, model, processor, stages, images, size, count, generation_config):
    """전처리, 전송, 토큰 도착 시간 및 단계별 GPU 이벤트 구간을 측정한다."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stages.reset()
    streamer = TokenTimer()
    t0 = time.perf_counter()
    cpu = prepare(processor, images)
    t1 = time.perf_counter()
    gpu = cpu.to('cuda:0')
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**gpu, generation_config=generation_config, streamer=streamer)
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    ids = generated[0, gpu['input_ids'].shape[1]:].tolist()
    durations = stages.durations()
    if len(ids) != NEW_TOKENS or ids != streamer.ids or not streamer.ended:
        raise RuntimeError(f'고정 길이 또는 스트리머 검증 실패: {len(ids)}')
    if len(durations['vision']) != 1 or len(durations['language']) != len(ids):
        raise RuntimeError(f'단계 호출 수 검증 실패: { {k:len(v) for k,v in durations.items()} }')
    row = {'size':size, 'image_count':count, 'input_tokens':gpu['input_ids'].shape[1],
           'output_tokens':len(ids), 'preprocess_ms':(t1-t0)*1000, 'h2d_ms':(t2-t1)*1000,
           'vision_ms':durations['vision'][0], 'llm_prefill_ms':durations['language'][0],
           'llm_decode_mean_ms':statistics.mean(durations['language'][1:]),
           'ttft_ms':(streamer.times[0]-t0)*1000, 'generation_ttft_ms':(streamer.times[0]-t2)*1000,
           'tpot_ms':(streamer.times[-1]-streamer.times[0])*1000/(len(ids)-1),
           'latency_ms':(t3-t0)*1000, 'throughput_tok_s':len(ids)/(t3-t0),
           'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
           'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
    details = {'output_ids':ids, 'token_arrival_ms':[(x-t0)*1000 for x in streamer.times],
               'language_forward_ms':durations['language']}
    return row, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--output', type=Path, default=ROOT/'results'/'benchmark')
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error('warmup은 0 이상, repeats는 1 이상이어야 합니다.')
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, GenerationConfig

    # 첫 검증에서 실행한 정확한 모델 revision만 오프라인으로 불러온다.
    smoke = json.loads((ROOT/'results'/'smoke'/'result.json').read_text(encoding='utf-8'))
    snapshot = Path(snapshot_download(MODEL, revision=smoke['revision'], local_files_only=True))
    if check_snapshot(snapshot):
        raise RuntimeError('모델 캐시가 불완전합니다.')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 GPU가 필요합니다.')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out/'inputs').mkdir()
    processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(snapshot), local_files_only=True,
                    dtype=torch.bfloat16, attn_implementation='sdpa').eval().to('cuda:0')
    # 정답 확인은 자연 종료, 성능 측정은 정확히 16개 토큰으로 통제한다.
    common = dict(do_sample=False, num_beams=1, use_cache=True,
                  eos_token_id=model.generation_config.eos_token_id,
                  pad_token_id=model.generation_config.pad_token_id,
                  bos_token_id=model.generation_config.bos_token_id)
    quality_config = GenerationConfig(**common, max_new_tokens=16)
    perf_config = GenerationConfig(**common, min_new_tokens=NEW_TOKENS, max_new_tokens=NEW_TOKENS)
    cases = {}
    validation = []
    for size, count in CASES:
        images = make_images(size,count)
        for i, image in enumerate(images):
            image.save(out/'inputs'/f'{size}_{count}_{i+1}.png')
        cpu = prepare(processor, images)
        info = validate_inputs(cpu, model.config, size, count)
        gpu = cpu.to('cuda:0')
        with torch.inference_mode():
            output = model.generate(**gpu, generation_config=quality_config)
        ids = output[0,gpu['input_ids'].shape[1]:].tolist()
        answer = processor.decode(ids, skip_special_tokens=True).strip()
        words = re.findall(r'[a-z]+', answer.lower())
        correct = words == list(COLORS[:count])
        validation.append(dict(size=size,image_count=count,**info,answer=answer,
                               expected=list(COLORS[:count]),correct=correct,output_ids=ids))
        cases[(size,count)] = (images,info)
        del cpu,gpu,output
        print(f'{size}x{size} images={count} visual_tokens={info["visual_tokens"]} answer={answer!r} correct={correct}', flush=True)
    save_json(out/'validation.json', validation)
    save_json(out/'metadata.json', {'model':MODEL,'revision':snapshot.name,'dtype':str(model.dtype),
              'attention':'sdpa','processor_use_fast':True,'processor_class':type(processor.image_processor).__name__,
              'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__, 'warmup':args.warmup,
              'repeats':args.repeats,'cases':[list(x) for x in CASES],'batch_size':1,
              'quality_generation':quality_config.to_dict(),'performance_generation':perf_config.to_dict(),
              'question':QUESTION,'seed':42,'scope':'PIL images in memory; no disk decode, HTTP, or queue time',
              'stage_timing':'CUDA event spans of vision and language_model; excludes LM head from language timings',
              'ttft':'CPU preprocess start to first generated token received by streamer; per-token CPU copy included'})
    stages = StageTimer(torch,model)
    rows, raw = [], []
    try:
        for (size,count),(images,info) in cases.items():
            for _ in range(args.warmup):
                measure(torch,model,processor,stages,images,size,count,perf_config)
        # 조건 순서를 반복마다 섞어 온도 및 실행 순서의 편향을 줄인다.
        rng = random.Random(42)
        for rep in range(args.repeats):
            order = list(CASES)
            rng.shuffle(order)
            for size,count in order:
                images,info = cases[(size,count)]
                row, details = measure(torch,model,processor,stages,images,size,count,perf_config)
                row.update(repeat=rep+1, visual_tokens=info['visual_tokens'])
                rows.append(row)
                raw.append({**row,**details})
            write_csv(out/'samples.csv',rows)
            save_json(out/'samples.json',raw)
            print(f'Repeat {rep+1}/{args.repeats} complete',flush=True)
    finally:
        stages.close()
    summary = []
    metrics = [key for key in rows[0] if key.endswith(('_ms','_bytes','_tok_s'))]
    for size,count in CASES:
        group = [r for r in rows if (r['size'],r['image_count'])==(size,count)]
        entry = {'size':size,'image_count':count,'visual_tokens':group[0]['visual_tokens'],'samples':len(group)}
        for metric in metrics:
            vals = [r[metric] for r in group]
            entry.update({f'{metric}_mean':statistics.mean(vals),f'{metric}_p50':percentile(vals,.5),
                          f'{metric}_p95':percentile(vals,.95),f'{metric}_min':min(vals),f'{metric}_max':max(vals)})
        summary.append(entry)
        print(f'{size:4} images={count} visual={entry["visual_tokens"]:4} '
              f'TTFT P50={entry["ttft_ms_p50"]:.3f} ms vision={entry["vision_ms_p50"]:.3f} ms '
              f'LLM prefill={entry["llm_prefill_ms_p50"]:.3f} ms TPOT={entry["tpot_ms_p50"]:.3f} ms '
              f'output={entry["throughput_tok_s_p50"]:.2f} tok/s peak={entry["peak_allocated_bytes_p50"]/2**20:.2f} MiB',flush=True)
    write_csv(out/'summary.csv',summary)
    save_json(out/'summary.json',summary)
    print(f'Benchmark: requests={len(rows)} output_tokens={sum(r["output_tokens"] for r in rows)} '
          f'quality={sum(v["correct"] for v in validation)}/{len(validation)}')
    print('Output:',out)


if __name__ == '__main__':
    main()
