"""VLM 환경, 모델 캐시, 소스 경로 및 단일 이미지 추론을 확인한다."""
import argparse
import hashlib
import importlib.metadata as md
import inspect
import json
import shutil
import subprocess
import sys
from pathlib import Path

MODEL = 'Qwen/Qwen2.5-VL-3B-Instruct'
ROOT = Path(__file__).resolve().parents[1]


def save_json(path, value):
    """측정값을 JSON 파일로 저장한다."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def check_snapshot(path):
    """가중치 인덱스에 기록된 모든 샤드와 필수 설정 파일을 확인한다."""
    required = {'config.json', 'preprocessor_config.json', 'tokenizer_config.json',
                'tokenizer.json', 'model.safetensors.index.json'}
    index = path / 'model.safetensors.index.json'
    if index.is_file():
        required.update(json.loads(index.read_text())['weight_map'].values())
    return sorted(name for name in required if not (path / name).is_file()
                  or (path / name).stat().st_size == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='캐시가 불완전한 경우 모델 다운로드 허용')
    args = parser.parse_args()
    import torch
    from PIL import Image, ImageDraw
    from huggingface_hub import snapshot_download, constants
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as source

    results = ROOT / 'results'
    results.mkdir(exist_ok=True)
    versions = {}
    for name in ('torch', 'transformers', 'vllm', 'triton', 'Pillow', 'torchvision',
                 'huggingface-hub', 'safetensors', 'accelerate', 'qwen-vl-utils'):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    env = {'python': sys.version, 'executable': sys.executable, 'packages': versions,
           'cuda_runtime': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
           'gpu_count': torch.cuda.device_count(), 'model': MODEL,
           'cache_dir': str(constants.HF_HUB_CACHE)}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        env.update(gpu=p.name, gpu_total_bytes=total, gpu_free_bytes=free,
                   compute_capability=list(torch.cuda.get_device_capability(0)),
                   bf16_supported=torch.cuda.is_bf16_supported())
    save_json(results / 'environment.json', env)
    print(json.dumps(env, ensure_ascii=False, indent=2), flush=True)
    if shutil.which('nvidia-smi'):
        smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        (results / 'nvidia-smi.txt').write_text(smi.stdout + smi.stderr, encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], check=True,
                   stdout=(ROOT / 'constraints.txt').open('w', encoding='utf-8'))

    # 실제 설치된 버전의 클래스와 파일 해시를 보존한다.
    source_path = Path(inspect.getfile(source))
    review = {'file': str(source_path), 'sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(), 'classes': []}
    for name, cls in inspect.getmembers(source, inspect.isclass):
        if cls.__module__ != source.__name__ or not name.startswith('Qwen2_5'):
            continue
        lines, first = inspect.getsourcelines(cls)
        review['classes'].append({'name': name, 'start_line': first, 'end_line': first + len(lines) - 1})
    save_json(results / 'source_review.json', review)
    (results / 'modeling_qwen2_5_vl.py.txt').write_bytes(source_path.read_bytes())
    print('Source classes:', len(review['classes']), flush=True)

    # 기본 실행은 네트워크에 접근하지 않는다. 불완전한 캐시는 명시적 옵션으로 보완한다.
    snapshot = None
    try:
        snapshot = Path(snapshot_download(MODEL, local_files_only=True))
    except LocalEntryNotFoundError:
        pass
    missing = check_snapshot(snapshot) if snapshot else ['snapshot']
    print('Cache:', str(snapshot) if snapshot else 'NOT FOUND', 'missing:', missing, flush=True)
    if missing:
        if not args.download:
            print('CACHE_MISS: 다운로드는 --download 옵션으로 허용해야 합니다.', flush=True)
            return
        snapshot = Path(snapshot_download(MODEL, revision=snapshot.name if snapshot else 'main',
                                         allow_patterns=['*.json', '*.txt', '*.safetensors']))
        missing = check_snapshot(snapshot)
        if missing:
            raise RuntimeError(f'모델 캐시 불완전: {missing}')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 지원 GPU가 필요합니다.')
    out = results / 'smoke'
    if (out / 'result.json').exists():
        raise FileExistsError(f'기존 결과 보존: {out / "result.json"}')
    out.mkdir(exist_ok=True)
    # 합성 이미지의 정답은 red이며 외부 이미지 다운로드가 필요 없다.
    image = Image.new('RGB', (448, 448), 'white')
    ImageDraw.Draw(image).rectangle((96, 96, 352, 352), fill='red')
    image.save(out / 'input.png')
    question = 'What color is the square? Answer with one English color word only.'
    processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors='pt')
    grid = inputs['image_grid_thw'].tolist()
    print('Loading model:', snapshot.name, flush=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(snapshot), local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa'
    ).eval().to('cuda:0')
    merge = int(model.config.vision_config.spatial_merge_size)
    image_id = int(model.config.image_token_id)
    tokens = int((inputs['input_ids'] == image_id).sum().item())
    expected = sum(t*h*w//(merge*merge) for t,h,w in grid)
    if tokens != expected:
        raise RuntimeError(f'시각 토큰 불일치: {tokens} != {expected}')
    inputs = inputs.to('cuda:0')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=8, use_cache=True)
    torch.cuda.synchronize()
    ids = generated[0, inputs['input_ids'].shape[1]:].tolist()
    answer = processor.decode(ids, skip_special_tokens=True).strip()
    result = {'model': MODEL, 'revision': snapshot.name, 'dtype': str(model.dtype),
              'attention': 'sdpa', 'image_size': list(image.size), 'question': question,
              'prompt': prompt, 'input_tokens': inputs['input_ids'].shape[1],
              'image_grid_thw': grid, 'spatial_merge_size': merge, 'visual_tokens': tokens,
              'expected_visual_tokens': expected, 'output_token_ids': ids, 'answer': answer,
              'expected_answer': 'red', 'correct': answer.lower().strip(' .!') == 'red',
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
              'parameter_count': sum(p.numel() for p in model.parameters())}
    save_json(out / 'result.json', result)
    print(f'Image grid={grid}, visual_tokens={tokens}, expected={expected}')
    print(f'Answer={answer!r}, correct={result["correct"]}')
    print(f'Peak allocated={result["peak_allocated_bytes"]/2**20:.2f} MiB')
    print('Output:', out)


if __name__ == '__main__':
    main()
