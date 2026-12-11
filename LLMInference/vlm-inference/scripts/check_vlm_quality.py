"""기존 VLM 응답 오류를 동일 이미지와 질문 변경 조건에서 비교한다."""
import argparse
import json
import re
from pathlib import Path

from inspect_vlm import MODEL, ROOT, check_snapshot, save_json
from benchmark_vlm import CASES, COLORS, QUESTION, validate_inputs, write_csv


def question_for(count):
    """이미지 수와 요구하는 색상 단어 수를 명시한다."""
    if count == 1:
        return 'What color is the square? Answer with one English color word only.'
    return (f'There are exactly {count} images, each containing one colored square. '
            f'List exactly {count} English color words, one per image in order, '
            'separated by commas. No other words.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats는 1 이상이어야 합니다.')
    import torch
    from PIL import Image
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, GenerationConfig

    source = ROOT / 'results' / 'benchmark'
    out = ROOT / 'results' / 'quality_check'
    meta = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
    previous = json.loads((source / 'validation.json').read_text(encoding='utf-8'))
    if meta['model'] != MODEL or meta['question'] != QUESTION:
        raise RuntimeError('기존 실험 설정 불일치')
    snapshot = Path(snapshot_download(MODEL, revision=meta['revision'], local_files_only=True))
    if check_snapshot(snapshot):
        raise RuntimeError('모델 캐시가 불완전합니다.')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 GPU가 필요합니다.')
    if out.exists():
        raise FileExistsError(f'기존 결과 보존: {out}')
    processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True,
                                              use_fast=meta['processor_use_fast'])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(snapshot), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation=meta['attention']).eval().to('cuda:0')
    config = GenerationConfig.from_dict(meta['quality_generation'])
    eos_ids = config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / 'metadata.json', {'model': MODEL, 'revision': snapshot.name,
              'dtype': str(model.dtype), 'attention': meta['attention'],
              'processor_use_fast': meta['processor_use_fast'], 'repeats': args.repeats,
              'generation_config': config.to_dict(), 'source': 'results/benchmark/inputs',
              'scope': '기존 합성 이미지에 대한 응답 및 종료 조건 비교; 성능 측정 아님'})
    rows = []
    for size, count in CASES:
        # 기존 벤치마크에 저장된 이미지 자체를 재사용한다.
        images = []
        for i in range(1, count + 1):
            with Image.open(source / 'inputs' / f'{size}_{count}_{i}.png') as image:
                images.append(image.convert('RGB'))
        baseline = next(v for v in previous if v['size'] == size and v['image_count'] == count)
        for variant, question in [('original', QUESTION), ('count_specific', question_for(count))]:
            messages = [{'role': 'user', 'content': [{'type': 'image'} for _ in images] +
                         [{'type': 'text', 'text': question}]}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            cpu = processor(text=[prompt], images=images, return_tensors='pt')
            info = validate_inputs(cpu, model.config, size, count)
            gpu = cpu.to('cuda:0')
            correct_count = 0
            for repeat in range(1, args.repeats + 1):
                with torch.inference_mode():
                    result = model.generate(**gpu, generation_config=config)
                ids = result[0, gpu['input_ids'].shape[1]:].tolist()
                answer = processor.decode(ids, skip_special_tokens=True).strip()
                words = re.findall(r'[a-z]+', answer.lower())
                expected = list(COLORS[:count])
                correct = words == expected
                correct_count += int(correct)
                row = dict(size=size, image_count=count, variant=variant, repeat=repeat,
                           question=question, **info, expected=expected, answer=answer,
                           output_ids=ids, generated_tokens=len(ids), correct=correct,
                           expected_prefix=words[:count] == expected,
                           eos_reached=bool(ids and ids[-1] in eos_ids),
                           reached_limit=len(ids) == config.max_new_tokens,
                           original_output_match=ids == baseline['output_ids'])
                rows.append(row)
                print(f'{size} images={count} {variant} {repeat}/{args.repeats} '
                      f'answer={answer!r} correct={correct} eos={row["eos_reached"]}', flush=True)
                del result
            print(f'{size} images={count} {variant}: {correct_count}/{args.repeats} PASS', flush=True)
            del gpu, cpu
            save_json(out / 'samples.json', rows)
    write_csv(out / 'samples.csv', rows)
    summary = []
    for size, count in CASES:
        for variant in ('original', 'count_specific'):
            group = [r for r in rows if (r['size'], r['image_count'], r['variant']) == (size, count, variant)]
            summary.append(dict(size=size, image_count=count, variant=variant, repeats=len(group),
                                correct=sum(r['correct'] for r in group),
                                expected_prefix=sum(r['expected_prefix'] for r in group),
                                eos_reached=sum(r['eos_reached'] for r in group),
                                reached_limit=sum(r['reached_limit'] for r in group),
                                unique_sequences=len({tuple(r['output_ids']) for r in group})))
    write_csv(out / 'summary.csv', summary)
    save_json(out / 'summary.json', summary)
    print('Output:', out)


if __name__ == '__main__':
    main()
