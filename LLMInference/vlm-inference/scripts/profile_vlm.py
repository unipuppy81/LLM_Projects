"""기존 VLM 벤치마크의 이미지와 설정을 재사용하여 Nsight Systems로 추적한다."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from inspect_vlm import MODEL, ROOT, check_snapshot, save_json
from benchmark_vlm import CASES, QUESTION, NEW_TOKENS, StageTimer, measure, prepare, validate_inputs


class ProfileStages(StageTimer):
    """기존 CUDA 이벤트 측정에 단계별 NVTX 범위를 추가한다."""
    def __init__(self, torch, model):
        self.label = ''
        super().__init__(torch, model)

    def pre(self, name):
        record = super().pre(name)
        def hook(module, args):
            phase = 'vision' if name == 'vision' else ('prefill' if not self.events[name] else 'decode')
            self.torch.cuda.nvtx.range_push(f'{self.label}_{phase}')
            record(module, args)
        return hook

    def post(self, name):
        record = super().post(name)
        def hook(module, args, output):
            try:
                record(module, args, output)
            finally:
                self.torch.cuda.nvtx.range_pop()
        return hook


def capture(out, warmup, repeats):
    """워밍업을 제외한 요청을 수집하고 토큰 및 단계 호출 수를 검증한다."""
    import torch
    import torch.cuda.profiler
    from PIL import Image
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, GenerationConfig

    source = ROOT / 'results' / 'benchmark'
    meta = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
    if meta['model'] != MODEL or meta['question'] != QUESTION or meta['dtype'] != 'torch.bfloat16':
        raise RuntimeError('기존 벤치마크 설정 불일치')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 GPU 필요')
    snapshot = Path(snapshot_download(MODEL, revision=meta['revision'], local_files_only=True))
    if check_snapshot(snapshot):
        raise RuntimeError('모델 캐시 불완전')
    processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True,
                                              use_fast=meta['processor_use_fast'])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(snapshot), local_files_only=True, dtype=torch.bfloat16,
        attn_implementation=meta['attention']).eval().to('cuda:0')
    config = GenerationConfig.from_dict(meta['performance_generation'])
    if config.min_new_tokens != NEW_TOKENS or config.max_new_tokens != NEW_TOKENS:
        raise RuntimeError('생성 길이 설정 불일치')
    cases = []
    for size, count in CASES:
        images = []
        for i in range(1, count + 1):
            with Image.open(source / 'inputs' / f'{size}_{count}_{i}.png') as image:
                images.append(image.convert('RGB'))
        info = validate_inputs(prepare(processor, images), model.config, size, count)
        cases.append((size, count, images, info))
    save_json(out / 'metadata.json', dict(model=MODEL, revision=snapshot.name,
              dtype=str(model.dtype), attention=meta['attention'],
              processor_use_fast=meta['processor_use_fast'], torch=torch.__version__,
              gpu=torch.cuda.get_device_name(0), warmup=warmup, repeats=repeats,
              generation_config=config.to_dict(), question=QUESTION,
              cases=[dict(size=s, image_count=c, **info) for s,c,_,info in cases],
              scope='기존 PIL 입력, 요청 전체 및 Vision/LLM 본체 NVTX 구간; 프로파일러 오버헤드 포함'))
    stages = ProfileStages(torch, model)
    rows = []
    try:
        for s,c,images,_ in cases:
            stages.label = f'R{s}_I{c}'
            for _ in range(warmup):
                measure(torch, model, processor, stages, images, s, c, config)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for s,c,images,info in cases:
                stages.label = f'R{s}_I{c}'
                for rep in range(1, repeats+1):
                    torch.cuda.nvtx.range_push(f'{stages.label}_request')
                    try:
                        row, details = measure(torch, model, processor, stages, images, s, c, config)
                    finally:
                        torch.cuda.nvtx.range_pop()
                    rows.append(dict(**row, **details, repeat=rep, visual_tokens=info['visual_tokens']))
                print(f'{stages.label}: {repeats}/{repeats} PASS', flush=True)
            torch.cuda.synchronize()
            # 수집 종료 전에 원시 요청 기록을 남긴다.
            save_json(out / 'capture_samples.json', rows)
        finally:
            torch.cuda.profiler.stop()
    finally:
        stages.close()
    print(f'Profiling complete: {len(rows)} requests, {sum(r["output_tokens"] for r in rows)} tokens', flush=True)


def run_logged(command, log):
    """명령 실행 결과를 로그에 보존하고 실패를 전파한다."""
    with log.open('x', encoding='utf-8') as f:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', bufsize=1) as proc:
            for line in proc.stdout:
                print(line, end='', flush=True)
                f.write(line)
                f.flush()
            status = proc.wait()
        if status:
            raise subprocess.CalledProcessError(status, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'profile')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeats', type=int, default=3)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--capture', action='store_true', help=argparse.SUPPRESS)
    modes.add_argument('--stats-only', action='store_true', help='기존 리포트에서 통계만 추출')
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error('warmup은 0 이상, repeats는 1 이상')
    out = args.output.resolve()
    if args.capture:
        capture(out, args.warmup, args.repeats)
        return
    nsys = shutil.which('nsys')
    if not nsys:
        raise RuntimeError('PATH에서 nsys를 찾지 못했습니다.')
    prefix = out / 'vlm'
    report = prefix.with_suffix('.nsys-rep')
    stats = [nsys, 'stats', '--report', 'cuda_gpu_kern_sum,cuda_api_sum,nvtx_gpu_proj_sum', str(report)]
    if args.stats_only:
        if not report.is_file() or not report.stat().st_size:
            raise FileNotFoundError(report)
        # 기존 통계 로그도 덮어쓰지 않는다.
        log = out / 'stats.log'
        i = 1
        while log.exists():
            log = out / f'stats_{i}.log'
            i += 1
        run_logged(stats, log)
    else:
        out.mkdir(parents=True, exist_ok=False)
        cmd = [nsys, 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
               '--capture-range=cudaProfilerApi', '--capture-range-end=stop', '--kill=none',
               '-o', str(prefix), sys.executable, str(Path(__file__).resolve()), '--capture',
               '--output', str(out), '--warmup', str(args.warmup), '--repeats', str(args.repeats)]
        save_json(out / 'commands.json', {'profile':cmd, 'stats':stats})
        run_logged(cmd, out / 'profile.log')
        if not report.is_file() or not report.stat().st_size:
            raise FileNotFoundError(report)
        run_logged(stats, out / 'stats.log')
    print(f'Output: {out}')


if __name__ == '__main__':
    main()
