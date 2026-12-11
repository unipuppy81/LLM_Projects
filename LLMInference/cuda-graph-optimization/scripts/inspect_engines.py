"""추론 엔진 비교를 위한 기존 환경과 로컬 모델을 조사한다.

패키지 설치, 모델 다운로드, 서버 시작, GPU 모델 적재를 수행하지 않는다.
"""
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('torch', 'transformers', 'vllm', 'sglang', 'sgl-kernel',
            'tensorrt-llm', 'tensorrt', 'lmdeploy', 'llama-cpp-python',
            'triton', 'flash-attn', 'flashinfer-python', 'xformers',
            'huggingface-hub', 'safetensors', 'numpy', 'httpx', 'requests')
COMMANDS = ('vllm', 'sglang', 'trtllm-serve', 'trtllm-build', 'lmdeploy',
            'llama-server', 'llama-cli', 'llama-bench', 'ollama', 'docker', 'nsys')


def run(args, timeout=20):
    """조회 명령의 종료 상태와 원문을 보존한다."""
    try:
        p = subprocess.run(args, capture_output=True, text=True, errors='replace', timeout=timeout)
        return {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'returncode': None, 'stdout': '', 'stderr': str(exc)}


def version(name):
    """현재 Python 환경의 배포 패키지 버전을 조회한다."""
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def save(path, data):
    """JSON 결과를 UTF-8로 저장한다."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def inventory_cache(cache):
    """캐시 스냅샷의 설정, 토크나이저 및 가중치 파일 존재 여부를 확인한다."""
    out = []
    for repo in sorted(cache.glob('models--*')):
        for snap in sorted((repo / 'snapshots').glob('*')):
            if not snap.is_dir():
                continue
            item = {'model': repo.name.removeprefix('models--').replace('--', '/'),
                    'revision': snap.name, 'path': str(snap), 'missing': []}
            try:
                cfg = json.loads((snap / 'config.json').read_text(encoding='utf-8'))
                item.update(architectures=cfg.get('architectures'), model_type=cfg.get('model_type'),
                            dtype=cfg.get('dtype', cfg.get('torch_dtype')),
                            max_position_embeddings=cfg.get('max_position_embeddings'),
                            quantization_config=cfg.get('quantization_config'))
            except (OSError, ValueError) as exc:
                item['config_error'] = str(exc)
                item['missing'].append('config.json (missing or invalid)')
            if not any((snap / n).is_file() for n in ('tokenizer.json', 'tokenizer.model', 'vocab.json', 'spiece.model')):
                item['missing'].append('tokenizer files')
            weights = []
            for index_name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
                index = snap / index_name
                if index.is_file():
                    try:
                        weights = sorted(set(json.loads(index.read_text(encoding='utf-8'))['weight_map'].values()))
                    except (OSError, ValueError, KeyError) as exc:
                        item['missing'].append(f'{index_name} (invalid: {exc})')
                    break
            else:
                weights = [n for n in ('model.safetensors', 'pytorch_model.bin') if (snap / n).is_file()]
            if not weights:
                item['missing'].append('model weights')
            size = 0
            for name in weights:
                path = snap / name
                if not path.is_file() or path.stat().st_size == 0:
                    item['missing'].append(name)
                else:
                    size += path.stat().st_size
            item.update(weight_files=weights, weight_bytes=size, files_present=not item['missing'])
            out.append(item)
    return out


def discover_local(roots):
    """제한된 프로젝트 경로에서 기존 GGUF, llama.cpp 실행 파일, 가상환경을 찾는다."""
    found = {'gguf': [], 'executables': [], 'environments': [], 'searched_roots': []}
    envs, binaries, models = set(), set(), set()
    skip = {'.git', '__pycache__', 'node_modules', 'site-packages', 'results', 'images', 'analysis', '.cache'}
    for root in roots:
        if not root.is_dir():
            continue
        found['searched_roots'].append(str(root))
        for path, dirs, files in os.walk(root, followlinks=False):
            p = Path(path)
            depth = len(p.relative_to(root).parts)
            if 'pyvenv.cfg' in files:
                envs.add(str(p)); dirs[:] = []; continue
            dirs[:] = [d for d in dirs if d not in skip and not d.startswith('.git')]
            if depth >= 6:
                dirs[:] = []
            for name in files:
                f = p / name
                if name.lower().endswith('.gguf'):
                    try:
                        models.add((str(f), f.stat().st_size))
                    except OSError:
                        pass
                if name in ('llama-server', 'llama-cli', 'llama-bench', 'llama-server.exe', 'llama-cli.exe', 'llama-bench.exe'):
                    binaries.add(str(f))
    found['gguf'] = [{'path': p, 'bytes': n} for p, n in sorted(models)]
    found['executables'] = sorted(binaries)
    found['environments'] = sorted(envs)
    return found


def main():
    """기존 실행 환경의 인벤토리를 생성한다."""
    results = ROOT / 'results'
    results.mkdir(parents=True, exist_ok=True)
    packages = {n: version(n) for n in PACKAGES}
    env = {'python': sys.version, 'executable': sys.executable, 'prefix': sys.prefix,
           'platform': platform.platform(), 'packages': packages,
           'commands': {n: shutil.which(n) for n in COMMANDS},
           'disk_free_bytes': shutil.disk_usage(ROOT).free}
    try:
        import torch
        env.update(torch=torch.__version__, cuda_runtime=torch.version.cuda,
                   cuda_available=torch.cuda.is_available(), gpu_count=torch.cuda.device_count())
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            env.update(gpu=torch.cuda.get_device_name(0), gpu_free_bytes=free,
                       gpu_total_bytes=total, compute_capability=list(torch.cuda.get_device_capability(0)),
                       bf16_supported=torch.cuda.is_bf16_supported())
    except Exception as exc:
        env['torch_error'] = repr(exc)
    smi = run(['nvidia-smi'])
    env['nvidia_smi'] = smi
    (results / 'nvidia-smi.txt').write_text(smi['stdout'] + smi['stderr'], encoding='utf-8')
    if Path('/proc/meminfo').is_file():
        env['host_memory'] = {line.split(':', 1)[0]: line.split(':', 1)[1].strip()
                              for line in Path('/proc/meminfo').read_text().splitlines()
                              if line.startswith(('MemTotal:', 'MemAvailable:', 'SwapTotal:', 'SwapFree:'))}
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        cache = Path(HF_HUB_CACHE).expanduser()
    except ImportError:
        cache = Path(os.environ.get('HF_HUB_CACHE', Path.home() / '.cache/huggingface/hub')).expanduser()
    env['hf_cache'] = str(cache)
    models = inventory_cache(cache)
    local = discover_local([ROOT.parent, Path.home() / 'llama.cpp', Path.home() / 'models',
                            Path('/mnt/c/Projects/LLM_Projects/LLMInference')])
    if env['commands']['docker']:
        env['docker_images'] = run(['docker', 'image', 'ls', '--format', '{{.Repository}}:{{.Tag}}'], timeout=10)
    freeze = run([sys.executable, '-m', 'pip', 'freeze'], timeout=60)
    env['pip_freeze_returncode'] = freeze['returncode']
    if freeze['returncode'] == 0:
        (ROOT / 'constraints.txt').write_text(freeze['stdout'], encoding='utf-8')
    save(results / 'environment.json', env)
    save(results / 'model_inventory.json', models)
    save(results / 'local_inventory.json', local)
    print(f"Python: {sys.executable}\nGPU: {env.get('gpu')} / CUDA: {env.get('cuda_runtime')}")
    print('Packages:', json.dumps(packages, ensure_ascii=False))
    print('Commands:', json.dumps(env['commands'], ensure_ascii=False))
    print(f"Disk free: {env['disk_free_bytes']/2**30:.2f} GiB")
    print('HF cache:', cache)
    for m in models:
        print(f"  {m['model']} {m['revision'][:12]} dtype={m.get('dtype')} "
              f"weights={m['weight_bytes']/2**30:.3f} GiB files_present={m['files_present']}")
    print('Local environments:', local['environments'])
    print('llama.cpp binaries:', local['executables'])
    print('GGUF files:', json.dumps(local['gguf'], ensure_ascii=False))
    if 'docker_images' in env:
        print('Docker images:', env['docker_images']['stdout'] or env['docker_images']['stderr'])
    print('Output:', results)


if __name__ == '__main__':
    main()
