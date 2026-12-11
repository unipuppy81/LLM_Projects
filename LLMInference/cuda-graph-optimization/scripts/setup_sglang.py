"""SGLang 전용 환경 설치와 기존 공통 입력의 HTTP 추론 검증을 수행한다."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from check_engine_servers import (
    ROOT, ALIAS, load_assets, free_port, gpu_snapshot, http_json,
    running_server, save,
)

ENV = ROOT / '.venv-sglang'
PYTHON = ENV / 'bin' / 'python'
TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'
PINS = ('torch==2.8.0+cu128', 'torchvision==0.23.0+cu128',
        'torchaudio==2.8.0+cu128', 'triton==3.4.0',
        'cuda-python==12.8.0', 'compressed-tensors==0.11.0',
        'huggingface-hub==0.36.2', 'numpy==2.2.6')


def new_output():
    """재시도할 때 기존 결과를 덮어쓰지 않는다."""
    base = ROOT / 'results' / 'sglang_setup'
    out = base
    i = 2
    while out.exists():
        out = base.with_name(f'{base.name}_{i}')
        i += 1
    out.mkdir(parents=True)
    return out


def run_logged(cmd, path, env):
    """실행 명령과 표준 출력 및 오류를 기록한다."""
    with path.open('w', encoding='utf-8') as log:
        log.write('$ ' + repr(cmd) + '\n')
        log.flush()
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors='replace', env=env) as proc:
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            status = proc.wait()
    if status:
        raise subprocess.CalledProcessError(status, cmd)


def main():
    """공용 환경을 변경하지 않고 설치·검증·서버 종료를 수행한다."""
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('Python 3.10 환경에서 실행하세요.')
    assets = load_assets()
    original = json.loads((ROOT / 'results/server_check/inputs.json').read_text())
    prompt = original['prompt']
    expected = len(original['token_ids'])
    out = new_output()
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    env.update(PYTHONNOUSERSITE='1', PIP_REQUIRE_VIRTUALENV='1',
               VIRTUAL_ENV=str(ENV), PATH=str(ENV / 'bin') + os.pathsep + env.get('PATH', ''))
    data = {'status': 'ERROR', 'environment': str(ENV), 'model': assets['hf'],
            'expected_prompt_tokens': expected, 'before_setup_gpu': gpu_snapshot()}
    try:
        if not PYTHON.is_file():
            run_logged([sys.executable, '-m', 'venv', str(ENV)], out / 'venv.log', env)
        constraints = out / 'install_constraints.txt'
        constraints.write_text('\n'.join(PINS) + '\n', encoding='utf-8')
        pip = [str(PYTHON), '-m', 'pip']
        run_logged(pip + ['install', '--index-url', TORCH_INDEX, *PINS[:3]],
                   out / 'torch_install.log', env)
        run_logged(pip + ['install', '--index-url', 'https://pypi.org/simple',
                          '--extra-index-url', TORCH_INDEX, '-c', str(constraints),
                          'sglang[srt]==0.5.2', 'numpy==2.2.6', 'huggingface-hub==0.36.2'],
                   out / 'sglang_install.log', env)
        run_logged(pip + ['check'], out / 'pip_check.log', env)
        freeze = subprocess.run(pip + ['freeze'], capture_output=True, text=True,
                                check=True, env=env)
        (out / 'constraints.txt').write_text(freeze.stdout, encoding='utf-8')
        check = ('import torch, sglang, sgl_kernel, transformers; '
                 'print(torch.__version__, torch.version.cuda, transformers.__version__); '
                 'assert torch.cuda.is_available() and torch.version.cuda == "12.8"; '
                 'assert torch.__version__.startswith("2.8.0"); '
                 'print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); '
                 'print(torch.ones(4,device="cuda",dtype=torch.float16).sum().item())')
        run_logged([str(PYTHON), '-c', check], out / 'cuda_check.log', env)
        help_cmd = [str(PYTHON), '-m', 'sglang.launch_server', '--help']
        run_logged(help_cmd, out / 'help.txt', env)
        port = free_port()
        base = f'http://127.0.0.1:{port}'
        cmd = [str(PYTHON), '-m', 'sglang.launch_server', '--model-path', assets['hf']['path'],
               '--served-model-name', ALIAS, '--host', '127.0.0.1', '--port', str(port),
               '--dtype', 'float16', '--context-length', '2048', '--max-running-requests', '1',
               '--mem-fraction-static', '0.75', '--disable-radix-cache', '--disable-cuda-graph',
               '--attention-backend', 'triton', '--sampling-backend', 'pytorch']
        data['command'] = cmd
        data['before_server_gpu'] = gpu_snapshot()
        save(out / 'metadata.json', data)
        # 재사용하는 서버 관리 함수가 현재 프로세스의 환경을 복사한다.
        os.environ.update(VIRTUAL_ENV=str(ENV), PATH=env['PATH'], PYTHONNOUSERSITE='1')
        os.environ.pop('PYTHONPATH', None)
        os.environ.pop('PYTHONHOME', None)
        print('SGLang 서버 시작', flush=True)
        with running_server(cmd, out / 'server.log', base, timeout=900) as models:
            data['models'] = models
            data['server_ready_gpu'] = gpu_snapshot()
            payload = {'model': models['data'][0]['id'], 'prompt': prompt,
                       'temperature': 0.0, 'max_tokens': 32, 'stream': False}
            data['request'] = payload
            response = http_json(base, '/v1/completions', payload, timeout=180)
            data['response'] = response
            answer = response['choices'][0]['text'].strip()
            usage = response.get('usage') or {}
            match = usage.get('prompt_tokens') == expected
            quality = bool(re.fullmatch(r'5[.!]?', answer))
            data.update(answer=answer, prompt_count_match=match, quality_pass=quality,
                        status='PASS' if match and quality else 'FAIL', after_request_gpu=gpu_snapshot())
            print(f'SGLang: answer={answer!r} prompt_tokens={usage.get("prompt_tokens")} '
                  f'expected={expected} quality={quality} status={data["status"]}', flush=True)
    except Exception as exc:
        data.update(status='ERROR', error=repr(exc))
        print(f'SGLang ERROR: {exc}', flush=True)
    finally:
        data['after_shutdown_gpu'] = gpu_snapshot()
        save(out / 'metadata.json', data)
        print(f'Output: {out}', flush=True)
    return int(data['status'] != 'PASS')


if __name__ == '__main__':
    sys.exit(main())
