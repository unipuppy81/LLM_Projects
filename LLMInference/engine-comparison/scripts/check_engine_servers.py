"""기존 vLLM과 llama.cpp 서버의 단일 GPU 실행 및 HTTP 호환성을 검증한다.

모델 다운로드 및 패키지 설치 없이 로컬 인벤토리의 모델을 사용한다.
서버 실행·종료 함수는 이후 공통 벤치마크에서도 재사용할 수 있다.
"""
import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REVISION_PREFIX = '989aa7980e4c'
ALIAS = 'qwen25-1.5b'
OPENER = build_opener(ProxyHandler({}))


def save(path, obj):
    """실측 기록을 JSON으로 저장한다."""
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def load_assets():
    """환경 조사 결과에서 정확한 모델과 서버 바이너리를 선택한다."""
    results = ROOT / 'results'
    models = json.loads((results / 'model_inventory.json').read_text())
    local = json.loads((results / 'local_inventory.json').read_text())
    env = json.loads((results / 'environment.json').read_text())
    matches = [m for m in models if m['model'] == MODEL and m['files_present']
               and m['revision'].startswith(REVISION_PREFIX)]
    if len(matches) != 1:
        raise RuntimeError('지정된 HF 모델 스냅샷을 찾을 수 없습니다.')
    ggufs = [Path(m['path']) for m in local['gguf']
             if Path(m['path']).name == 'qwen2.5-1.5b-f16.gguf']
    bins = [Path(p) for p in local['executables'] if Path(p).name == 'llama-server']
    if len(ggufs) != 1 or len(bins) != 1:
        raise RuntimeError('GGUF 또는 llama-server 경로가 유일하지 않습니다.')
    assets = {'hf': matches[0], 'gguf': str(ggufs[0]), 'llama': str(bins[0]),
              'vllm': env['commands']['vllm']}
    for p in (assets['hf']['path'], assets['gguf'], assets['llama'], assets['vllm']):
        if not p or not Path(p).exists():
            raise RuntimeError(f'로컬 파일 없음: {p}')
    return assets


def http_json(base, path, payload=None, timeout=30):
    """프록시를 거치지 않고 로컬 서버에 JSON 요청을 전송한다."""
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = Request(base + path, data=data, headers={'Content-Type': 'application/json'})
    with OPENER.open(req, timeout=timeout) as response:
        return json.load(response)


def free_port():
    """현재 사용되지 않는 로컬 포트를 선택한다."""
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def gpu_snapshot():
    """전체 장치 메모리와 전력 상태를 조회한다."""
    p = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,power.draw,power.limit',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
    return {'returncode': p.returncode, 'stdout': p.stdout.strip(), 'stderr': p.stderr.strip()}


def capture_cli(binary, args, target):
    """실제 설치 버전의 CLI 도움말 또는 버전 정보를 보존한다."""
    p = subprocess.run([binary, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, errors='replace', timeout=90)
    target.write_text(p.stdout, encoding='utf-8')
    return p.stdout, p.returncode


def command_for(engine, assets, port, help_text):
    """공통 FP16 조건에서 단일 요청 서버 실행 명령을 구성한다."""
    if engine == 'vllm':
        return [assets['vllm'], 'serve', assets['hf']['path'], '--served-model-name', ALIAS,
                '--host', '127.0.0.1', '--port', str(port), '--dtype', 'float16',
                '--max-model-len', '2048', '--max-num-seqs', '1',
                '--gpu-memory-utilization', '0.85', '--no-enable-prefix-caching',
                '--generation-config', 'vllm', '--enforce-eager']
    cmd = [assets['llama'], '-m', assets['gguf'], '--host', '127.0.0.1', '--port', str(port),
           '-ngl', '99', '-c', '2048', '-np', '1', '-ctk', 'f16', '-ctv', 'f16']
    if '--no-cache-prompt' in help_text:
        cmd.append('--no-cache-prompt')
    return cmd


@contextmanager
def running_server(cmd, log_path, base, timeout=600):
    """서버 준비를 확인하고 예외 발생 시에도 프로세스 그룹을 종료한다."""
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='0')
    with log_path.open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'서버 종료 코드 {proc.returncode}; {log_path} 확인')
                try:
                    # vLLM의 /health는 빈 본문을 반환할 수 있다.
                    with OPENER.open(base + '/health', timeout=3) as health:
                        if health.status != 200:
                            raise OSError(f'health status={health.status}')
                    models = http_json(base, '/v1/models', timeout=3)
                except (OSError, ValueError):
                    models = {}
                if models.get('data'):
                    yield models
                    return
                time.sleep(1)
            raise TimeoutError(f'서버 준비 시간 초과: {log_path}')
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def run_case(engine, assets, out, prompt, expected_tokens):
    """모델 목록과 실제 생성 결과, 토큰 수 및 GPU 상태를 기록한다."""
    directory = out / engine
    directory.mkdir()
    binary = assets[engine if engine == 'vllm' else 'llama']
    help_args = ['serve', '--help'] if engine == 'vllm' else ['--help']
    help_text, help_status = capture_cli(binary, help_args, directory / 'help.txt')
    _, version_status = capture_cli(binary, ['--version'], directory / 'version.txt')
    port = free_port()
    base = f'http://127.0.0.1:{port}'
    cmd = command_for(engine, assets, port, help_text)
    data = {'engine': engine, 'command': cmd, 'help_returncode': help_status,
            'version_returncode': version_status, 'expected_prompt_tokens': expected_tokens,
            'before_server': gpu_snapshot()}
    save(directory / 'metadata.json', data)
    try:
        with running_server(cmd, directory / 'server.log', base) as models:
            data['models'] = models
            data['server_ready_gpu'] = gpu_snapshot()
            payload = {'model': models['data'][0]['id'], 'prompt': prompt,
                       'temperature': 0.0, 'max_tokens': 32, 'stream': False}
            if engine == 'llama.cpp':
                payload['cache_prompt'] = False
            data['request'] = payload
            start = time.perf_counter()
            response = http_json(base, '/v1/completions', payload, timeout=180)
            data['request_latency_ms'] = (time.perf_counter() - start) * 1000
            data['response'] = response
            answer = response['choices'][0]['text'].strip()
            usage = response.get('usage') or {}
            data.update(answer=answer, usage=usage,
                        prompt_count_match=usage.get('prompt_tokens') == expected_tokens,
                        quality_pass=bool(re.fullmatch(r'5[.!]?', answer)),
                        after_request_gpu=gpu_snapshot(), status='PASS' if answer else 'EMPTY_OUTPUT')
            print(f'{engine}: answer={answer!r} prompt_tokens={usage.get("prompt_tokens")} '
                  f'expected={expected_tokens} quality={data["quality_pass"]} status={data["status"]}', flush=True)
    except Exception as exc:
        data.update(status='ERROR', error=repr(exc))
        print(f'{engine}: ERROR {exc}', flush=True)
    data['after_shutdown_gpu'] = gpu_snapshot()
    save(directory / 'metadata.json', data)
    return data


def main():
    """두 서버를 순차적으로 실행하며 공통 입력을 검증한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'server_check')
    args = parser.parse_args()
    assets = load_assets()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(assets['hf']['path'], local_files_only=True)
    messages = [{'role': 'user', 'content': 'What is 2 + 3? Reply with only the number.'}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    token_ids = tokenizer.encode(prompt, add_special_tokens=False)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'inputs.json', {'assets': assets, 'messages': messages, 'prompt': prompt,
                               'token_ids': token_ids})
    cases = []
    for engine in ('vllm', 'llama.cpp'):
        print(f'{engine} 서버 시작', flush=True)
        cases.append(run_case(engine, assets, out, prompt, len(token_ids)))
    save(out / 'summary.json', cases)
    print(f'Server check: {sum(c["status"] == "PASS" for c in cases)}/{len(cases)}; output={out}')
    return int(any(c['status'] != 'PASS' for c in cases))


if __name__ == '__main__':
    sys.exit(main())
