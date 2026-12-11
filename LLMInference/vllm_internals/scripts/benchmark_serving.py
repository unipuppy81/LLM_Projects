"""vLLM 토큰 스트리밍 및 IBM 답변 검증 서비스의 순차 요청 성능 측정."""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from pathlib import Path
import shutil
import statistics
import subprocess
import threading
import time

import httpx


PROMPT = 'The capital of South Korea is'
QUESTION = 'Does StoredIQ support TLS 1.2?'


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {'n': 0, 'mean': None, 'p50': None, 'p95': None}
    def quantile(p):
        i = (len(values) - 1) * p
        low, high = math.floor(i), math.ceil(i)
        return values[low] + (values[high] - values[low]) * (i - low)
    return {'n': len(values), 'mean': statistics.mean(values),
            'p50': quantile(.5), 'p95': quantile(.95)}


def sse(lines):
    """완전한 SSE 프레임을 반환하며 주석과 연결 유지 신호는 무시한다."""
    event, data = 'message', []
    for line in lines:
        if not line:
            if data:
                yield event, '\n'.join(data)
            event, data = 'message', []
        elif line.startswith('event:'):
            event = line[6:].lstrip(' ')
        elif line.startswith('data:'):
            data.append(line[5:].removeprefix(' '))
    if data:
        raise ValueError('Incomplete SSE frame')


def model_request(client, url, model, prompt, output_tokens, clock=time.perf_counter):
    payload = {'model': model, 'prompt': prompt, 'max_tokens': output_tokens,
               'temperature': 0, 'top_p': 1, 'n': 1, 'seed': 42,
               'ignore_eos': True, 'stream': True, 'return_token_ids': True,
               'stream_options': {'include_usage': True}, 'echo': False}
    start = clock()
    row = {'ok': False, 'token_frames': [], 'output_token_ids': [], 'output_text': '',
           'ttft_ms': None, 'tpot_ms_per_token': None, 'generation_tokens_per_s': None}
    done = False
    try:
        with client.stream('POST', url + '/v1/completions', json=payload) as response:
            row['http_status'] = response.status_code
            response.raise_for_status()
            if not response.headers.get('content-type', '').startswith('text/event-stream'):
                raise ValueError('Expected SSE')
            for _, raw in sse(response.iter_lines()):
                at = (clock() - start) * 1000
                if raw == '[DONE]':
                    done = True
                    break
                data = json.loads(raw)
                if data.get('error'):
                    raise ValueError(str(data['error']))
                if data.get('usage') is not None:
                    row['usage'] = data['usage']
                for choice in data.get('choices', []):
                    if choice.get('index', 0) != 0:
                        raise ValueError('Unexpected completion choice')
                    ids = choice.get('token_ids') or []
                    if not isinstance(ids, list) or any(type(t) is not int for t in ids):
                        raise ValueError('Invalid output token IDs')
                    row['output_text'] += choice.get('text') or ''
                    if ids:
                        row['token_frames'].append({'received_ms': at, 'token_ids': ids})
                        row['output_token_ids'].extend(ids)
                    if choice.get('finish_reason') is not None:
                        row['finish_reason'] = choice['finish_reason']
        n = len(row['output_token_ids'])
        row['output_tokens'] = n
        usage = row.get('usage', {})
        row['input_tokens'] = usage.get('prompt_tokens')
        if not done or row.get('finish_reason') != 'length' or n != output_tokens or usage.get('completion_tokens') != n:
            raise ValueError('Incomplete stream or token-count/finish-reason mismatch')
        if type(row['input_tokens']) is not int or row['input_tokens'] <= 0:
            raise ValueError('Missing input token usage')
        frames = row['token_frames']
        row['ttft_ms'] = frames[0]['received_ms']
        row['last_token_ms'] = frames[-1]['received_ms']
        row['multi_token_frames'] = sum(len(f['token_ids']) > 1 for f in frames)
        # 첫 프레임에 토큰이 여러 개 포함되면 개별 토큰의 수신 시각을
        # 구분할 수 없으므로 첫 토큰 기준 TPOT를 계산하지 않는다.
        delta = row['last_token_ms'] - row['ttft_ms']
        if n > 1 and len(frames[0]['token_ids']) == 1 and delta > 0:
            row['tpot_ms_per_token'] = delta / (n - 1)
            row['generation_tokens_per_s'] = 1000 / row['tpot_ms_per_token']
        row['ok'] = True
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
    row['e2e_ms'] = (clock() - start) * 1000
    return row


def ibm_request(client, url, question, clock=time.perf_counter):
    start = clock()
    row = {'ok': False, 'events': [], 'model_ttft_ms': None,
           'first_status_ms': None, 'verification_passed_event_ms': None,
           'verified_answer_ms': None}
    request_id = None
    try:
        with client.stream('POST', url + '/ask/stream', json={'question': question}) as response:
            row['http_status'] = response.status_code
            response.raise_for_status()
            if not response.headers.get('content-type', '').startswith('text/event-stream'):
                raise ValueError('Expected SSE')
            for kind, raw in sse(response.iter_lines()):
                at = (clock() - start) * 1000
                data = json.loads(raw)
                if row['events'] and row['events'][-1]['event'] in ('final', 'error'):
                    raise ValueError('Event after terminal event')
                if request_id is None:
                    request_id = data['request_id']
                    row['first_status_ms'] = at
                if data['request_id'] != request_id or data['seq'] != len(row['events']) + 1:
                    raise ValueError('Invalid request ID or sequence')
                row['events'].append({'event': kind, 'received_ms': at, 'data': data})
                if kind == 'verification_completed' and data.get('passed') is True:
                    row['verification_passed_event_ms'] = at
                if kind in ('final', 'error'):
                    row.update(terminal_event=kind, reason=data.get('reason'),
                               normal_termination=data.get('normal_termination'), terminal_ms=at)
        if [e['event'] for e in row['events'][:2]] != ['queued', 'started']:
            raise ValueError('Unexpected initial event sequence')
        if row.get('terminal_event') != 'final' or row.get('normal_termination') is not True:
            raise ValueError('No normal terminal response')
        if row.get('reason') == 'answered':
            if row['verification_passed_event_ms'] is None:
                raise ValueError('Answered without successful verification event')
            row['verified_answer_ms'] = row['terminal_ms']
        elif row.get('reason') != 'model_refused':
            raise ValueError('Unknown termination reason')
        row['ok'] = True
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
    row['e2e_ms'] = (clock() - start) * 1000
    return row


class GpuMonitor:
    """nvidia-smi로 GPU 전체 메모리를 샘플링한다. 할당기의 정확한 최대값은 아니다."""
    def __init__(self, interval, gpu_index):
        self.interval, self.gpu_index = interval, gpu_index
        self.exe = shutil.which('nvidia-smi')
        if not self.exe and Path('/usr/lib/wsl/lib/nvidia-smi').exists():
            self.exe = '/usr/lib/wsl/lib/nvidia-smi'
        self.samples, self.errors = [], []
        self.stop_event = threading.Event()
        self.thread = None

    def sample(self):
        try:
            result = subprocess.run([self.exe, '-i', str(self.gpu_index),
                '--query-gpu=uuid,name,memory.used,memory.total', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5, check=True)
            uuid, name, used, total = next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
            self.samples.append({'monotonic_s': time.perf_counter(), 'uuid': uuid, 'name': name,
                                 'used_mib': int(used), 'total_mib': int(total)})
        except (OSError, subprocess.SubprocessError, ValueError, StopIteration) as exc:
            self.errors.append(str(exc))

    def start(self):
        if not self.exe:
            self.errors.append('nvidia-smi unavailable; GPU peak not measured')
            return
        self.sample()
        def loop():
            while not self.stop_event.wait(self.interval):
                self.sample()
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def finish(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
            self.sample()
        values = [x['used_mib'] for x in self.samples]
        return {'gpu_index': self.gpu_index, 'sample_interval_s': self.interval,
                'baseline_used_mib': values[0] if values else None,
                'sampled_peak_used_mib': max(values) if values else None,
                'samples': self.samples, 'errors': self.errors,
                'scope': 'whole GPU including other processes; sampled peak after warmup'}


def summarize(rows, elapsed, mode):
    good = [r for r in rows if r['ok']]
    keys = ('ttft_ms', 'tpot_ms_per_token', 'generation_tokens_per_s', 'e2e_ms') if mode == 'model' else (
        'first_status_ms', 'verification_passed_event_ms', 'verified_answer_ms', 'e2e_ms')
    result = {'requests': len(rows), 'successful': len(good), 'errors': len(rows) - len(good),
              'wall_seconds': elapsed, 'successful_requests_per_s': len(good) / elapsed,
              **{k: distribution([r.get(k) for r in good]) for k in keys}}
    if mode == 'model':
        result.update(output_tokens=sum(r['output_tokens'] for r in good),
                      output_throughput_tokens_per_s=sum(r['output_tokens'] for r in good) / elapsed,
                      input_token_counts=sorted({r['input_tokens'] for r in good}),
                      multi_token_frame_requests=sum(r['multi_token_frames'] > 0 for r in good))
    else:
        result.update(answered=sum(r.get('reason') == 'answered' for r in good),
                      refused=sum(r.get('reason') == 'model_refused' for r in good),
                      model_ttft_ms=None)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['model', 'ibm'])
    p.add_argument('--url', default='http://127.0.0.1:8000')
    p.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    p.add_argument('--prompt', default=PROMPT)
    p.add_argument('--question', default=QUESTION)
    p.add_argument('--output-tokens', type=int, default=128)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--requests', type=int, default=30)
    p.add_argument('--timeout', type=float, default=300)
    p.add_argument('--gpu-interval', type=float, default=.2)
    p.add_argument('--gpu-index', type=int, default=0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--server-config', type=Path, help='Server launch command/settings captured as text')
    a = p.parse_args()
    if a.warmup < 1 or a.requests < 1 or a.output_tokens < 2 or a.gpu_index < 0 or not all(math.isfinite(x) and x > 0 for x in [a.timeout, a.gpu_interval]):
        p.error('Require positive warmup/requests/timeout/interval; output tokens >= 2; GPU index >= 0')
    if a.output.exists():
        p.error('Choose a new output filename')
    url = a.url.rstrip('/')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    report = {'mode': a.mode, 'concurrency': 1, 'client_platform': platform.platform(),
              'httpx_version': httpx.__version__, 'config': config,
              'server_config_text': a.server_config.read_text(encoding='utf-8') if a.server_config else None}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        temp = a.output.with_suffix(a.output.suffix + '.tmp')
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temp.replace(a.output)
    with httpx.Client(timeout=httpx.Timeout(a.timeout, connect=5), trust_env=False) as client:
        def request():
            if a.mode == 'model':
                return model_request(client, url, a.model, a.prompt, a.output_tokens)
            return ibm_request(client, url, a.question)
        endpoint = '/version' if a.mode == 'model' else '/health'
        try:
            response = client.get(url + endpoint)
            response.raise_for_status()
            report['server_info'] = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            report['server_info_error'] = str(exc)
        report['warmup_rows'] = [request() for _ in range(a.warmup)]
        if not all(r['ok'] for r in report['warmup_rows']):
            report['aborted'] = 'warmup failure; no measured requests'
            save()
            print(report['aborted'])
            return 1
        monitor = GpuMonitor(a.gpu_interval, a.gpu_index)
        monitor.start()
        rows = []
        start = time.perf_counter()
        try:
            for index in range(a.requests):
                rows.append({'request_index': index + 1, **request()})
        finally:
            elapsed = time.perf_counter() - start
            report['gpu'] = monitor.finish()
            report['rows'] = rows
            report['summary'] = summarize(rows, elapsed, a.mode)
            report['completed_all_requests'] = len(rows) == a.requests
            save()
        print(json.dumps({'summary': report['summary'], 'sampled_peak_used_mib': report['gpu']['sampled_peak_used_mib']}, indent=2))
    return int(report['summary']['errors'] > 0)


if __name__ == '__main__':
    raise SystemExit(main())
