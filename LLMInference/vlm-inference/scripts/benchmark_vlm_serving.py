"""기존 VLM 이미지로 vLLM HTTP 단일 요청 성능과 응답 품질을 측정한다."""
import argparse
import base64
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from inspect_vlm import MODEL, ROOT, check_snapshot, save_json
from benchmark_vlm import CASES, COLORS, NEW_TOKENS, QUESTION, percentile, write_csv
from check_vlm_quality import question_for


def request_json(url, payload=None, timeout=120):
    """로컬 HTTP API를 호출하고 응답을 읽는다."""
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def make_payload(source, size, count, quality=False):
    """기존 PNG를 그대로 사용하며 이미지의 Base64 인코딩은 측정 전에 수행한다."""
    content = []
    for index in range(1, count + 1):
        path = source / 'inputs' / f'{size}_{count}_{index}.png'
        data = base64.b64encode(path.read_bytes()).decode('ascii')
        content.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}})
    content.append({'type': 'text', 'text': question_for(count) if quality else QUESTION})
    payload = {'model': 'local-vlm', 'messages': [{'role': 'user', 'content': content}],
               'temperature': 0, 'max_tokens': NEW_TOKENS, 'seed': 42,
               'stream': not quality, 'ignore_eos': not quality}
    if not quality:
        payload['stream_options'] = {'include_usage': True}
    return payload


def measure(url, payload):
    """SSE 응답에서 첫 비어 있지 않은 텍스트와 완료 시각을 측정한다."""
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
    chunks, times, events = [], [], []
    usage, finish, done = None, None, False
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as response:
        for raw in response:
            arrival = (time.perf_counter() - start) * 1000
            line = raw.decode('utf-8').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                done = True
                break
            event = json.loads(data)
            if event.get('error'):
                raise RuntimeError(event['error'])
            events.append({'arrival_ms': arrival, 'event': event})
            if event.get('usage') is not None:
                usage = event['usage']
            for choice in event.get('choices', []):
                text = choice.get('delta', {}).get('content')
                if text:
                    chunks.append(text)
                    times.append(arrival)
                if choice.get('finish_reason') is not None:
                    finish = choice['finish_reason']
    latency = (time.perf_counter() - start) * 1000
    if not done or usage is None or not times:
        raise RuntimeError('SSE 종료, 사용량 또는 텍스트 응답 누락')
    n = int(usage['completion_tokens'])
    if n != NEW_TOKENS:
        raise RuntimeError(f'고정 생성 길이 불일치: {n}')
    row = {'input_tokens': int(usage['prompt_tokens']), 'output_tokens': n,
           'first_text_ms': times[0], 'latency_ms': latency,
           'throughput_tok_s': n * 1000 / latency, 'text_chunks': len(chunks),
           'finish_reason': finish}
    return row, {'answer': ''.join(chunks), 'text_arrival_ms': times, 'sse_events': events, 'usage': usage}


def wait_ready(process, base, timeout=300):
    """서버 준비 상태와 종료 여부를 확인한다."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'서버 시작 실패: exit={process.returncode}; server.log 확인')
        try:
            with urllib.request.urlopen(base + '/health', timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(2)
    raise RuntimeError('서버 준비 시간 초과; server.log 확인')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18080)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    parser.add_argument('--output', type=Path, default=ROOT/'results'/'serving')
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or not 0 < args.gpu_memory_utilization < 1:
        parser.error('반복 수 또는 GPU 메모리 비율이 잘못되었습니다.')
    # 이미 사용 중인 포트에 접속하는 것을 방지한다.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', args.port))
    from huggingface_hub import snapshot_download
    from importlib.metadata import version
    source = ROOT/'results'/'benchmark'
    meta = json.loads((source/'metadata.json').read_text(encoding='utf-8'))
    if meta['model'] != MODEL or meta['question'] != QUESTION:
        raise RuntimeError('기존 벤치마크 설정 불일치')
    snapshot = Path(snapshot_download(MODEL, revision=meta['revision'], local_files_only=True))
    if check_snapshot(snapshot):
        raise RuntimeError('모델 캐시가 불완전합니다.')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='0')
    cmd = [sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
           '--model', str(snapshot), '--served-model-name', 'local-vlm',
           '--host', '127.0.0.1', '--port', str(args.port), '--dtype', 'bfloat16',
           '--max-model-len', '2048', '--max-num-seqs', '1', '--max-num-batched-tokens', '2048',
           '--gpu-memory-utilization', str(args.gpu_memory_utilization), '--enforce-eager',
           '--limit-mm-per-prompt', '{"image":4,"video":0}',
           '--mm-processor-kwargs', '{"max_pixels":802816}',
           '--mm-processor-cache-gb', '0', '--no-enable-prefix-caching', '--generation-config', 'vllm']
    save_json(out/'metadata.json', {'model': MODEL, 'revision': snapshot.name, 'vllm': version('vllm'),
              'server_command': cmd, 'offline': True, 'warmup': args.warmup, 'repeats': args.repeats,
              'cases': CASES, 'concurrency': 1, 'seed': 42, 'performance_question': QUESTION,
              'quality_questions': {str(n):question_for(n) for _,n in CASES},
              'metric_scope': 'HTTP 요청부터 SSE 첫 비어 있지 않은 텍스트/완료까지; 직렬화와 Base64 인코딩 제외',
              'limitation': '텍스트 청크와 토큰은 일대일 대응하지 않으므로 토큰 단위 TTFT/TPOT는 측정하지 않음'})
    base = f'http://127.0.0.1:{args.port}'
    url = base + '/v1/chat/completions'
    rows, raw, quality = [], [], []
    with (out/'server.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            print('vLLM 서버 시작: 상세 로그는 results/serving/server.log', flush=True)
            wait_ready(process, base)
            print('서버 준비 완료', flush=True)
            payloads = {(s,c):make_payload(source,s,c) for s,c in CASES}
            for s,c in CASES:
                response = request_json(url, make_payload(source,s,c,True))
                choice = response['choices'][0]
                answer = choice['message']['content'] or ''
                correct = re.findall(r'[a-z]+',answer.lower()) == list(COLORS[:c])
                quality.append({'size':s,'image_count':c,'answer':answer,'correct':correct,'response':response})
                save_json(out/'quality.json',quality)
                print(f'{s} images={c} answer={answer!r} correct={correct}',flush=True)
                for _ in range(args.warmup):
                    measure(url,payloads[s,c])
            rng = random.Random(42)
            for rep in range(1,args.repeats+1):
                order = list(CASES)
                rng.shuffle(order)
                for s,c in order:
                    row, detail = measure(url,payloads[s,c])
                    row.update(size=s,image_count=c,repeat=rep,visual_tokens_expected=c*(s//28)**2)
                    rows.append(row)
                    raw.append({**row,**detail})
                write_csv(out/'samples.csv',rows)
                save_json(out/'samples.json',raw)
                print(f'Repeat {rep}/{args.repeats} complete',flush=True)
            summary = []
            for s,c in CASES:
                group = [r for r in rows if (r['size'],r['image_count'])==(s,c)]
                entry = {'size':s,'image_count':c,'samples':len(group),'visual_tokens_expected':c*(s//28)**2}
                for metric in ('first_text_ms','latency_ms','throughput_tok_s'):
                    values = [r[metric] for r in group]
                    for q,label in ((0.5,'p50'),(0.95,'p95')):
                        entry[f'{metric}_{label}'] = percentile(values,q)
                summary.append(entry)
                print(f'{s} images={c} first text P50={entry["first_text_ms_p50"]:.3f} ms '
                      f'latency={entry["latency_ms_p50"]:.3f} ms output={entry["throughput_tok_s_p50"]:.2f} tok/s',flush=True)
            write_csv(out/'summary.csv',summary)
            save_json(out/'summary.json',summary)
            print(f'Serving: requests={len(rows)} output_tokens={sum(r["output_tokens"] for r in rows)} '
                  f'quality={sum(r["correct"] for r in quality)}/{len(quality)}',flush=True)
        finally:
            # 이 스크립트가 시작한 서버 프로세스 그룹만 종료한다.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    print('Output:',out)


if __name__ == '__main__':
    main()
