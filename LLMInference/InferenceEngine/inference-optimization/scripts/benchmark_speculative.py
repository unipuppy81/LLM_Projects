#!/usr/bin/env python3
"""Sequential llama.cpp b7100 speculative decoding benchmark (native /completion)."""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

PROMPTS = {
    'code': 'Write a Python implementation of merge sort with type hints, comments, and an example. Return Python code only.',
    'explanation': 'Explain how virtual memory, page tables, TLBs, and page faults work in a modern operating system. Use precise technical language and multiple examples.',
    'pattern': 'Continue the following sequence of numbered lines in exactly the same format. Do not explain.\n1. alpha beta gamma delta\n2. alpha beta gamma delta\n3. alpha beta gamma delta\n4. alpha beta gamma delta\n5. alpha beta gamma delta\n',
}

def request(base, endpoint, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(base + endpoint, data=data, headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)

def complete(base, prompt, n):
    payload = dict(prompt='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n' + prompt + '<|im_end|>\n<|im_start|>assistant\n',
                   n_predict=n, temperature=0.0, top_k=1, seed=42,
                   ignore_eos=True, cache_prompt=False, stream=False, return_tokens=True)
    start = time.perf_counter_ns()
    response = request(base, '/completion', payload)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    timing = response['timings']
    if timing['predicted_n'] != n:
        raise RuntimeError(f'Expected {n} generated tokens, got {timing["predicted_n"]}')
    if timing['predicted_ms'] <= 0:
        raise RuntimeError(f'Invalid server generation timing: {timing}')
    return response, elapsed

def wait_ready(proc, base):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'Server exited with status {proc.returncode}')
        try:
            if request(base, '/health', timeout=2).get('status') == 'ok':
                return
        except (URLError, TimeoutError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError('Server startup timeout; inspect server log')

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--server', type=Path, default=Path('build/bin/llama-server'))
    p.add_argument('--target', type=Path, default=Path('../models/qwen2.5-1.5b-f16.gguf'))
    p.add_argument('--draft', type=Path, default=Path('../models/qwen2.5-0.5b-f16.gguf'))
    p.add_argument('--out', type=Path, default=Path('../results/speculative_decoding'))
    p.add_argument('--port', type=int, default=8088)
    p.add_argument('--reps', type=int, default=5)
    p.add_argument('--tokens', type=int, default=256)
    args = p.parse_args()
    for path in (args.server, args.target, args.draft):
        if not path.is_file():
            p.error(f'Missing file: {path}')
    if args.reps < 1 or not 1 <= args.tokens <= 1024:
        p.error('Invalid repetition or token count')
    args.out.mkdir(parents=True, exist_ok=True)
    base = f'http://127.0.0.1:{args.port}'
    # Avoid sending requests to an unrelated, already running server.
    import socket
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', args.port)) == 0:
            p.error(f'Port {args.port} is already in use')
    baseline = {}
    rows = []
    with (args.out / 'requests.jsonl').open('w', encoding='utf-8') as raw:
        for k in (0, 4, 8, 16):
            name = 'baseline' if k == 0 else f'draft{k}'
            cmd = [str(args.server.resolve()), '-m', str(args.target.resolve()), '-ngl', '99',
                   '-c', '2048', '-b', '512', '-ub', '512', '-t', '14', '-np', '1',
                   '-fa', 'on', '--host', '127.0.0.1', '--port', str(args.port)]
            if k:
                cmd += ['-md', str(args.draft.resolve()), '-ngld', '99', '-cd', '2048',
                        '--draft-max', str(k), '--draft-min', '0']
            (args.out / f'{name}_command.json').write_text(json.dumps(cmd, indent=2))
            with (args.out / f'{name}_server.log').open('w') as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                try:
                    wait_ready(proc, base)
                    complete(base, 'Write a short paragraph about computers.', 32)
                    for rep in range(1, args.reps + 1):
                        for category, prompt in PROMPTS.items():
                            response, elapsed = complete(base, prompt, args.tokens)
                            t = response['timings']
                            content = response.get('content')
                            tokens = response.get('tokens')
                            key = (category, rep)
                            if k == 0:
                                baseline[key] = (content, tokens)
                            ref = baseline[key]
                            token_match = (tokens == ref[1]) if tokens and ref[1] else None
                            row = dict(mode=name, draft_max=k, category=category, rep=rep,
                                       e2e_ms=elapsed, prompt_n=t.get('prompt_n'), prompt_ms=t.get('prompt_ms'),
                                       predicted_n=t['predicted_n'], predicted_ms=t['predicted_ms'],
                                       tok_s=t['predicted_n']*1000/t['predicted_ms'],
                                       draft_n=t.get('draft_n', 0), draft_n_accepted=t.get('draft_n_accepted', 0),
                                       text_match=content == ref[0], token_match=token_match)
                            rows.append(row)
                            raw.write(json.dumps({'measurement': row, 'response': response}, ensure_ascii=False) + '\n')
                            raw.flush()
                            print(f'{name:9} {category:11} rep={rep} tok/s={row["tok_s"]:.2f} '
                                  f'accepted={row["draft_n_accepted"]}/{row["draft_n"]}', flush=True)
                finally:
                    stop(proc)
            time.sleep(5)
    summary = []
    for k in (0, 4, 8, 16):
        for category in PROMPTS:
            group = [r for r in rows if r['draft_max'] == k and r['category'] == category]
            base_group = [r for r in rows if r['draft_max'] == 0 and r['category'] == category]
            n = sum(r['draft_n'] for r in group)
            accepted = sum(r['draft_n_accepted'] for r in group)
            med = statistics.median(r['tok_s'] for r in group)
            item = dict(draft_max=k, category=category, n=len(group), median_tok_s=med,
                        mean_tok_s=statistics.mean(r['tok_s'] for r in group),
                        median_e2e_ms=statistics.median(r['e2e_ms'] for r in group),
                        speedup=med/statistics.median(r['tok_s'] for r in base_group),
                        draft_tokens=n, accepted_tokens=accepted,
                        acceptance_rate=accepted/n if n else None,
                        text_matches=sum(r['text_match'] for r in group),
                        token_matches=sum(r['token_match'] is True for r in group),
                        token_comparisons=sum(r['token_match'] is not None for r in group))
            summary.append(item)
            print(json.dumps(item), flush=True)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
