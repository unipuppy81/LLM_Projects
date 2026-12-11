"""세 추론 엔진의 공통 HTTP 워크로드를 순차 실행하고 원시 응답을 보존한다."""
import argparse
import csv
import json
import os
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError

from check_engine_servers import (ROOT, ALIAS, load_assets, free_port,
                                  running_server, http_json, gpu_snapshot, save)

ENGINES = ('vllm', 'llama.cpp', 'sglang')
CASES = [(512, n) for n in (1, 2, 4, 8, 16, 32)] + [(n, 1) for n in (128, 2048, 4096)]
CONTEXT = 4352
OUTPUT = 128


def csv_save(path, rows):
    """모든 행의 필드를 포함하여 CSV를 저장한다."""
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def percentile(values, q):
    """선형 보간 분위수를 계산한다."""
    a = sorted(values)
    if not a:
        return None
    p = (len(a)-1)*q
    i = int(p)
    return a[i] + (a[min(i+1, len(a)-1)]-a[i])*(p-i)


def make_prompt(tokenizer, length, seed):
    """합성 영어 입력을 만들고 실제 토큰 수를 검사한다."""
    words = 'river garden science cloud music stone forest ocean paper window silver orange mountain book train water planet flower green blue'.split()
    words = [' '+w for w in words if len(tokenizer.encode(' '+w, add_special_tokens=False)) == 1]
    if len(words) < 2:
        raise RuntimeError('단일 토큰 단어가 부족합니다.')
    rng = random.Random(seed)
    for _ in range(20):
        text = ''.join(rng.choice(words) for _ in range(length))
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == length:
            return text
    raise RuntimeError(f'입력 토큰 수 생성 실패: {length}')


def new_output(base):
    """재실행 시 기존 결과를 덮어쓰지 않는다."""
    out = base
    i = 2
    while out.exists():
        out = base.with_name(f'{base.name}_{i}')
        i += 1
    out.mkdir(parents=True)
    return out


@contextmanager
def engine_env(engine):
    """SGLang 프로세스만 전용 환경을 사용한다."""
    old = os.environ.copy()
    try:
        if engine == 'sglang':
            venv = ROOT / '.venv-sglang'
            os.environ.update(VIRTUAL_ENV=str(venv), PATH=str(venv/'bin')+os.pathsep+old.get('PATH',''), PYTHONNOUSERSITE='1')
            os.environ.pop('PYTHONPATH', None)
            os.environ.pop('PYTHONHOME', None)
        yield
    finally:
        os.environ.clear()
        os.environ.update(old)


def command(engine, assets, port, parallel):
    """검증된 서버 옵션을 재사용하고 컨텍스트와 동시 요청 한도를 확장한다."""
    common = ['--host', '127.0.0.1', '--port', str(port)]
    if engine == 'vllm':
        return [assets['vllm'], 'serve', assets['hf']['path'], '--served-model-name', ALIAS,
                *common, '--dtype', 'float16', '--max-model-len', str(CONTEXT),
                '--max-num-seqs', str(parallel), '--gpu-memory-utilization', '0.85',
                '--no-enable-prefix-caching', '--generation-config', 'vllm', '--enforce-eager']
    if engine == 'sglang':
        binary = ROOT / '.venv-sglang/bin/python'
        if not binary.exists():
            raise FileNotFoundError(binary)
        return [str(binary), '-m', 'sglang.launch_server', '--model-path', assets['hf']['path'],
                '--served-model-name', ALIAS, *common, '--dtype', 'float16',
                '--context-length', str(CONTEXT), '--max-running-requests', str(parallel),
                '--mem-fraction-static', '0.75', '--disable-radix-cache', '--disable-cuda-graph',
                '--attention-backend', 'triton', '--sampling-backend', 'pytorch']
    # llama.cpp 컨텍스트는 슬롯 전체의 합산 용량이다. 요청별 캐시는 payload에서 끈다.
    return [assets['llama'], '-m', assets['gguf'], *common, '-ngl', '99',
            '-c', str(CONTEXT*parallel), '-np', str(parallel), '-ctk', 'f16', '-ctv', 'f16']


def measure(base, model, engine, prompt, expected, barrier):
    """SSE 원시 이벤트와 수신 시각, 실제 서버 토큰 수를 기록한다."""
    payload = dict(model=model, prompt=prompt, temperature=0.0, max_tokens=OUTPUT,
                   ignore_eos=True, stream=True, stream_options={'include_usage':True})
    if engine == 'llama.cpp':
        payload['cache_prompt'] = False
    req = Request(base+'/v1/completions', data=json.dumps(payload).encode(),
                  headers={'Content-Type':'application/json'})
    opener = build_opener(ProxyHandler({}))
    barrier.wait(timeout=60)
    start = time.perf_counter()
    events, text, times = [], [], []
    usage, finish, done, error = None, None, False, None
    try:
        with opener.open(req, timeout=300) as response:
            for raw in response:
                at = (time.perf_counter()-start)*1000
                line = raw.decode('utf-8').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    done = True
                    break
                ev = json.loads(data)
                events.append({'arrival_ms':at,'event':ev})
                if ev.get('error'):
                    raise RuntimeError(str(ev['error']))
                if ev.get('usage') is not None:
                    usage = ev['usage']
                for ch in ev.get('choices', []):
                    if ch.get('text'):
                        text.append(ch['text'])
                        times.append(at)
                    if ch.get('finish_reason') is not None:
                        finish = ch['finish_reason']
    except HTTPError as exc:
        error = f'HTTP {exc.code}: {exc.read().decode(errors="replace")}'
    except Exception as exc:
        error = repr(exc)
    end = time.perf_counter()
    n = (usage or {}).get('completion_tokens')
    m = (usage or {}).get('prompt_tokens')
    valid = error is None and done and bool(times) and n == OUTPUT and m == expected
    row = dict(valid=valid, error=error, input_tokens=m, output_tokens=n,
               expected_input_tokens=expected, first_text_ms=times[0] if times else None,
               last_text_ms=times[-1] if times else None,
               tpot_est_ms=(times[-1]-times[0])/(n-1) if times and n and n>1 else None,
               latency_ms=(end-start)*1000, text_chunks=len(times), finish_reason=finish, done=done,
               start_monotonic=start, end_monotonic=end)
    return row, dict(row, payload=payload, usage=usage, text=''.join(text), events=events)


class MemorySampler:
    """전체 GPU 사용량을 주기적으로 조회한다. 순간 최대치의 하한이다."""
    def __init__(self):
        self.rows = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            try:
                p = subprocess.run(['nvidia-smi','-i','0','--query-gpu=memory.used,power.draw',
                                    '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
                mem, power = p.stdout.strip().split(',')
                self.rows.append(dict(monotonic=time.perf_counter(), memory_mib=float(mem), power_w=float(power)))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop.wait(.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=15)


def wave(base, model, engine, prompts, length, repeat, sampler):
    """동시 시작 장벽으로 요청 묶음을 실행하고 전체 출력 처리량을 계산한다."""
    count = len(prompts)
    barrier = threading.Barrier(count)
    with ThreadPoolExecutor(max_workers=count) as pool:
        jobs = [pool.submit(measure,base,model,engine,prompt,length,barrier) for prompt in prompts]
        pairs = [job.result() for job in jobs]
    rows, details = map(list, zip(*pairs))
    start = min(r['start_monotonic'] for r in rows)
    end = max(r['end_monotonic'] for r in rows)
    valid = sum(r['valid'] for r in rows)
    memory = [r['memory_mib'] for r in sampler.rows if start <= r['monotonic'] <= end]
    result = dict(engine=engine,input_length=length,concurrency=count,repeat=repeat,
                  requests=count,valid=valid,elapsed_ms=(end-start)*1000,
                  total_output_tokens=sum(r['output_tokens'] or 0 for r in rows),
                  peak_sampled_gpu_mib=max(memory) if memory else None)
    result['aggregate_tok_s'] = result['total_output_tokens']/(end-start) if valid == count else None
    for i,(row,detail) in enumerate(zip(rows,details)):
        keys = dict(engine=engine,input_length=length,concurrency=count,repeat=repeat,request=i)
        row.update(keys)
        detail.update(keys)
    return rows, details, result


def summarize(rows, waves):
    """요청 지연의 분위수와 묶음별 처리량을 분리 집계한다."""
    out=[]
    for engine,length,count in dict.fromkeys((w['engine'],w['input_length'],w['concurrency']) for w in waves):
        rs=[r for r in rows if (r['engine'],r['input_length'],r['concurrency'])==(engine,length,count)]
        ws=[w for w in waves if (w['engine'],w['input_length'],w['concurrency'])==(engine,length,count)]
        good=[r for r in rs if r['valid']]
        row=dict(engine=engine,input_length=length,concurrency=count,requests=len(rs),valid=len(good),waves=len(ws))
        for field in ('first_text_ms','tpot_est_ms','latency_ms'):
            values=[r[field] for r in good if r[field] is not None]
            for q,label in ((.5,'p50'),(.95,'p95')):
                row[field+'_'+label]=percentile(values,q)
        rates=[w['aggregate_tok_s'] for w in ws if w['aggregate_tok_s'] is not None]
        row['aggregate_tok_s_p50']=percentile(rates,.5)
        mem=[w['peak_sampled_gpu_mib'] for w in ws if w['peak_sampled_gpu_mib'] is not None]
        row['peak_sampled_gpu_mib']=max(mem) if mem else None
        out.append(row)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=(*ENGINES,'all'), default='all')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--smoke',action='store_true',help='각 엔진의 공통 스트리밍 요청 1회만 검증')
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('반복 횟수는 1 이상이어야 합니다.')
    from transformers import AutoTokenizer
    assets=load_assets()
    tokenizer=AutoTokenizer.from_pretrained(assets['hf']['path'],local_files_only=True)
    cases=[(512,1)] if args.smoke else CASES
    repeats=1 if args.smoke else args.repeats
    engines=ENGINES if args.engine=='all' else (args.engine,)
    out=new_output(ROOT/'results'/('stream_check' if args.smoke else 'benchmark'))
    # 모든 엔진에 동일한 입력을 전달하고 원문을 보존한다.
    prompts={f'{l}_{c}_{r}':[make_prompt(tokenizer,l,42000+100000*l+1000*c+32*(r+1)+i)
                             for i in range(c)] for l,c in cases for r in range(-1,repeats)}
    save(out/'inputs.json',prompts)
    save(out/'metadata.json',dict(assets=assets,engines=engines,cases=cases,repeats=repeats,output_tokens=OUTPUT,
         max_context_per_request=CONTEXT,cache='disabled',warmup_waves=1,precision='FP16',
         metric_scope='HTTP client first/last nonempty text; TPOT estimate not exact token timing',
         memory_scope='device-wide nvidia-smi sampled every ~0.5s; lower bound on peak',
         limitations='GGUF conversion provenance not verified; engine memory budgets and CUDA graph settings differ; synthetic inputs'))
    rows,waves,status=[],[],[]
    for engine in engines:
        directory=out/engine
        directory.mkdir()
        port=free_port()
        base=f'http://127.0.0.1:{port}'
        info=dict(engine=engine,before_server=gpu_snapshot())
        try:
            cmd=command(engine,assets,port,max(c for _,c in cases))
            info['command']=cmd
            save(directory/'metadata.json',info)
            print(f'{engine}: 서버 시작',flush=True)
            with engine_env(engine), running_server(cmd,directory/'server.log',base,timeout=900) as models:
                model=models['data'][0]['id']
                info['ready_gpu']=gpu_snapshot()
                info['models']=models
                with MemorySampler() as sampler, (directory/'events.jsonl').open('w',encoding='utf-8') as raw:
                    try:
                        for repeat in range(-1,repeats):
                            order=list(cases)
                            random.Random(42+repeat).shuffle(order)
                            for length,count in order:
                                rs,details,w=wave(base,model,engine,prompts[f'{length}_{count}_{repeat}'],length,repeat,sampler)
                                for d in details:
                                    raw.write(json.dumps(d,ensure_ascii=False)+'\n')
                                raw.flush()
                                if repeat>=0:
                                    rows.extend(rs); waves.append(w)
                                    csv_save(out/'samples.csv',rows); csv_save(out/'waves.csv',waves)
                                    csv_save(out/'summary.csv',summarize(rows,waves))
                                print(f'{engine} M={length} C={count} repeat={repeat+1}/{repeats} valid={w["valid"]}/{count} aggregate={w["aggregate_tok_s"]}',flush=True)
                                if w['valid']!=count:
                                    info['failed_wave']=w
                                    raise RuntimeError('토큰 수 또는 SSE 검증 실패: events.jsonl 확인')
                    finally:
                        csv_save(directory/'gpu_samples.csv',sampler.rows)
            info['status']='PASS'
        except Exception as exc:
            info.update(status='ERROR',error=repr(exc))
            print(f'{engine}: ERROR {exc}',flush=True)
        finally:
            info['after_shutdown_gpu']=gpu_snapshot()
            save(directory/'metadata.json',info)
            status.append(info)
            save(out/'status.json',status)
    summary=summarize(rows,waves)
    save(out/'summary.json',summary)
    print(f'Engines: {sum(s["status"]=="PASS" for s in status)}/{len(status)}; valid={sum(r["valid"] for r in rows)}/{len(rows)}; output={out}',flush=True)
    return int(any(s['status']!='PASS' for s in status))


if __name__=='__main__':
    raise SystemExit(main())
