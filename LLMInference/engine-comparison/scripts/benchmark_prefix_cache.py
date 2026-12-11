"""공통 접두사 재사용의 효과를 세 엔진의 캐시 ON/OFF 조건에서 측정한다."""
import argparse
import json
import random
import threading
import time
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError
from benchmark_engines import (ENGINES, OUTPUT, ROOT, load_assets, free_port,
    running_server, gpu_snapshot, save, csv_save, percentile, make_prompt,
    new_output, engine_env, command, MemorySampler)

LENGTHS = (512, 2048, 4096)
SUFFIX = 128

def measure(base, model, engine, prompt, expected, barrier, cache_enabled):
    """SSE 원시 이벤트와 수신 시각, 실제 서버 토큰 수를 기록한다."""
    payload = dict(model=model, prompt=prompt, temperature=0.0, max_tokens=OUTPUT,
                   ignore_eos=True, stream=True, stream_options={'include_usage':True})
    if engine == 'llama.cpp':
        payload['cache_prompt'] = cache_enabled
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


def cache_command(engine, assets, port, enabled):
    """기존 벤치마크 옵션을 유지하고 접두사 캐시 설정만 변경한다."""
    cmd = command(engine, assets, port, 1)
    if engine == 'vllm':
        if enabled:
            cmd[cmd.index('--no-enable-prefix-caching')] = '--enable-prefix-caching'
        cmd.append('--enable-prompt-tokens-details')
    elif engine == 'sglang':
        if enabled:
            cmd.remove('--disable-radix-cache')
        cmd.append('--enable-cache-report')
    return cmd


def pair(tokenizer, length, seed):
    """공통 접두사 길이와 전체 토큰 수가 정확한 두 입력을 구성한다."""
    prefix = make_prompt(tokenizer, length-SUFFIX, seed)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    for attempt in range(50):
        a = prefix + make_prompt(tokenizer, SUFFIX, seed+10000000+2*attempt)
        b = prefix + make_prompt(tokenizer, SUFFIX, seed+10000001+2*attempt)
        ai, bi = [tokenizer.encode(t, add_special_tokens=False) for t in (a,b)]
        if len(ai)==len(bi)==length and ai[:len(prefix_ids)]==bi[:len(prefix_ids)]==prefix_ids and ai[len(prefix_ids)]!=bi[len(prefix_ids)]:
            return [a,b]
    raise RuntimeError('정확한 공통 접두사 입력 구성 실패')


def summarize(rows):
    """조건별 첫 응답·TPOT·전체 지연·캐시 보고 토큰의 분위수를 집계한다."""
    out=[]
    for key in dict.fromkeys((r['engine'],r['cache'],r['input_length'],r['phase']) for r in rows):
        rs=[r for r in rows if (r['engine'],r['cache'],r['input_length'],r['phase'])==key]
        good=[r for r in rs if r['valid']]
        result=dict(zip(('engine','cache','input_length','phase'),key),requests=len(rs),valid=len(good))
        for f in ('first_text_ms','tpot_est_ms','latency_ms','output_tok_s','cached_tokens_reported'):
            values=[r[f] for r in good if r.get(f) is not None]
            for q,label in ((.5,'p50'),(.95,'p95')):
                result[f+'_'+label]=percentile(values,q)
        mem=[r['peak_sampled_gpu_mib'] for r in good if r.get('peak_sampled_gpu_mib') is not None]
        result['peak_sampled_gpu_mib']=max(mem) if mem else None
        out.append(result)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine',choices=(*ENGINES,'all'),default='all')
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('반복 횟수는 1 이상이어야 합니다.')
    from transformers import AutoTokenizer
    assets=load_assets()
    tokenizer=AutoTokenizer.from_pretrained(assets['hf']['path'],local_files_only=True)
    lengths=(512,) if args.smoke else LENGTHS
    repeats=1 if args.smoke else args.repeats
    engines=ENGINES if args.engine=='all' else (args.engine,)
    inputs={f'{l}_{r}':pair(tokenizer,l,500000+l*100+r*1000000) for l in lengths for r in range(-1,repeats)}
    out=new_output(ROOT/'results'/('prefix_smoke' if args.smoke else 'prefix_cache'))
    save(out/'inputs.json',inputs)
    save(out/'metadata.json',dict(assets=assets,engines=engines,lengths=lengths,suffix_tokens=SUFFIX,
        repeats=repeats,output_tokens=OUTPUT,concurrency=1,precision='FP16',warmup_pairs=1,
        method='각 반복의 신규 접두사 A 요청 직후 동일 접두사와 다른 접미사 B 요청. 캐시 OFF/ON 동일 입력.',
        limitation='첫 텍스트 수신 기반 TTFT 및 TPOT 추정. cached_tokens_reported 누락은 0이 아님. llama.cpp 실제 재사용은 서버 로그 확인.'))
    rows,status=[] ,[]
    for engine in engines:
        for enabled in (False,True):
            mode='on' if enabled else 'off'
            directory=out/f'{engine}_{mode}'
            directory.mkdir()
            port=free_port(); base=f'http://127.0.0.1:{port}'
            info=dict(engine=engine,cache=mode)
            try:
                info['before_server']=gpu_snapshot()
                cmd=cache_command(engine,assets,port,enabled)
                info['command']=cmd
                save(directory/'metadata.json',info)
                print(f'{engine} cache={mode}: 서버 시작',flush=True)
                with engine_env(engine),running_server(cmd,directory/'server.log',base,timeout=900) as models:
                    model=models['data'][0]['id']
                    info['ready_gpu']=gpu_snapshot()
                    with MemorySampler() as sampler,(directory/'events.jsonl').open('w',encoding='utf-8') as raw:
                        try:
                            for r in range(-1,repeats):
                                order=list(lengths);random.Random(73+r).shuffle(order)
                                for length in order:
                                    for phase,prompt in zip(('first','shared'),inputs[f'{length}_{r}']):
                                        row,detail=measure(base,model,engine,prompt,length,threading.Barrier(1),enabled)
                                        usage=detail.get('usage') or {}
                                        token_details=usage.get('prompt_tokens_details') or {}
                                        mem=[s['memory_mib'] for s in sampler.rows if row['start_monotonic']<=s['monotonic']<=row['end_monotonic']]
                                        row.update(engine=engine,cache=mode,input_length=length,repeat=r,phase=phase,
                                            shared_prefix_tokens=length-SUFFIX,cached_tokens_reported=token_details.get('cached_tokens'),
                                            peak_sampled_gpu_mib=max(mem) if mem else None,
                                            output_tok_s=row['output_tokens']*1000/row['latency_ms'] if row['valid'] else None)
                                        detail.update(row)
                                        raw.write(json.dumps(detail,ensure_ascii=False)+'\n');raw.flush()
                                        if r>=0:
                                            rows.append(row)
                                            csv_save(out/'samples.csv',rows)
                                            csv_save(out/'summary.csv',summarize(rows))
                                        print(f'{engine} cache={mode} M={length} repeat={r+1}/{repeats} {phase} valid={row["valid"]} first_ms={row["first_text_ms"]} cached={row["cached_tokens_reported"]}',flush=True)
                                        if not row['valid']:
                                            raise RuntimeError('토큰 수 또는 SSE 검증 실패: events.jsonl 확인')
                        finally:
                            csv_save(directory/'gpu_samples.csv',sampler.rows)
                info['status']='PASS'
            except Exception as exc:
                info.update(status='ERROR',error=repr(exc));print(f'{engine} cache={mode}: ERROR {exc}',flush=True)
            finally:
                info['after_shutdown_gpu']=gpu_snapshot()
                save(directory/'metadata.json',info)
                status.append(info);save(out/'status.json',status)
    expected=len(engines)*2*len(lengths)*repeats*2
    valid=sum(r['valid'] for r in rows)
    save(out/'summary.json',summarize(rows))
    print(f'Configurations: {sum(s["status"]=="PASS" for s in status)}/{len(status)}; valid={valid}/{expected}; output={out}',flush=True)
    return int(valid!=expected or any(s['status']!='PASS' for s in status))


if __name__=='__main__':
    raise SystemExit(main())
