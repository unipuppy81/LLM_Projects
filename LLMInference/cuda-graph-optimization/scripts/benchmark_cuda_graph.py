"""기존 엔진 환경에서 CUDA Graph 모드별 성능과 출력 일관성을 측정한다."""
import argparse
import json
import random
import re
import time

from benchmark_engines import (command, engine_env, make_prompt, new_output,
                               MemorySampler, wave, summarize, csv_save)
from check_engine_servers import (ROOT, load_assets, free_port, running_server,
                                  gpu_snapshot, save, http_json)

ENGINES = ('vllm', 'sglang')
SIZES = [1, 2, 4, 8, 16, 32]


def graph_command(engine, assets, port, mode):
    """컴파일 수준과 메모리 예산을 모드 간 고정하고 캡처 범위를 지정한다."""
    cmd = command(engine, assets, port, max(SIZES))
    if engine == 'vllm':
        cmd.remove('--enforce-eager')
        cmd[cmd.index('--gpu-memory-utilization') + 1] = '0.75'
        config = dict(level=3, cudagraph_mode='PIECEWISE' if mode == 'on' else 'NONE',
                      cudagraph_capture_sizes=SIZES)
        cmd += ['--compilation-config', json.dumps(config)]
    else:
        cmd[cmd.index('--mem-fraction-static') + 1] = '0.65'
        cmd += ['--cuda-graph-max-bs', str(max(SIZES)), '--random-seed', '42']
        if mode == 'on':
            cmd.remove('--disable-cuda-graph')
    return cmd


def evidence(path):
    """서버 로그에서 캡처 및 실행 관련 근거를 추출한다. 캡처만으로 replay를 단정하지 않는다."""
    text = path.read_text(encoding='utf-8', errors='replace')
    lines = [line for line in text.splitlines() if re.search(r'cuda.?graph|graph captur|compilation_config', line, re.I)]
    decode_true = len(re.findall(r'cuda graph: True', text, re.I))
    decode_false = len(re.findall(r'cuda graph: False', text, re.I))
    return dict(lines=lines, decode_graph_true=decode_true, decode_graph_false=decode_false)


def quality(base, model, tokenizer):
    """작은 정답형 질문의 결과를 원본 응답과 함께 기록한다."""
    records = []
    for q, expected in [('What is 2 + 3?', '5'), ('What is 7 * 8?', '56'),
                        ('What is 19 - 6?', '13')]:
        prompt = tokenizer.apply_chat_template(
            [{'role':'user', 'content':q+' Reply with only the number.'}],
            tokenize=False, add_generation_prompt=True)
        payload = dict(model=model,prompt=prompt,temperature=0.0,max_tokens=32,stream=False)
        response = http_json(base,'/v1/completions',payload,timeout=180)
        answer = response['choices'][0]['text'].strip()
        records.append(dict(question=q, expected=expected, answer=answer,
                            correct=bool(re.fullmatch(re.escape(expected)+r'[.!]?',answer)),
                            payload=payload,response=response))
    return records


def compare_texts(outputs):
    """동일 입력의 ON/OFF 생성 텍스트를 직접 비교한다. 불일치 자체를 실패로 취급하지 않는다."""
    keys = {(e,l,c,r,i) for e,m,l,c,r,i in outputs}
    rows = []
    for e,l,c,r,i in sorted(keys):
        a = outputs.get((e,'off',l,c,r,i))
        b = outputs.get((e,'on',l,c,r,i))
        if a is not None and b is not None:
            rows.append(dict(engine=e,input_length=l,concurrency=c,repeat=r,request=i,
                             exact_text_match=a==b,off_text=a,on_text=b))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true',help='4개 설정의 서버 및 단일 요청 검증')
    parser.add_argument('--engine',choices=(*ENGINES,'all'),default='all')
    parser.add_argument('--repeats',type=int,default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('반복 횟수는 1 이상이어야 합니다.')
    from transformers import AutoTokenizer
    assets=load_assets()
    tokenizer=AutoTokenizer.from_pretrained(assets['hf']['path'],local_files_only=True)
    engines=ENGINES if args.engine=='all' else (args.engine,)
    cases=[(512,1)] if args.smoke else [(512,c) for c in SIZES]
    repeats=1 if args.smoke else args.repeats
    out=new_output(ROOT/'results'/('cuda_graph_smoke' if args.smoke else 'cuda_graph'))
    prompts={f'{l}_{c}_{r}':[make_prompt(tokenizer,l,42000+100000*l+1000*c+32*(r+1)+i)
                             for i in range(c)] for l,c in cases for r in range(-1,repeats)}
    save(out/'inputs.json',prompts)
    save(out/'metadata.json',dict(assets=assets,cases=cases,repeats=repeats,engines=engines,
         output_tokens=128,graph_sizes=SIZES,prefix_cache='disabled',precision='FP16',
         vllm_compilation_level=3,vllm_gpu_memory_utilization=.75,sglang_mem_fraction_static=.65,
         warmup_waves=1,metric_scope='HTTP first text; estimated TPOT; device-wide sampled VRAM',
         limitation='Graph capture is not proof of replay; startup time includes compilation and warmup; exact text match is not semantic quality.'))
    status=[]; all_rows=[]; all_waves=[]; all_summary=[]; outputs={}
    for engine in engines:
        for mode in ('off','on'):
            directory=out/f'{engine}_{mode}'; directory.mkdir()
            port=free_port(); base=f'http://127.0.0.1:{port}'
            info=dict(engine=engine,graph=mode,before_server=gpu_snapshot())
            rows=[]; waves=[]
            try:
                cmd=graph_command(engine,assets,port,mode)
                info['command']=cmd; save(directory/'metadata.json',info)
                print(f'{engine} graph={mode}: 서버 시작',flush=True)
                start=time.monotonic()
                with engine_env(engine), running_server(cmd,directory/'server.log',base,timeout=1200) as models:
                    info['startup_seconds']=time.monotonic()-start
                    info['ready_gpu']=gpu_snapshot(); info['models']=models
                    model=models['data'][0]['id']
                    # 성능 요청 이후 정답형 검증을 실시하여 워밍업 정책을 동일하게 유지한다.
                    with MemorySampler() as sampler, (directory/'events.jsonl').open('w',encoding='utf-8') as raw:
                        try:
                            for repeat in range(-1,repeats):
                                order=list(cases); random.Random(42+repeat).shuffle(order)
                                for length,count in order:
                                    rs,details,w=wave(base,model,engine,prompts[f'{length}_{count}_{repeat}'],length,repeat,sampler)
                                    for d in details:
                                        d['graph']=mode
                                        raw.write(json.dumps(d,ensure_ascii=False)+'\n')
                                        if repeat>=0 and d['valid']:
                                            outputs[(engine,mode,length,count,repeat,d['request'])]=d['text']
                                    raw.flush()
                                    if repeat>=0:
                                        rows.extend(rs); waves.append(w)
                                    print(f'{engine} graph={mode} C={count} repeat={repeat+1}/{repeats} valid={w["valid"]}/{count} aggregate={w["aggregate_tok_s"]}',flush=True)
                                    if w['valid']!=count:
                                        raise RuntimeError('토큰 수 또는 SSE 검증 실패')
                        finally:
                            csv_save(directory/'gpu_samples.csv',sampler.rows)
                    records=quality(base,model,tokenizer)
                    save(directory/'quality.json',records)
                    info['quality_correct']=sum(r['correct'] for r in records)
                    info['quality_total']=len(records)
                info['status']='PASS'
            except Exception as exc:
                info.update(status='ERROR',error=repr(exc))
                print(f'{engine} graph={mode}: ERROR {exc}',flush=True)
            finally:
                log=directory/'server.log'
                if log.exists():
                    ev=evidence(log); save(directory/'graph_evidence.json',ev)
                    info.update(decode_graph_true=ev['decode_graph_true'],decode_graph_false=ev['decode_graph_false'])
                    if engine=='sglang' and info.get('status')=='PASS':
                        # 실제 decode 로그에서 ON/OFF 여부를 확인한다.
                        if (mode=='on' and not ev['decode_graph_true']) or (mode=='off' and ev['decode_graph_true']):
                            info.update(status='UNVERIFIED',error='SGLang decode graph 로그가 예상과 다름')
                info['after_shutdown_gpu']=gpu_snapshot()
                summary=summarize(rows,waves)
                for group in (rows,waves,summary):
                    for row in group: row['graph']=mode
                all_rows.extend(rows); all_waves.extend(waves); all_summary.extend(summary)
                csv_save(out/'samples.csv',all_rows); csv_save(out/'waves.csv',all_waves)
                csv_save(out/'summary.csv',all_summary)
                save(directory/'metadata.json',info); status.append(info); save(out/'status.json',status)
                csv_save(out/'output_consistency.csv',compare_texts(outputs))
                print(f'{engine} graph={mode}: {info["status"]}; startup={info.get("startup_seconds")}s; quality={info.get("quality_correct")}/{info.get("quality_total")}; decode_graph_true={info.get("decode_graph_true")}',flush=True)
    expected=len(engines)*2*repeats*sum(c for _,c in cases)
    good=sum(r['valid'] for r in all_rows)
    print(f'Configurations: {sum(s["status"]=="PASS" for s in status)}/{len(status)}; valid={good}/{expected}; output={out}',flush=True)
    return int(any(s['status']!='PASS' for s in status) or good!=expected)


if __name__=='__main__':
    raise SystemExit(main())
