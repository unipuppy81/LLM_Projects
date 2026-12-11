"""서버 워밍업 이후의 요청만 Nsight Systems로 수집한다."""
import argparse
import json
import os
import re
import shlex
import signal
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from benchmark_cuda_graph import ENGINES, graph_command
from benchmark_engines import engine_env, new_output, MemorySampler, wave, csv_save
from check_engine_servers import ROOT, load_assets, free_port, http_json, save, OPENER


def invoke(cmd, log, timeout=180):
    """실행 명령 및 반환 상태를 기록하고 실패를 전파한다."""
    with log.open('a', encoding='utf-8') as f:
        f.write('\n$ ' + shlex.join(map(str, cmd)) + '\n')
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                           check=False)
        f.write(f'\nreturncode={p.returncode}\n')
    p.check_returncode()


def cleanup(cmd, log, timeout):
    """정리 명령의 실패가 기존 예외를 덮어쓰지 않도록 한다."""
    original_error = sys.exc_info()[0] is not None
    try:
        invoke(cmd, log, timeout=timeout)
    except Exception as exc:
        with log.open('a', encoding='utf-8') as f:
            f.write(f'\ncleanup_error={exc!r}\n')
        if not original_error:
            raise


def ready(base, proc, launch_log, timeout=1200):
    """서버의 health 및 모델 목록을 확인한다."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # launch가 정상적으로 분리되는 경우 반환 코드 0도 허용한다.
        rc = proc.poll()
        if rc is not None and rc != 0:
            raise RuntimeError(f'nsys launch 종료 코드 {rc}: {launch_log} 확인')
        try:
            with OPENER.open(base + '/health', timeout=3) as response:
                if response.status != 200:
                    raise OSError('health failed')
            models = http_json(base, '/v1/models', timeout=3)
            if models.get('data'):
                return models['data'][0]['id']
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise TimeoutError(f'서버 준비 시간 초과: {launch_log} 확인')


def active_sessions(nsys):
    """현재 세션 목록을 읽는다. 다른 작업의 세션은 종료하지 않는다."""
    return subprocess.check_output([nsys, 'sessions', 'list'], text=True,
                                   stderr=subprocess.STDOUT, timeout=30)


def finish_launch(nsys, session, shutdown, proc, log):
    """해당 세션 및 직접 시작한 프로세스만 정리한다."""
    original_error = sys.exc_info()[0] is not None
    try:
        if session in active_sessions(nsys):
            cleanup(shutdown, log, timeout=120)
    except Exception as exc:
        with log.open('a', encoding='utf-8') as f:
            f.write(f'\nshutdown_error={exc!r}\n')
        if not original_error:
            raise
    finally:
        # 세션 종료 후에도 launch CLI가 반환되지 않으면 자체 프로세스 그룹을 정리한다.
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    continue
        with log.open('a', encoding='utf-8') as f:
            f.write(f'\nlaunch_returncode={proc.poll()}\n')


def run_case(nsys, engine, mode, assets, inputs, directory, count):
    """서버를 프로파일러에서 실행하고 준비 완료 후 수집 세션을 시작한다."""
    directory.mkdir()
    tag = f'{engine}_graph_{mode}'
    session = 'graph_' + uuid.uuid4().hex[:12]
    port = free_port()
    base = f'http://127.0.0.1:{port}'
    cmd = graph_command(engine, assets, port, mode)
    prefix = directory / tag
    report = prefix.with_suffix('.nsys-rep')
    log = directory / 'nsys.log'
    launch = [nsys, 'launch', f'--session-new={session}', '--trace=cuda,nvtx',
              '--cuda-graph-trace=node',
              '--show-output=true', *cmd]
    # 2025.6.3 launch 도움말 기준: CPU 샘플링과 컨텍스트 스위치는 start 전용이다.
    start = [nsys, 'start', f'--session={session}', '--sample=none',
             '--cpuctxsw=none', '-o', str(prefix)]
    stop = [nsys, 'stop', f'--session={session}']
    shutdown = [nsys, 'shutdown', f'--session={session}', '--kill=sigterm']
    stats = [nsys, 'stats', '--report', 'cuda_api_sum,cuda_gpu_kern_sum', str(report)]
    save(directory / 'commands.json', dict(launch=launch, start=start, stop=stop,
                                          shutdown=shutdown, stats=stats))
    save(directory / 'metadata.json', dict(engine=engine, graph=mode, concurrency=count,
         input_length=512, output_tokens=128, warmup_waves=1, captured_waves=1,
         scope='서버 준비 및 워밍업 이후 단일 HTTP 요청 묶음; 초기화 제외; 프로파일러 오버헤드 포함'))
    proc = None
    launch_log = directory / 'launch.log'
    with engine_env(engine):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='0')
        try:
            # 장시간 실행되는 서버와 수집 제어 명령을 분리한다.
            # launch CLI의 반환을 기다리면 start에 도달할 수 없다.
            with log.open('a', encoding='utf-8') as f:
                f.write('\n$ ' + shlex.join(map(str, launch)) + '\n')
            with launch_log.open('w', encoding='utf-8') as f:
                proc = subprocess.Popen(launch, stdout=f, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            model = ready(base, proc, launch_log)
            print(f'{tag}: 서버 준비 완료', flush=True)
            with MemorySampler() as sampler:
                _, warm, w = wave(base, model, engine, inputs[f'512_{count}_-1'], 512, -1, sampler)
                save(directory / 'warmup_events.json', warm)
                if w['valid'] != count:
                    raise RuntimeError('워밍업 요청 검증 실패')
                invoke(start, log)
                print(f'{tag}: 프로파일링 수집 시작', flush=True)
                try:
                    rows, details, w = wave(base, model, engine, inputs[f'512_{count}_0'], 512, 0, sampler)
                    save(directory / 'events.json', details)
                    save(directory / 'wave.json', w)
                    csv_save(directory / 'samples.csv', rows)
                    if w['valid'] != count:
                        raise RuntimeError('프로파일링 요청 검증 실패')
                finally:
                    cleanup(stop, log, timeout=300)
                    csv_save(directory / 'gpu_samples.csv', sampler.rows)
        finally:
            if proc is not None:
                finish_launch(nsys, session, shutdown, proc, log)
    if not report.is_file() or report.stat().st_size == 0:
        raise RuntimeError(f'리포트 생성 실패: {report}')
    invoke(stats, directory / 'stats.log', timeout=300)
    # 실제 요청 구간의 CUDA API 이름으로 Graph replay 유무를 확인한다.
    text = (directory / 'stats.log').read_text(encoding='utf-8', errors='replace')
    graph_lines = [line for line in text.splitlines() if 'GraphLaunch' in line]
    kernel_lines = [line for line in text.splitlines() if 'LaunchKernel' in line]
    save(directory / 'api_evidence.json', dict(graph_launch_lines=graph_lines,
         kernel_launch_lines=kernel_lines, report_bytes=report.stat().st_size))
    if not graph_lines and not kernel_lines:
        raise RuntimeError('CUDA 실행 API 통계 없음: stats.log 확인')
    if mode == 'on' and not graph_lines:
        raise RuntimeError('Graph launch 미확인: stats.log 확인')
    if mode == 'off' and graph_lines:
        raise RuntimeError('OFF 조건에서 Graph launch 발견: stats.log 확인')
    print(f'{tag}: PASS; valid={count}/{count}; report={report}; graph_api={len(graph_lines)}', flush=True)
    return dict(engine=engine, graph=mode, valid=count, report=str(report), graph_launch_lines=graph_lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=(*ENGINES, 'all'), default='all')
    parser.add_argument('--concurrency', type=int, choices=(1, 2, 4, 8, 16, 32), default=1)
    parser.add_argument('--source', type=Path, default=ROOT/'results'/'cuda_graph')
    args = parser.parse_args()
    nsys = shutil.which('nsys')
    if not nsys:
        raise RuntimeError('nsys CLI를 찾지 못했습니다.')
    # 이전 실패로 남은 세션은 자동 종료하지 않고 명시적으로 안내한다.
    stale = sorted(set(re.findall(r'\bgraph_[0-9a-f]{12}\b', active_sessions(nsys))))
    if stale:
        for session in stale:
            print(f'이전 세션 확인: nsys shutdown --session={session} --kill=sigterm', flush=True)
        return 1
    # 본 벤치마크 입력을 그대로 사용한다.
    inputs = json.loads((args.source/'inputs.json').read_text(encoding='utf-8'))
    for r in (-1, 0):
        if len(inputs[f'512_{args.concurrency}_{r}']) != args.concurrency:
            raise RuntimeError('원본 입력과 동시 요청 수 불일치')
    assets = load_assets()
    out = new_output(ROOT/'results'/f'cuda_graph_profile_c{args.concurrency}')
    save(out/'metadata.json', dict(source=str(args.source), concurrency=args.concurrency,
         nsys_version=subprocess.check_output([nsys,'--version'],text=True).strip()))
    statuses = []
    for engine in ENGINES if args.engine == 'all' else (args.engine,):
        for mode in ('off','on'):
            print(f'{engine} graph={mode}: Nsight Systems 시작',flush=True)
            try:
                statuses.append(run_case(nsys,engine,mode,assets,inputs,out/f'{engine}_{mode}',args.concurrency))
            except Exception as exc:
                statuses.append(dict(engine=engine,graph=mode,error=repr(exc)))
                save(out/'status.json',statuses)
                print(f'ERROR: {exc}; output={out}',flush=True)
                return 1
            save(out/'status.json',statuses)
    print(f'Configurations: {len(statuses)}/{len(statuses)}; output={out}',flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
