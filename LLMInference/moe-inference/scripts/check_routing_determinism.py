"""결정적 설정에서 실제 Router 기록과 Hook 없는 생성 결과의 일치를 확인한다."""
import os
import sys
import json
from pathlib import Path
from collections import defaultdict, Counter

# 기존 모델 캐시만 사용하고 CUDA 초기화 전에 결정성 설정을 적용한다.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import torch
from measure_moe_routing import main as routing_main

BASE = Path('results/routing')
BENCH = Path('results/benchmark_deterministic')
OUTPUT = Path('results/routing_deterministic')


def read_json(path):
    """기존 측정 자료를 읽는다."""
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    """원본 라우팅 코드를 재사용하고 실제 생성 토큰을 비교한다."""
    if len(sys.argv) != 1:
        raise SystemExit('사용법: python scripts/check_routing_determinism.py')
    if OUTPUT.exists():
        raise FileExistsError(f'기존 결과 보존: {OUTPUT}')
    baseline = read_json(BASE / 'metadata.json')
    bench = read_json(BENCH / 'metadata.json')
    original = {r['prompt_id']: r for r in read_json(BASE / 'inputs.json')}
    grouped = defaultdict(list)
    for row in read_json(BENCH / 'generated.json'):
        grouped[row['prompt']].append(tuple(row['generated_token_ids']))
    for key in ('model', 'revision', 'dtype', 'attention', 'max_new_tokens', 'batch_size'):
        if baseline[key] != bench[key]:
            raise ValueError(f'기존 실험 설정 불일치: {key}')
    if not bench.get('deterministic_algorithms') or bench.get('cublas_workspace_config') != ':4096:8':
        raise ValueError('결정적 벤치마크 설정 불일치')
    if grouped.keys() != original.keys() or any(len(g) != bench['repeats'] or len(set(g)) != 1 for g in grouped.values()):
        raise ValueError('결정적 벤치마크 반복 재현성 또는 입력 불일치')
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # 모델과 입력은 원본 스크립트와 동일하게 유지한다.
    sys.argv = [sys.argv[0], '--output', str(OUTPUT), '--revision', baseline['revision'],
                '--max-new-tokens', str(baseline['max_new_tokens'])]
    routing_main()
    meta_path = OUTPUT / 'metadata.json'
    meta = read_json(meta_path)
    meta.update(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                hf_hub_offline=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    actual = {r['prompt_id']: r for r in read_json(OUTPUT / 'inputs.json')}
    if actual.keys() != original.keys():
        raise ValueError('라우팅 입력 그룹 불일치')
    comparison = []
    for key, row in actual.items():
        if row['input_token_ids'] != original[key]['input_token_ids']:
            raise ValueError(f'입력 토큰 불일치: {key}')
        seq = tuple(row['generated_token_ids'])
        matches = Counter(grouped[key])[seq]
        comparison.append(dict(prompt=key, deterministic_routing_token_ids=list(seq),
                               deterministic_benchmark_token_ids=list(grouped[key][0]),
                               original_routing_token_ids=original[key]['generated_token_ids'],
                               benchmark_matches=matches, requests=len(grouped[key]),
                               original_routing_match=list(seq) == original[key]['generated_token_ids']))
        print(f'{key:10s} deterministic routing vs benchmark={matches}/{len(grouped[key])}', flush=True)
    (OUTPUT / 'sequence_comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')
    total = sum(r['requests'] for r in comparison)
    matches = sum(r['benchmark_matches'] for r in comparison)
    print(f'Deterministic routing vs benchmark: {matches}/{total}')
    if matches != total:
        print('불일치 관찰: 원시 결과는 보존했습니다.')


if __name__ == '__main__':
    main()
