"""기존 MoE 벤치마크를 결정적 연산으로 재실행하고 생성 시퀀스 재현성을 비교한다."""
import os
import sys
import json
from collections import Counter, defaultdict
from pathlib import Path

# CUDA 및 PyTorch 초기화 전에 cuBLAS 결정성 설정을 적용한다.
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import torch
from benchmark_moe import main as benchmark_main

BASELINE = Path('results/benchmark')
OUTPUT = Path('results/benchmark_deterministic')


def sequence_summary(path):
    """입력별 생성 시퀀스 종류와 기준 라우팅 결과 일치 건수를 집계한다."""
    rows = json.loads((path / 'generated.json').read_text(encoding='utf-8'))
    groups = defaultdict(list)
    for row in rows:
        groups[row['prompt']].append(row)
    return {prompt: dict(requests=len(group),
                         unique_sequences=len(counts := Counter(tuple(r['generated_token_ids']) for r in group)),
                         modal_sequence_count=max(counts.values()),
                         routing_output_matches=sum(r['routing_output_match'] for r in group))
            for prompt, group in groups.items()}


def main():
    """기존 데이터와 동일한 설정으로 결정적 실행 결과를 별도 저장한다."""
    if len(sys.argv) != 1:
        raise SystemExit('사용법: python scripts/check_moe_determinism.py')
    baseline_meta = json.loads((BASELINE / 'metadata.json').read_text(encoding='utf-8'))
    baseline = sequence_summary(BASELINE)
    if OUTPUT.exists():
        raise FileExistsError(f'기존 결과 보존: {OUTPUT}')
    # 지원되지 않는 비결정적 연산은 경고로 무시하지 않고 오류로 처리한다.
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(f'Deterministic algorithms: {torch.are_deterministic_algorithms_enabled()}', flush=True)
    # 기존 성능 측정 함수를 재사용하고 결과 경로만 분리한다.
    sys.argv = [sys.argv[0], '--output', str(OUTPUT),
                '--warmup', str(baseline_meta['warmup']),
                '--repeats', str(baseline_meta['repeats']),
                '--max-new-tokens', str(baseline_meta['max_new_tokens'])]
    benchmark_main()
    meta_path = OUTPUT / 'metadata.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    metadata.update(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                    deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                    cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                    cudnn_benchmark=torch.backends.cudnn.benchmark,
                    cudnn_deterministic=torch.backends.cudnn.deterministic)
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    strict = sequence_summary(OUTPUT)
    if baseline.keys() != strict.keys() or any(baseline[k]['requests'] != strict[k]['requests'] for k in baseline):
        raise ValueError('기본/결정적 실행의 입력 또는 반복 횟수가 다릅니다.')
    comparison = {k: {'default': baseline[k], 'deterministic': strict[k]} for k in baseline}
    (OUTPUT / 'sequence_comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\nSequence reproducibility (unique sequences / requests)')
    for k, r in comparison.items():
        a, b = r['default'], r['deterministic']
        print(f'{k:10s} default={a["unique_sequences"]}/{a["requests"]} '
              f'deterministic={b["unique_sequences"]}/{b["requests"]} '
              f'routing_match={b["routing_output_matches"]}/{b["requests"]}')
    consistent = sum(r['unique_sequences'] == 1 for r in strict.values())
    print(f'Deterministic repeat consistency: {consistent}/{len(strict)} prompt groups')


if __name__ == '__main__':
    main()
