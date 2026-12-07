"""LambdaMART 입력 검증, 소규모/전체 학습 및 No-CE 모델 저장."""
import argparse
import json
import math
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

from build_ranking_dataset import require, read_jsonl, sha256, index
from build_ranking_features import FEATURE_NAMES, load_training_data, extract_features

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / 'datasets' / 'clean'
RESULTS = ROOT / 'results'
PARAMS = {
    'objective': 'lambdarank',
    'metric': 'ndcg',
    'eval_at': [1, 3, 5],
    'lambdarank_truncation_level': 8,
    'label_gain': [0, 1],
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 7,
    'max_depth': 3,
    'min_data_in_leaf': 5,
    'min_data_in_bin': 1,
    'lambda_l2': 1.0,
    'feature_fraction': 1.0,
    'bagging_fraction': 1.0,
    'bagging_freq': 0,
    'use_missing': True,
    'zero_as_missing': False,
    'seed': 42,
    'deterministic': True,
    'force_col_wise': True,
    'num_threads': 2,
    'device_type': 'cpu',
    'verbosity': -1,
}
NUM_BOOST_ROUND = 50
SMOKE_GROUPS = 12
SMOKE_ROUNDS = 10


def load_features():
    """5-1/5-2 산출물 무결성, 레이블 및 특징 순서를 검증한다."""
    audit_path = RESULTS / 'ranking_feature_audit.json'
    path = CLEAN / 'train_ranking_features.jsonl'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    require(sha256(path) == audit['output_sha256'], 'Feature file changed')
    require(tuple(audit['feature_names']) == FEATURE_NAMES, 'Audit feature order mismatch')
    groups, hashes = load_training_data()
    require(hashes == audit['input_sha256'], '5-1 inputs changed after feature extraction')
    rows = read_jsonl(path)
    actual = index(rows, 'query_id', 'chunk_id')
    expected = {(qid, r['chunk_id']): r for qid, candidates in groups.items()
                for r in candidates if r['label'] is not None}
    require(actual.keys() == expected.keys(), 'Feature/label key mismatch')
    for key, row in actual.items():
        source = expected[key]
        require(type(row['label']) is int and row['label'] == source['label'], f'Label mismatch: {key}')
        f = row['features']
        require(tuple(f) == FEATURE_NAMES, f'Feature order mismatch: {key}')
        require(type(f['crossencoder_logit']) in (float, int) and math.isfinite(f['crossencoder_logit']), f'Invalid logit: {key}')
        require(f == extract_features(source, f['crossencoder_logit']), f'Feature mismatch: {key}')
    require(len(rows) == audit['rows'], 'Feature row count mismatch')
    require(dict(Counter(str(r['label']) for r in rows)) == audit['labels'], 'Label count mismatch')
    return rows, audit


def make_matrix(rows, audit):
    """동일 질문의 행을 연속 배치하고 group에는 질문별 행 개수를 저장한다."""
    import numpy as np
    grouped = {}
    for row in rows:
        grouped.setdefault(row['query_id'], []).append(row)
    require(list(grouped) == audit['group_query_ids'], 'Group ID order mismatch')
    sizes = [len(group) for group in grouped.values()]
    require(sizes == audit['group_sizes'] and len(sizes) == audit['groups'], 'Group size mismatch')
    ordered = []
    for qid, group in grouped.items():
        require({r['label'] for r in group} == {0, 1}, f'Group without both labels: {qid}')
        ordered.extend(group)
    # LightGBM의 native missing value(NaN)로 변환. 실제 0은 보존한다.
    X = np.asarray([[np.nan if r['features'][k] is None else r['features'][k]
                     for k in FEATURE_NAMES] for r in ordered], dtype=np.float64)
    y = np.asarray([r['label'] for r in ordered], dtype=np.int32)
    require(X.shape == (len(rows), len(FEATURE_NAMES)), 'Invalid matrix shape')
    require(sum(sizes) == len(y) and not np.isinf(X).any(), 'Invalid group/matrix')
    for i, k in enumerate(FEATURE_NAMES):
        require(int(np.isnan(X[:, i]).sum()) == audit['feature_stats'][k]['missing'], f'Missing count mismatch: {k}')
    return X, y, sizes, list(grouped)


def build_lightgbm_dataset(X, y, sizes):
    """LightGBM Dataset을 구성하고 실제 전달된 group/label/feature를 대조한다."""
    import lightgbm as lgb
    import numpy as np
    dataset = lgb.Dataset(X, label=y, group=sizes, feature_name=list(FEATURE_NAMES),
                          params=PARAMS, free_raw_data=False).construct()
    require(dataset.num_data() == len(y) and dataset.num_feature() == X.shape[1], 'LightGBM shape mismatch')
    require(np.array_equal(dataset.get_group(), sizes), 'LightGBM group mismatch')
    require(np.array_equal(dataset.get_label(), y), 'LightGBM label mismatch')
    require(dataset.get_feature_name() == list(FEATURE_NAMES), 'LightGBM feature order mismatch')
    return dataset


def verify_setup(audit, y, sizes, qids, version):
    """5-3 검증 이후 입력과 설정이 변경되지 않았는지 확인한다."""
    path = RESULTS / 'lambdamart_setup.json'
    setup = json.loads(path.read_text(encoding='utf-8'))
    require(setup['params'] == PARAMS and setup['num_boost_round'] == NUM_BOOST_ROUND,
            'Setup parameters changed')
    require(setup['lightgbm_version'] == version, 'LightGBM version changed')
    require(setup['feature_names'] == list(FEATURE_NAMES) and
            setup['rows'] == len(y) and setup['group_sizes'] == sizes and
            setup['group_query_ids'] == qids, 'Setup group/feature mismatch')
    require(setup['feature_sha256'] == audit['output_sha256'] and
            setup['feature_audit_sha256'] == sha256(RESULTS / 'ranking_feature_audit.json'),
            'Setup input changed')
    return sha256(path)


def select_smoke_groups(X, y, sizes, qids):
    """Seed 42로 질문 그룹 전체를 선택한다. 그룹 내부 행은 분리하지 않는다."""
    import numpy as np
    require(len(sizes) >= SMOKE_GROUPS, 'Insufficient groups for smoke test')
    offsets = np.cumsum([0] + sizes)
    chosen = sorted(random.Random(PARAMS['seed']).sample(range(len(sizes)), SMOKE_GROUPS))
    ids = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in chosen])
    return X[ids], y[ids], [sizes[i] for i in chosen], [qids[i] for i in chosen]


def ranking_metrics(scores, y, sizes):
    """레이블이 있는 행만 대상으로 평가한다. 동점은 원래 행 순서 유지."""
    import numpy as np
    require(len(scores) == len(y) == sum(sizes) and np.isfinite(scores).all(), 'Invalid scores')
    metrics = {f'NDCG@{k}': [] for k in PARAMS['eval_at']}
    offset = 0
    for n in sizes:
        labels = y[offset:offset+n]
        order = np.argsort(-scores[offset:offset+n], kind='stable')
        for k in PARAMS['eval_at']:
            discounts = 1 / np.log2(np.arange(2, min(k, n)+2))
            dcg = np.dot(labels[order][:k], discounts)
            ideal = np.dot(np.sort(labels)[::-1][:k], discounts)
            require(ideal > 0, 'Group has no positive')
            metrics[f'NDCG@{k}'].append(float(dcg / ideal))
        offset += n
    return {k: float(np.mean(v)) for k, v in metrics.items()}


def train_model(X, y, sizes, qids, audit, setup_hash, *, smoke):
    """선택된 질문 그룹의 학습, 모델 저장 및 재로드를 검증한다."""
    import lightgbm as lgb
    import numpy as np
    if smoke:
        X, y, sizes, qids = select_smoke_groups(X, y, sizes, qids)
    rounds = SMOKE_ROUNDS if smoke else NUM_BOOST_ROUND
    mode_name = 'Smoke' if smoke else 'Full'
    target = ROOT / 'models' / ('smoke' if smoke else 'lambdamart') / 'lambdamart.txt'
    report_path = RESULTS / ('lambdamart_smoke.json' if smoke else 'lambdamart_training.json')
    require(not target.exists() and not report_path.exists(), 'Training output already exists; archive before rerun')
    dataset = build_lightgbm_dataset(X, y, sizes)
    history = {}
    print(f'[LambdaMART {mode_name} Training]', flush=True)
    print('Rows:', len(y), '| Features:', X.shape[1], '| Groups:', len(sizes))
    print('Group Sizes:', sizes, '| Labels:', dict(Counter(int(v) for v in y)))
    print('Boosting Rounds (requested):', rounds)
    before = ranking_metrics(np.zeros(len(y)), y, sizes)
    start = time.perf_counter()
    model = lgb.train(PARAMS, dataset, num_boost_round=rounds,
                      valid_sets=[dataset], valid_names=['train'],
                      callbacks=[lgb.record_evaluation(history)])
    elapsed = time.perf_counter() - start
    scores = model.predict(X, num_threads=PARAMS['num_threads'])
    require(scores.shape == (len(y),) and np.isfinite(scores).all(), 'Invalid predictions')
    splits = int(model.feature_importance(importance_type='split').sum())
    require(splits > 0 and np.ptp(scores) > 0, 'No nontrivial split or score variation; inspect features/settings')
    after = ranking_metrics(scores, y, sizes)
    print('Before (zero scores):', before)
    for i in range(len(next(iter(history['train'].values())))):
        print(f'Round {i+1}/{rounds} | ' + ' | '.join(f'{k}: {v[i]:.6f}' for k,v in history['train'].items()))
    print('After (train):', after)
    baselines = {name: ranking_metrics(X[:, FEATURE_NAMES.index(feature)], y, sizes)
                 for name, feature in (('rrf', 'rrf_score'), ('crossencoder', 'crossencoder_logit'))}
    if not smoke:
        for name, metrics in baselines.items():
            print(f'{name} (labeled train only):', metrics)
    print('Actual Trees:', model.num_trees(), '| Total Splits:', splits)
    print(f'Score Range: {scores.min():.6f} ~ {scores.max():.6f}')
    print(f'Training Seconds: {elapsed:.4f}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        temp_model = Path(tmp) / 'lambdamart.txt'
        model.save_model(str(temp_model))
        loaded = lgb.Booster(model_file=str(temp_model))
        require(loaded.feature_name() == list(FEATURE_NAMES), 'Reload feature mismatch')
        require(loaded.num_trees() == model.num_trees(), 'Reload tree count mismatch')
        reloaded = loaded.predict(X, num_threads=PARAMS['num_threads'])
        require(np.allclose(scores, reloaded, rtol=0, atol=1e-12), 'Reload prediction mismatch')
        report = {'scope': f'{mode_name.lower()} training; metrics on selected labeled training rows only; not validation',
                  'lightgbm_version': lgb.__version__, 'params': PARAMS,
                  'requested_rounds': rounds, 'actual_trees': model.num_trees(),
                  'total_splits': splits, 'rows': len(y), 'groups': len(sizes),
                  'group_sizes': sizes, 'group_query_ids': qids,
                  'feature_names': list(FEATURE_NAMES), 'labels': dict(Counter(int(v) for v in y)),
                  'feature_sha256': audit['output_sha256'], 'setup_sha256': setup_hash,
                  'before_zero_scores': before, 'after_train': after, 'train_history': history,
                  'labeled_train_baselines': baselines,
                  'score_min': float(scores.min()), 'score_max': float(scores.max()),
                  'training_seconds': elapsed, 'model_sha256': sha256(temp_model),
                  'reload_max_abs_difference': float(np.max(np.abs(scores-reloaded)))}
        payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
        temp_model.replace(target)
        report_path.write_text(payload, encoding='utf-8')
    print('Model Save / Reload: OK')
    print('Prediction Match: OK')
    print('Output:', target)
    print('Results:', report_path)
    print(f'{mode_name} Training: OK')


def export_no_ce(X, y, sizes, qids, audit, setup_hash):
    """6-1: 5-7의 CE 제거 실험을 재현하고 별도 체크포인트로 보존한다."""
    import numpy as np
    import lightgbm as lgb
    # 기존 ablation 학습 및 평가 함수를 재사용한다. 지연 import로 순환 참조를 방지한다.
    from analyze_lambdamart_features import fit_ablation, evaluate, cached_matrix
    from evaluate_reranker import load_candidates, read_json

    target = ROOT / 'models' / 'lambdamart_no_ce' / 'lambdamart.txt'
    report_path = RESULTS / 'lambdamart_no_ce_training.json'
    require(not target.exists() and not report_path.exists(),
            'No-CE output already exists; archive before rerun')
    training_path = RESULTS / 'lambdamart_training.json'
    comparison_path = RESULTS / 'lambdamart_comparison.json'
    analysis_path = RESULTS / 'lambdamart_feature_analysis.json'
    training, comparison, analysis = map(read_json, (training_path, comparison_path, analysis_path))
    full_model = ROOT / 'models' / 'lambdamart' / 'lambdamart.txt'
    require(sha256(full_model) == training['model_sha256'] == comparison['model_sha256'] == analysis['model_sha256'],
            'Full model hash mismatch')
    require(sha256(training_path) == comparison['training_sha256'] == analysis['training_sha256'] and
            sha256(comparison_path) == analysis['comparison_sha256'], 'Stage 5 result hash mismatch')
    require(sha256(RESULTS / 'ranking_feature_audit.json') == comparison['feature_audit_sha256'],
            'Feature audit hash mismatch')
    require(training['setup_sha256'] == setup_hash and training['feature_sha256'] == audit['output_sha256'] and
            training['group_query_ids'] == qids and training['group_sizes'] == sizes and
            training['rows'] == analysis['train_rows'] == len(y) and analysis['train_groups'] == len(sizes),
            'Training data mismatch')
    require(training['params'] == analysis['params'] == PARAMS and
            training['requested_rounds'] == analysis['requested_rounds'] == NUM_BOOST_ROUND,
            'Training parameters changed')
    require(training['lightgbm_version'] == comparison['lightgbm_version'] == analysis['lightgbm_version'] == lgb.__version__,
            'LightGBM version mismatch')
    require(training['feature_names'] == comparison['feature_names'] == analysis['feature_names'] == list(FEATURE_NAMES)
            and comparison['config']['limit'] is None, 'Full comparison required')
    names = [k for k in FEATURE_NAMES if k != 'crossencoder_logit']
    indices = [FEATURE_NAMES.index(k) for k in names]
    experiment = analysis['ablations']['drop_crossencoder_logit']
    require(experiment['removed'] == ['crossencoder_logit'] and experiment['kept'] == names,
            'No-CE ablation mismatch')
    questions, hashes = load_candidates(None)
    require(hashes == comparison['assets'] and len(questions) == analysis['validation_questions'],
            'Validation assets changed')
    cached = {r['id']: r for r in comparison['per_question']}
    previous = {r['id']: r['models']['model'] for r in experiment['per_question']}
    expected = {q['id'] for q in questions}
    require(len(expected) == len(questions) == len(cached) == len(previous) ==
            len(comparison['per_question']) == len(experiment['per_question']) and
            set(cached) == set(previous) == expected and not expected.intersection(qids),
            'Validation query mismatch or overlap')
    matrices = [cached_matrix(q, cached[q['id']]) for q in questions]
    print('[No-CE LambdaMART Export]', flush=True)
    print('Training Assets: OK')
    print('Rows:', len(y), '| Features:', len(names), '| Groups:', len(sizes))
    print('Removed Feature: crossencoder_logit')
    started = time.perf_counter()
    model = fit_ablation(X, y, sizes, names, indices)
    elapsed = time.perf_counter() - started
    require(model.feature_name() == names and model.num_trees() == experiment['actual_trees'],
            'Model feature/tree mismatch')
    splits = int(model.feature_importance(importance_type='split').sum())
    require(splits > 0, 'Model has no splits')
    train_scores = model.predict(X[:, indices], num_threads=PARAMS['num_threads'])
    train_metrics = ranking_metrics(train_scores, y, sizes)

    def verify_ablation(booster):
        summary, details = evaluate(booster, indices, questions, matrices)
        max_diff = 0.0
        for detail in details:
            actual = detail['models']['model']
            old = previous[detail['id']]
            require(actual['ranked_ids'] == old['ranked_ids'] and actual['metrics'] == old['metrics'],
                    f'Ablation rank/metric mismatch: {detail["id"]}')
            require(np.allclose(actual['candidate_scores'], old['candidate_scores'], rtol=0, atol=1e-10),
                    f'Ablation score mismatch: {detail["id"]}')
            max_diff = max(max_diff, float(np.max(np.abs(np.asarray(actual['candidate_scores']) - old['candidate_scores']))))
        require(summary == experiment['summary'], 'Ablation summary mismatch')
        return summary, max_diff

    summary, max_diff = verify_ablation(model)
    print(f'Ablation Exact Rank Match: {len(questions)}/{len(questions)}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        temporary = Path(tmp) / 'lambdamart.txt'
        model.save_model(str(temporary))
        loaded = lgb.Booster(model_file=str(temporary))
        require(loaded.feature_name() == names and loaded.num_trees() == model.num_trees(),
                'Reload feature/tree mismatch')
        reloaded = loaded.predict(X[:, indices], num_threads=PARAMS['num_threads'])
        require(np.allclose(train_scores, reloaded, rtol=0, atol=1e-12), 'Reload training prediction mismatch')
        _, reload_diff = verify_ablation(loaded)
        report = {'scope': 'Reproduction of selected development ablation; not independent final evaluation',
                  'feature_names': names, 'removed_features': ['crossencoder_logit'],
                  'params': PARAMS, 'requested_rounds': NUM_BOOST_ROUND, 'actual_trees': model.num_trees(),
                  'total_splits': splits, 'lightgbm_version': lgb.__version__, 'rows': len(y),
                  'groups': len(sizes), 'group_sizes': sizes, 'group_query_ids': qids,
                  'feature_sha256': audit['output_sha256'], 'setup_sha256': setup_hash,
                  'training_sha256': sha256(training_path), 'comparison_sha256': sha256(comparison_path),
                  'feature_analysis_sha256': sha256(analysis_path), 'validation_assets': hashes,
                  'model_sha256': sha256(temporary), 'validation_questions': len(questions),
                  'ablation_exact_rank_match': len(questions), 'reload_exact_rank_match': len(questions),
                  'ablation_max_abs_difference': max_diff, 'reload_ablation_max_abs_difference': reload_diff,
                  'reload_train_max_abs_difference': float(np.max(np.abs(train_scores-reloaded))),
                  'train_metrics': train_metrics, 'validation_summary': summary, 'training_seconds': elapsed,
                  'limitations': ['Validation was used for exploratory model selection.',
                                  'Cached base embedding candidates only; no live retrieval latency measured.',
                                  'No CE model is loaded or invoked by this export mode.']}
        payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        temporary.replace(target)
        report_path.write_text(payload, encoding='utf-8')
    print('Actual Trees:', model.num_trees(), '| Total Splits:', splits)
    print('Train NDCG:', train_metrics)
    for scope in ('document', 'evidence'):
        if scope in summary:
            metrics = summary[scope]['metrics']
            print(scope, '| ' + ' | '.join(f'{k}: {metrics[k]:.6f}' for k in ('Hit@5', 'MRR@10', 'NDCG@5')))
    print(f'Reload Exact Rank Match: {len(questions)}/{len(questions)}')
    print('CrossEncoder Inference: Not executed')
    print('Output:', target)
    print('Results:', report_path)
    print('No-CE Export: OK')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('setup', 'smoke', 'train', 'no-ce'), default='setup')
    args = parser.parse_args()
    import lightgbm as lgb
    rows, audit = load_features()
    X, y, sizes, qids = make_matrix(rows, audit)
    if args.mode == 'no-ce':
        setup_hash = verify_setup(audit, y, sizes, qids, lgb.__version__)
        return export_no_ce(X, y, sizes, qids, audit, setup_hash)
    if args.mode in ('smoke', 'train'):
        setup_hash = verify_setup(audit, y, sizes, qids, lgb.__version__)
        train_model(X, y, sizes, qids, audit, setup_hash, smoke=args.mode == 'smoke')
        return
    dataset = build_lightgbm_dataset(X, y, sizes)
    report = {'scope': 'setup only; no boosting or model fitting', 'lightgbm_version': lgb.__version__,
              'params': PARAMS, 'num_boost_round': NUM_BOOST_ROUND,
              'feature_names': list(FEATURE_NAMES), 'rows': len(y), 'groups': len(sizes),
              'group_sizes': sizes, 'group_query_ids': qids,
              'feature_sha256': audit['output_sha256'],
              'feature_audit_sha256': sha256(RESULTS / 'ranking_feature_audit.json'),
              'labels': dict(Counter(int(v) for v in y)), 'num_bins': {name: dataset.feature_num_bin(i) for i, name in enumerate(FEATURE_NAMES)}}
    path = RESULTS / 'lambdamart_setup.json'
    require(not path.exists(), 'Setup output already exists; archive before rerun')
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    print('[LambdaMART Setup]')
    print('LightGBM:', lgb.__version__)
    print('Objective:', PARAMS['objective'], '| Boosting:', PARAMS['boosting_type'], '| Device:', PARAMS['device_type'])
    print('Rows:', len(y), '| Features:', X.shape[1], '| Groups:', len(sizes))
    print('Group Size Distribution:', dict(sorted(Counter(sizes).items())))
    print('Group Size Sum:', sum(sizes), '| Labels:', report['labels'])
    print('Feature Bins:', report['num_bins'])
    print('Boosting Rounds (planned):', NUM_BOOST_ROUND)
    print('Dataset Construction: OK')
    print('Training: Not executed')
    print('Results:', path)
    print('LambdaMART Setup: OK')


if __name__ == '__main__':
    main()
