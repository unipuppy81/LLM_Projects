"""CrossEncoder 학습: Forward, BCE, Smoke Test 및 전체 Fine-tuning."""

import argparse
import json
import random
import math
import hashlib
import time
import gc
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT.parent / 'models' / 'ms-marco-MiniLM-L6-v2'
DATA_PATH = ROOT / 'datasets' / 'clean' / 'train_reranker_pairs.jsonl'
MAX_LENGTH = 512
SMOKE_PATH = ROOT / 'models' / 'smoke' / 'reranker'
TRAIN_PATH = ROOT / 'models' / 'reranker_bce'
RESULT_PATH = ROOT / 'results' / 'reranker_training.json'


def get_device():
    """사용 가능한 GPU를 우선 선택한다."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_model(device):
    """기존 MiniLM 토크나이저와 단일 Logit 분류 모델을 로딩한다."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH, local_files_only=True
    ).to(device)
    if model.config.num_labels != 1:
        raise ValueError('Expected a single-logit CrossEncoder')
    return tokenizer, model


def load_sample():
    """동일 질문의 Positive, Hard Negative, Random Negative를 선택한다."""
    with DATA_PATH.open(encoding='utf-8') as file:
        rows = [json.loads(line) for line in file if line.strip()]
    groups = {}
    for row in rows:
        groups.setdefault(row['query_id'], {}).setdefault(row['pair_type'], row)
    types = ('positive', 'hard', 'random')
    for group in groups.values():
        if all(kind in group for kind in types):
            samples = [group[kind] for kind in types]
            if len({row['query'] for row in samples}) != 1:
                raise ValueError('Query mismatch')
            if [row['label'] for row in samples] != [1, 0, 0]:
                raise ValueError('Unexpected labels')
            return samples
    raise ValueError('No question with all three pair types')


def forward_pairs(model, tokenizer, rows, device):
    """질문과 문서의 결합 입력으로 미분 가능한 Logit을 계산한다."""
    inputs = tokenizer(
        [row['query'] for row in rows],
        [row['document'] for row in rows],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors='pt',
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    logits = model(**inputs).logits.squeeze(-1)
    return logits, inputs


def compute_loss(logits, rows):
    """단일 Logit과 0/1 관련성 레이블로 Pointwise BCE Loss를 계산한다."""
    if logits.shape != (len(rows),):
        raise ValueError('Invalid logits shape')
    if not all(row['label'] in (0, 1) for row in rows):
        raise ValueError('Expected binary labels')
    labels = torch.tensor(
        [row['label'] for row in rows], dtype=torch.float32, device=logits.device
    )
    # BCEWithLogitsLoss는 내부적으로 Sigmoid와 BCE를 안정적으로 계산한다.
    criterion = torch.nn.BCEWithLogitsLoss(reduction='none')
    pair_losses = criterion(logits.float(), labels)
    return pair_losses.mean(), pair_losses


def validate_loss(model, tokenizer, rows, device):
    """학습 모드에서 Loss와 역전파를 검증한다. 가중치는 변경하지 않는다."""
    torch.manual_seed(42)
    model.train()
    model.zero_grad(set_to_none=True)
    logits, _ = forward_pairs(model, tokenizer, rows, device)
    if not torch.isfinite(logits).all().item():
        raise ValueError('Non-finite logits')
    loss, pair_losses = compute_loss(logits, rows)
    if not torch.isfinite(loss).item():
        raise ValueError('Non-finite loss')

    loss.backward()

    # 실제 역전파된 파라미터의 Gradient를 검사한다.
    gradients = [p.grad.detach() for p in model.parameters() if p.grad is not None]
    if not gradients:
        raise ValueError('No parameter gradients')
    if not all(torch.isfinite(grad).all().item() for grad in gradients):
        raise ValueError('Non-finite gradients')
    gradient_norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(grad.float()) for grad in gradients
    ])).item()
    if not (0 < gradient_norm < float('inf')):
        raise ValueError('Invalid gradient norm')

    print('[CrossEncoder BCE Loss Validation]')
    print('Device:', device)
    for row, logit, pair_loss in zip(rows, logits.detach().cpu().tolist(),
                                     pair_losses.detach().cpu().tolist()):
        print(f"{row['pair_type']:>8} | Label: {row['label']} | Logit: {logit:.4f} | BCE: {pair_loss:.6f}")
    print(f'Mean Loss: {loss.item():.6f}')
    print('Gradient Tensors:', len(gradients))
    print(f'Gradient L2 Norm: {gradient_norm:.6f}')
    print('Backward Pass: OK')
    print('Optimizer Step: Not executed')
    model.zero_grad(set_to_none=True)


def load_smoke_rows(seed, question_count=4):
    """같은 질문의 Positive/Hard/Random을 하나씩 선택한다."""
    with DATA_PATH.open(encoding='utf-8') as file:
        rows = [json.loads(line) for line in file if line.strip()]
    groups = {}
    for row in rows:
        groups.setdefault(row['query_id'], {}).setdefault(row['pair_type'], row)
    types = ('positive', 'hard', 'random')
    eligible = sorted(qid for qid, group in groups.items()
                      if all(kind in group for kind in types))
    if len(eligible) < question_count:
        raise ValueError('Not enough complete question groups')
    selected = random.Random(seed).sample(eligible, question_count)
    result = []
    for qid in selected:
        group = [groups[qid][kind] for kind in types]
        if len({row['query'] for row in group}) != 1 or [r['label'] for r in group] != [1, 0, 0]:
            raise ValueError(f'Invalid question group: {qid}')
        result.extend(group)
    return result


def evaluate_pairs(model, tokenizer, rows, device, batch_size):
    """Dropout을 끄고 동일 입력의 평균 BCE 및 Logit을 계산한다."""
    model.eval()
    scores = []
    loss_sum = 0.0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            logits, _ = forward_pairs(model, tokenizer, batch, device)
            _, losses = compute_loss(logits, batch)
            if not torch.isfinite(losses).all().item():
                raise ValueError('Non-finite evaluation loss')
            loss_sum += losses.sum().item()
            scores.append(logits.float().cpu())
    return loss_sum / len(rows), torch.cat(scores)


def train_epoch(model, tokenizer, rows, device, optimizer, batch_size, accumulation, rng):
    """한 Epoch 학습. 마지막 불완전 누적 배치도 실제 표본 수로 정규화한다."""
    model.train()
    shuffled = list(rows)
    rng.shuffle(shuffled)
    loss_sum, steps = 0.0, 0
    effective_batch = batch_size * accumulation
    for start in range(0, len(shuffled), effective_batch):
        window = shuffled[start:start + effective_batch]
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(window), batch_size):
            batch = window[offset:offset + batch_size]
            logits, _ = forward_pairs(model, tokenizer, batch, device)
            _, losses = compute_loss(logits, batch)
            if not torch.isfinite(losses).all().item():
                raise ValueError('Non-finite training loss')
            loss_sum += losses.detach().sum().item()
            # 모든 누적 구간에서 표본당 동일한 가중치를 적용한다.
            (losses.sum() / len(window)).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not math.isfinite(norm.item()):
            raise ValueError('Non-finite gradient norm')
        optimizer.step()
        steps += 1
    optimizer.zero_grad(set_to_none=True)
    return loss_sum / len(rows), steps


def smoke_train(model, tokenizer, device, output):
    """작은 데이터에서 실제 가중치 갱신과 체크포인트 재로드를 검증한다."""
    seed, batch_size, accumulation, epochs, lr = 42, 2, 4, 2, 2e-5
    if output.exists():
        raise FileExistsError(f'Checkpoint already exists: {output}; use --output for a new directory')
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = load_smoke_rows(seed)
    before_loss, _ = evaluate_pairs(model, tokenizer, rows, device, batch_size)
    # 단일 Logit 분류 헤드의 학습 전 가중치를 보존한다.
    tracked = [(name, param, param.detach().cpu().clone())
               for name, param in model.named_parameters()
               if param.requires_grad and 'classifier' in name]
    if not tracked:
        raise ValueError('No trainable classifier parameters')
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    print('[CrossEncoder Smoke Training]', flush=True)
    print('Device:', device)
    print('Questions:', len({r['query_id'] for r in rows}))
    print('Pairs:', len(rows))
    print('Batch Size:', batch_size, '| Gradient Accumulation:', accumulation)
    print('Learning Rate:', lr, '| Epochs:', epochs, '| Seed:', seed)
    print(f'Before Eval Loss: {before_loss:.6f}', flush=True)
    total_steps = 0
    for epoch in range(1, epochs + 1):
        loss, steps = train_epoch(model, tokenizer, rows, device, optimizer,
                                  batch_size, accumulation, rng)
        total_steps += steps
        print(f'Epoch {epoch}/{epochs} | Train Loss: {loss:.6f} | Optimizer Steps: {steps}', flush=True)
    after_loss, after_logits = evaluate_pairs(model, tokenizer, rows, device, batch_size)
    delta = max((param.detach().cpu() - original).abs().max().item()
                for _, param, original in tracked)
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError('Classifier weights did not update correctly')
    print(f'After Eval Loss: {after_loss:.6f}')
    print('Total Optimizer Steps:', total_steps)
    print(f'Classifier Max Weight Change: {delta:.8f}')
    print('Weight Update: OK', flush=True)
    # 기존 원본 모델과 다른 경로에만 저장한다.
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    del optimizer
    reloaded_tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True)
    reloaded_model = AutoModelForSequenceClassification.from_pretrained(
        output, local_files_only=True).to(device)
    _, reloaded_logits = evaluate_pairs(reloaded_model, reloaded_tokenizer, rows, device, batch_size)
    if not torch.allclose(after_logits, reloaded_logits, atol=1e-4, rtol=1e-4):
        raise ValueError('Reloaded logits differ from saved model')
    print('Checkpoint Save / Reload: OK')
    print('Inference Match: OK')
    print('Output:', output)
    print('Smoke Training: OK')


def load_training_rows():
    """승인된 원본 Triplet과 생성된 Pair 파일을 다시 대조한다."""
    from build_reranker_dataset import build_pairs
    from train_embedding import load_data

    datasets, hashes = load_data()
    expected = build_pairs(datasets)
    raw = DATA_PATH.read_bytes()
    rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    def indexed(items):
        result = {(r['query_id'], r['chunk_id']): r for r in items}
        if len(result) != len(items):
            raise ValueError('Duplicate question/chunk pair')
        return result
    if not rows or indexed(rows) != indexed(expected):
        raise ValueError('Pair dataset differs from approved source; rebuild it first')
    counts = Counter(r['pair_type'] for r in rows)
    if not all(counts[k] for k in ('positive', 'hard', 'random')):
        raise ValueError('Missing pair type')
    hashes[DATA_PATH.name] = hashlib.sha256(raw).hexdigest()
    return rows, hashes


def token_length_stats(tokenizer, rows):
    """결합 입력의 원래 길이를 측정한다. 잘림은 정답 근거 손실과 동일하지 않다."""
    stats = {}
    for kind in ('positive', 'hard', 'random'):
        subset = [r for r in rows if r['pair_type'] == kind]
        lengths = []
        for start in range(0, len(subset), 16):
            batch = subset[start:start + 16]
            encoded = tokenizer([r['query'] for r in batch],
                                [r['document'] for r in batch],
                                truncation=False, padding=False, verbose=False)
            lengths.extend(len(ids) for ids in encoded['input_ids'])
        stats[kind] = {'pairs': len(lengths), 'max_tokens': max(lengths),
                       'truncated_pairs': sum(n > MAX_LENGTH for n in lengths)}
    return stats


def full_train(model, tokenizer, device, output, result_path, epochs, batch_size, accumulation, lr, seed):
    """원본 모델에서 고정 Epoch 동안 전체 Pair를 학습하고 결과를 기록한다."""
    if epochs < 1 or batch_size < 1 or accumulation < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid training configuration')
    if output.exists() or result_path.exists():
        raise FileExistsError('Output or results already exist; choose new --output and --results')
    if result_path.resolve().is_relative_to(output.resolve()):
        raise ValueError('Results must be outside the model checkpoint directory')
    if output.resolve().is_relative_to(MODEL_PATH.resolve()) or result_path.resolve().is_relative_to(MODEL_PATH.resolve()):
        raise ValueError('Cannot write inside the original model directory')
    rows, hashes = load_training_rows()
    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    counts = Counter(r['pair_type'] for r in rows)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    if trainable != total_params:
        raise ValueError('Expected all parameters to be trainable')
    stats = token_length_stats(tokenizer, rows)
    print('\n[CrossEncoder Full Training]', flush=True)
    print('Device:', device)
    print('Questions:', len({r['query_id'] for r in rows}))
    print('Pairs:', len(rows), '| Types:', dict(counts))
    print('Trainable Parameters:', trainable, '/', total_params)
    print('Batch Size:', batch_size, '| Gradient Accumulation:', accumulation)
    print('Learning Rate:', lr, '| Epochs:', epochs, '| Seed:', seed)
    print('Token Length Stats:', stats, flush=True)
    before_loss, _ = evaluate_pairs(model, tokenizer, rows, device, batch_size)
    print(f'Before Train-set Eval Loss: {before_loss:.6f}', flush=True)
    tracked = [(p, p.detach().cpu().clone()) for name, p in model.named_parameters()
               if 'classifier' in name and p.requires_grad]
    if not tracked:
        raise ValueError('No trainable classifier parameters')
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history = []
    expected_steps = math.ceil(len(rows) / (batch_size * accumulation))
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        loss, steps = train_epoch(model, tokenizer, rows, device, optimizer,
                                  batch_size, accumulation, rng)
        if steps != expected_steps:
            raise ValueError('Unexpected optimizer step count')
        seconds = time.perf_counter() - start
        history.append({'epoch': epoch, 'train_loss': loss, 'optimizer_steps': steps,
                        'training_seconds': seconds})
        print(f'Epoch {epoch}/{epochs} | Train Loss: {loss:.6f} | Optimizer Steps: {steps} | Seconds: {seconds:.2f}', flush=True)
    after_loss, after_logits = evaluate_pairs(model, tokenizer, rows, device, batch_size)
    delta = max((p.detach().cpu() - original).abs().max().item() for p, original in tracked)
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError('Classifier weights did not update correctly')
    total_steps = sum(r['optimizer_steps'] for r in history)
    print(f'After Train-set Eval Loss: {after_loss:.6f}')
    print('Total Optimizer Steps:', total_steps)
    print(f'Classifier Max Weight Change: {delta:.8f}')
    print('Weight Update: OK', flush=True)
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    # Optimizer 상태와 원본 모델의 GPU 메모리를 비운 후 재로드한다.
    del optimizer, tracked
    model.to('cpu')
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()
    reloaded_tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True)
    reloaded_model = AutoModelForSequenceClassification.from_pretrained(output, local_files_only=True).to(device)
    _, reloaded_logits = evaluate_pairs(reloaded_model, reloaded_tokenizer, rows, device, batch_size)
    if not torch.allclose(after_logits, reloaded_logits, atol=1e-4, rtol=1e-4):
        raise ValueError('Reloaded logits differ from saved model')
    print('Checkpoint Save / Reload: OK')
    print('Inference Match: OK')
    result = {
        'base_model': str(MODEL_PATH), 'checkpoint': str(output), 'device': str(device),
        'torch_version': str(torch.__version__), 'dataset_hashes': hashes,
        'questions': len({r['query_id'] for r in rows}), 'pairs': len(rows),
        'pair_counts': dict(counts), 'trainable_parameters': trainable,
        'config': {'epochs': epochs, 'batch_size': batch_size, 'gradient_accumulation': accumulation,
                   'learning_rate': lr, 'seed': seed, 'max_length': MAX_LENGTH,
                   'optimizer': 'AdamW', 'weight_decay': 0.01, 'gradient_clip': 1.0,
                   'loss': 'BCEWithLogitsLoss', 'class_weighting': 'none'},
        'token_length_stats': stats, 'before_train_set_eval_loss': before_loss,
        'after_train_set_eval_loss': after_loss, 'history': history,
        'total_optimizer_steps': total_steps, 'classifier_max_weight_change': delta,
        'checkpoint_reload_match': True, 'evaluation_scope': 'training_pairs_only',
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open('x', encoding='utf-8') as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    print('Output:', output)
    print('Results:', result_path)
    print('Full Training: OK')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('forward', 'loss', 'smoke', 'train'), default='forward')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--results', type=Path, default=RESULT_PATH)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    device = get_device()
    tokenizer, model = load_model(device)
    if args.mode == 'smoke':
        smoke_train(model, tokenizer, device, args.output or SMOKE_PATH)
        return
    if args.mode == 'train':
        full_train(model, tokenizer, device, args.output or TRAIN_PATH, args.results,
                   args.epochs, args.batch_size, args.accumulation, args.lr, args.seed)
        return
    rows = load_sample()
    if args.mode == 'loss':
        validate_loss(model, tokenizer, rows, device)
        return
    model.eval()

    # 현재 단계에서는 추론만 검증한다. 가중치는 업데이트하지 않는다.
    with torch.inference_mode():
        logits, inputs = forward_pairs(model, tokenizer, rows, device)
        if logits.shape != (len(rows),) or not torch.isfinite(logits).all().item():
            raise ValueError('Invalid logits')
        scores = logits.cpu().tolist()
        sigmoid_scores = torch.sigmoid(logits.float()).cpu().tolist()

    print('[CrossEncoder Model Validation]')
    print('Model:', MODEL_PATH.name)
    print('Device:', device)
    print('Parameters:', f'{sum(p.numel() for p in model.parameters()):,}')
    print('Max Length:', MAX_LENGTH)
    print('Input Shape:', tuple(inputs['input_ids'].shape))
    print('Logits Shape:', tuple(logits.shape))
    print('Query:', rows[0]['query'])
    for row, logit, score in zip(rows, scores, sigmoid_scores):
        print(f"{row['pair_type']:>8} | Label: {row['label']} | Logit: {logit:.4f} | Sigmoid: {score:.4f}")
    print('Forward Pass: OK')


if __name__ == '__main__':
    main()
