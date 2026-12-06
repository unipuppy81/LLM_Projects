"""검증된 Triplet을 CrossEncoder Pointwise 학습 데이터로 변환한다."""

import json
from collections import Counter

from train_embedding import DATA, load_data, require, text_key

OUTPUT_PATH = DATA / 'train_reranker_pairs.jsonl'


def build_pairs(datasets):
    pairs = {}
    text_labels = {}

    for negative_type in ('hard', 'random'):
        for row in datasets[negative_type]:
            for prefix, label in (('positive', 1), ('negative', 0)):
                pair = {
                    'query_id': row['query_id'],
                    'query': row['anchor'],
                    'chunk_id': row[f'{prefix}_chunk_id'],
                    'document': row[prefix],
                    'label': label,
                    'pair_type': 'positive' if label == 1 else negative_type,
                }
                key = (pair['query_id'], pair['chunk_id'])
                normalized = (text_key(pair['query']), text_key(pair['document']))

                # 동일한 질문-청크에 서로 다른 레이블이 부여되면 중단한다.
                require(normalized not in text_labels or text_labels[normalized] == label,
                        f'Conflicting labels: {key}')
                text_labels[normalized] = label

                # 여러 Triplet에 반복된 Positive는 한 번만 저장한다.
                if key in pairs:
                    require(pairs[key] == pair, f'Conflicting pair: {key}')
                    continue
                pairs[key] = pair

    require(pairs, 'Empty reranker dataset')
    return list(pairs.values())


def main():
    # 기존 3단계의 원본 대조, 승인 상태, 분할 중복 검사를 재사용한다.
    datasets, _ = load_data()
    pairs = build_pairs(datasets)
    counts = Counter(row['pair_type'] for row in pairs)

    with OUTPUT_PATH.open('w', encoding='utf-8') as file:
        for row in pairs:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')

    print('\n[CrossEncoder Training Dataset]')
    print('Questions:', len({row['query_id'] for row in pairs}))
    print('Positive:', counts['positive'])
    print('Hard Negative:', counts['hard'])
    print('Random Negative:', counts['random'])
    print('Total Pairs:', len(pairs))
    print('Output:', OUTPUT_PATH)


if __name__ == '__main__':
    main()
