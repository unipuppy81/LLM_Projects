# Inference Optimization

llama.cpp와 vLLM에서 Attention 및 토큰 생성 최적화의 실제 효과를 비교한 GPU 실험이다. 동일한 Qwen2.5-1.5B-Instruct 모델을 중심으로 FlashAttention, Prefix Caching, Speculative Decoding을 각각 독립 비교한다.

## 실험 목적 및 구현 원리

| 기술 | 구현 원리 | 측정 지표 |
|---|---|---|
| FlashAttention | 타일 단위 QKᵀ·online softmax·PV 연산으로 중간 Attention 행렬의 GPU 메모리 접근 감소 | Prefill/Decode 처리량, VRAM, CUDA Kernel |
| Prefix Caching | 동일한 접두사의 KV 블록을 해시 기반으로 재사용하여 중복 Prefill 제거 | TTFT, 캐시 조회·적중 토큰, E2E |
| Speculative Decoding | 작은 Draft 모델의 후보 토큰을 Target 모델에서 배치 검증하고 승인된 토큰을 사용 | 생성 처리량, E2E, 승인율, 토큰 배열 일치 |

FlashAttention은 KV Cache 자체의 압축이 아니며, Prefix Caching은 KV Cache의 재사용이다. Speculative Decoding은 Target 모델의 순차 호출 횟수를 줄이는 생성 최적화다.

## 핵심 실측 결과

| 실험 | 비교 기준 | 결과 |
|---|---|---|
| FlashAttention Prefill | 16,384 입력 토큰, OFF → ON | 3,542.05 → 6,754.27 tok/s (+90.69%) |
| FlashAttention Decode | 초기 KV depth 16,384, 128 토큰 생성 | 83.58 → 89.67 tok/s (+7.29%) |
| Prefix Caching | 2,048 토큰 공통 Prefix, 두 번째 요청 TTFT 중앙값 | 212.77 → 44.34 ms (4.80배) |
| Speculative Decoding | Draft 최대 16, 실제 반환 토큰 기준 평균 | 122.50 → 154.97 tok/s (+26.50%) |

Speculative Decoding에서 45개 Draft 요청 중 30개는 기준 출력보다 마지막 2개 토큰이 짧았다. 공통 구간은 모두 동일했지만 전체 출력의 무손실성은 입증되지 않았다.

## 문서 및 데이터

- [ENVIRONMENT.md](ENVIRONMENT.md): 환경, 모델, 실행 설정, 측정 방법
- [RESULTS.md](RESULTS.md): 비교표, 그래프, 결과 해석 및 측정 한계
- `scripts/`: 실험 실행 코드, 결과 집계 및 그래프 생성 코드, 소스 변경 내용
- `results/`: 채택된 실험 원본, 집계 CSV, 그래프

`python scripts/analyze_results.py`로 원본에서 비교 데이터와 그래프를 다시 생성할 수 있다. 분석에는 Python과 matplotlib가 필요하며 GPU는 필요하지 않다.
