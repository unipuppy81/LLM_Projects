# Model Evaluation

## 1. Overview

Ollama를 이용해 소형 LLM을 구동하고, MMLU-Pro와 HumanEval을 통해 모델의 응답 품질을 정량적으로 평가한다. 모델에 종속되지 않는 Evaluation Pipeline을 구축하여 이후 모델 크기 및 양자화 비교에 재사용한다.

## 2. Objectives

- Ollama의 모델 구동 방식과 REST API 사용법을 이해한다.
- MMLU-Pro와 HumanEval의 데이터셋 구조, 프롬프트 구성, 채점 방식을 이해한다.
- 문항별 추론 및 채점을 자동화하고 Accuracy와 Pass@1을 계산한다.
- Qwen2.5-1.5B-Instruct FP16으로 평가 파이프라인을 검증하고 기준선(Baseline)을 확보한다.
- 동일한 양자화 형식에서 1.5B, 7B, 14B 모델의 평가 결과를 비교한다.

## 3. Benchmarks

| Benchmark | 평가 대상 | 평가 방법 | Metric |
|---|---|---|---|
| MMLU-Pro | 분야별 지식 및 추론 능력 | 객관식 응답에서 선택지를 추출하고 정답과 비교 | Accuracy |
| HumanEval | Python 함수 구현 능력 | 생성한 코드를 격리 환경에서 단위 테스트로 검증 | Pass@1 |

- **Accuracy** = 정답 문항 수 / 전체 평가 문항 수
- **Pass@1** = 문제당 코드 1개를 생성했을 때 모든 제공 테스트를 통과한 문제 수 / 전체 평가 문제 수

선지 추출 실패, 코드 문법 오류, 테스트 실패 및 코드 실행 시간 초과는 별도 유형으로 기록한다. API 호출 실패나 채점 인프라 오류는 모델 오답과 구분하며, 미완료 실행을 정상 평가 결과로 보고하지 않는다.

## 4. Evaluation Pipeline

```mermaid
flowchart TD
    A[MMLU-Pro] --> C[Dataset Loader]
    B[HumanEval] --> C
    C --> D[Fixed Sample]
    D --> E[Prompt Builder]
    E --> F[Ollama API]
    F --> G[Response Parser]
    G --> H[MMLU-Pro Answer Scorer]
    G --> I[HumanEval Isolated Test Runner]
    H --> J[Result Logger]
    I --> J
    J --> K[Metrics and Analysis]
```

동일 평가 스크립트에 모델 태그를 인자로 전달한다. 평가 문항, 프롬프트, 생성 설정, 채점 규칙을 고정하여 모델별 결과를 비교한다.

## 5. Experiment Design

| Experiment | Model | Precision | Purpose |
|---|---|---|---|
| Baseline | Qwen2.5 1.5B Instruct | FP16 | 파이프라인 구현 및 기준선 확보 |
| Size comparison | Qwen2.5 1.5B Instruct | Q4_K_M | 모델 크기 비교 기준 |
| Size comparison | Qwen2.5 7B Instruct | Q4_K_M | 모델 크기별 품질 비교 |
| Size comparison | Qwen2.5 14B Instruct | Q4_K_M | 모델 크기별 품질 비교 |

모델 크기는 Q4_K_M으로 통일하여 비교했다. 정밀도별 비교는 [ModelQuantization](../ModelQuantization/README.md)에 정리했다. 14B는 CPU 오프로딩을 포함한다.

## 7. Directory Structure

```text
LLMInference/
└── ModelEvaluation/
    ├── README.md
    ├── ENVIRONMENT.md
    ├── RESULTS.md
    ├── figures/
    ├── scripts/
    │   ├── ollama_client.py
    │   ├── evaluate_mmlu_pro.py
    │   ├── evaluate_humaneval.py
    │   ├── compare_results.py
    │   └── evaluate.py
    └── results/
        ├── mmlu_pro/
        ├── humaneval/
        ├── comparison/
        └── integrated/
```

| Script | Responsibility |
|---|---|
| `ollama_client.py` | Ollama REST API 통신 |
| `evaluate_mmlu_pro.py` | 고정 표본, 선택지 추출 및 정확도 계산 |
| `evaluate_humaneval.py` | Python 코드 생성, Docker 격리 실행 및 Pass@1 계산 |
| `compare_results.py` | 기존 8개 전체 표본 실행의 검산, 조건 비교 및 실패 사례 수집 |
| `evaluate.py` | 기준 조건을 재사용하는 통합 실행, 메타데이터 기록 및 결과 검증 |

## 실행 및 재현

실행 명령과 상세 설정은 [ENVIRONMENT.md](ENVIRONMENT.md)를 참조한다.

## 9. Results and Artifacts

| Model / Precision | MMLU-Pro (70) | HumanEval (20) |
|---|---:|---:|
| 1.5B FP16 | 27.14% | 50% |
| 1.5B Q4_K_M | 12.86% | 40% |
| 7B Q4_K_M | 50% | 80% |
| 14B Q4_K_M | 60% | 80% |

![모델별 벤치마크 결과](figures/benchmark_scores.png)

7B Q4_K_M은 100% GPU 적재, 14B Q4_K_M은 36% CPU / 64% GPU 혼합 적재를 기록했다.

| Artifact | Content |
|---|---|
| [ENVIRONMENT.md](ENVIRONMENT.md) | 실험 환경 및 실행 조건 |
| [RESULTS.md](RESULTS.md) | 전체 표, 그래프 7종, 실패 원인 및 검증 결과 |
| `config.json` | 실행별 평가 설정 및 표본 ID |
| `sample.json` | 평가 문항 |
| `predictions.jsonl` | 원본 응답, 추출 결과 및 채점 기록 |
| `summary.json` | 벤치마크별 점수 및 오류 집계 |
| [VERIFICATION.md](results/comparison/20261203T151553_442998Z/VERIFICATION.md) | 기존 8개 평가 및 12쌍 조건 검증 |
| `comparison.json`, `failure_cases.json` | 검증 상세 및 실패 기록 |
| [INTEGRATED_RESULTS.md](results/integrated/20261203T152443_693891Z_qwen2.5_7b-instruct-q4_K_M/INTEGRATED_RESULTS.md) | 통합 Smoke Test 결과 |
| `manifest.json`, 벤치마크별 로그 | 통합 실행 메타데이터 및 출력 |

## 10. 평가 검증

- 저장 평가 결과 8/8, 모델별 비교 조건 12/12 일치.
- MMLU-Pro 추출 실패 9건, HumanEval 일반 실패 29건 및 timeout 1건 분석.
- 통합 Smoke Test: 7B Q4_K_M, MMLU-Pro 3/3, HumanEval 2/3.

## References

- [Ollama Qwen2.5](https://ollama.com/library/qwen2.5)
- [MMLU-Pro](https://github.com/TIGER-AI-Lab/MMLU-Pro)
- [HumanEval](https://github.com/openai/human-eval)
