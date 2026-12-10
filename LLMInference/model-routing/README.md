# Model Routing

## 실험 목적

동일 Qwen2.5-Instruct 계열 1.5B·3B·7B AWQ 모델에서 범용 품질과 추론 비용을 측정하고, 입력 작업 유형·토큰 길이에 기반한 라우팅의 품질–지연시간 trade-off를 분석한다. 모델 학습은 수행하지 않았다.

## 구현 원리

- 동일 고정 표본 MMLU-Pro 및 HumanEval을 vLLM으로 평가한다. Calibration 38문항과 Test 90문항을 분리한다.
- Calibration 최고 점수 대비 10%p 이내인 가장 작은 모델을 선택한다. 작업 유형은 클라이언트가 명시하며 난이도 분류기는 아니다.
- 길이 기반 실험은 Calibration 입력 길이 중앙값으로 작업별 구간을 나누어 동일 규칙을 적용한다.
- Offline replay는 개별 엔진의 실제 요청 결과를 재조합한다. Live는 FastAPI HTTP Proxy가 SSE를 전달하며 1.5B와 7B를 같은 GPU에 상주시킨다.

## 결과 요약

MMLU-Pro Test 정확도 21.43% / 31.43% / 48.57%, HumanEval 35% / 65% / 75% (1.5B / 3B / 7B). 실제 HTTP Router는 7B 고정 대비 평균 E2E 45.86% 감소와 HumanEval 40%p 하락을 기록했다. 길이 기반 replay는 HumanEval 55%로 개선됐으나 7B 기준보다 낮다. 동시 요청 C4에서 Router 요청 처리량은 1.84배였다. 품질 유지 목표는 충족하지 못했다.

## 구성

- [ENVIRONMENT.md](ENVIRONMENT.md): 모델 revision, 설정, 평가 및 재현 명령
- [RESULTS.md](RESULTS.md): 원본 검산, 측정표, 그래프, 기술적 결론
- `scripts/`: 평가·Router·부하 측정 구현
- `configs/`, `data/`, `results/`: 실행 설정, 고정 표본, 문항별 원본 및 서버 로그
- `figures/`: 원본 JSON 기반 그래프

기존 ModelEvaluation 채점 스크립트를 참조한다. HumanEval 생성 코드는 Docker 내부에서만 평가한다.

## 공통 품질 기준선 연계

동일한 고정 Test 90문항으로 [InferenceEngine FP16](../InferenceEngine/RESULTS.md)과 [PEFT Base·Adapter](../peft-serving/RESULTS.md)의 품질을 평가했다. 공통 스크립트 `scripts/benchmark_common_quality.py`, 원본 `results/supplemental_quality/` 및 서버 로그를 함께 보존한다.
