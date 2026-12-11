# llama.cpp — FP16·BF16 추론 성능 및 GPU 자원 분석 (200 W)

## 실험 목적

동일한 Qwen2.5-1.5B-Instruct 모델을 FP16 및 BF16 GGUF로 변환한 뒤, RTX 3080 Ti에서 200 W 전력 제한을 유지하면서 Prefill과 Decode의 처리량, VRAM 점유량, 전력 및 클럭 특성을 비교한다. 전력 제한이 전체 표본에서 200 W로 확인된 네 조건만 분석 대상으로 사용한다.

## 구현 원리

Transformer의 선형 연산을 \(Y=XW^T\)로 표현하면, 입력 토큰 수가 많을 때는 행렬·행렬 곱(GEMM), 단일 토큰 생성에서는 행렬·벡터 곱(GEMV)에 가까운 형태가 된다. Prefill은 여러 토큰에 대해 가중치를 재사용할 수 있으므로 일반적으로 산술 집약도가 높고, 단일 요청 Decode는 토큰마다 가중치를 읽는 비용의 영향을 크게 받는다. 이는 연산 구조에 따른 이론적 설명이며 본 실험에서 하드웨어 카운터로 직접 검증한 결과는 아니다.

FP16과 BF16은 모두 16비트 저장 형식이다. FP16은 가수부 10비트·지수부 5비트, BF16은 가수부 7비트·지수부 8비트를 사용한다(부호 비트 별도). 저장 정밀도와 실제 연산·누산 정밀도는 동일하지 않을 수 있다. 이번 실험에서는 두 모델 모두 FP16 KV Cache를 사용하여 가중치 저장 형식 이외의 설정 차이를 제한했다.

## 측정 방법

`llama-bench`에서 `pp512`(512개 입력 토큰), `tg128`(128개 토큰 생성)를 독립 실행한다. NVIDIA SMI의 GPU 전체 메모리·전력·활용률·클럭·온도를 100 ms 요청 간격으로 수집한다. 모델별 Prefill은 400회, Decode는 20회 반복한다. 측정 설정 및 실행 명령은 [ENVIRONMENT.md](ENVIRONMENT.md), 실측 데이터와 분석은 [RESULTS.md](RESULTS.md)를 참고한다.

## 주요 결과

| 항목 | FP16 | BF16 |
|---|---:|---:|
| Prefill 처리량 (tok/s) | 9,158.89 | 8,917.29 |
| Decode 처리량 (tok/s) | 121.43 | 122.28 |
| Prefill Idle 대비 Peak VRAM 증가량 (MiB) | 3,578 | 3,543 |
| Decode Idle 대비 Peak VRAM 증가량 (MiB) | 3,281 | 3,284 |
| Prefill 추정 에너지 효율 (tok/J) | 46.02 | 44.80 |
| Decode 추정 에너지 효율 (tok/J) | 0.611 | 0.615 |

총 957개 GPU 표본 모두 200 W 전력 제한을 기록했다. FP16의 Prefill 처리량이 더 높았으나 Decode 차이는 1% 미만이었다. VRAM 순증가량과 고부하 평균 전력도 유사했다. 에너지 효율은 처리량을 고부하 평균 전력으로 나눈 추정치이며, 실제 적분 에너지 기반 측정값은 아니다.

## 데이터 구성

- `results/telemetry/`: 200 W 측정의 원본 CSV 4개와 벤치마크 로그 4개.
- `results/summary_200w.csv`: 원본 데이터를 집계한 수치.
- `results/figures/`: 처리량, VRAM, 수집 순서별 전력 그래프.
- `scripts/analyze_telemetry.py`: 원본 CSV·로그 검증 및 집계 코드. Python 표준 라이브러리로 CSV를 재생성하며 matplotlib 설치 시 그래프도 생성한다.

```bash
python scripts/analyze_telemetry.py
```
