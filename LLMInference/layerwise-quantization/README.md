# Layer-wise Quantization

## 실험 목적

Qwen2.5-1.5B-Instruct의 Decoder Block 중 특정 구간에 GPTQ INT4 양자화를 적용하여 레이어 위치에 따른 정확도 민감도, 모델 크기, GPU 메모리 및 추론 지연의 변화를 분석한다. 동일한 수의 블록을 양자화한 세 실험군과 BF16 기준 모델, 전체 Decoder 양자화 모델을 비교한다.

## 이론 및 구현 원리

Post-Training Quantization(PTQ)은 사전 학습된 모델의 가중치 또는 활성값을 낮은 정밀도로 표현하는 기법이다. 가중치 저장량을 줄일 수 있지만 양자화 오차와 실행 커널의 특성에 따라 정확도와 추론 속도가 달라진다.

| 알고리즘 | 대표 구성 | 핵심 원리 |
|---|---|---|
| GPTQ | W4A16 | Calibration 입력으로 얻은 활성값의 2차 통계를 활용하여 가중치 양자화에 따른 출력 재구성 오차를 줄인다. |
| AWQ | W4A16 | 활성값 분포를 이용한 채널별 스케일 조정으로 중요한 가중치의 양자화 오차를 완화한다. |
| SmoothQuant | W8A8 | 채널별 스케일 변환을 통해 활성값의 양자화 난도를 가중치 쪽으로 이동시킨다. |

실측에는 GPTQ만 사용했다. AWQ와 SmoothQuant는 이론적 비교 대상이며 실측 결과에 포함하지 않는다.

GPTQModel 4.2.5의 `QuantizeConfig.dynamic`에 음수 매칭 규칙(`-:`)을 지정해 양자화 대상이 아닌 Decoder Block의 Linear 모듈을 제외했다. 선택된 가중치는 INT4, 나머지 가중치와 부동소수점 활성값의 기본 정밀도는 BF16이다. 그룹 크기는 128이며 대칭 양자화와 activation ordering(`desc_act=True`)을 적용했다.

각 Decoder Block에는 Self-Attention의 `q_proj`, `k_proj`, `v_proj`, `o_proj`와 MLP의 `gate_proj`, `up_proj`, `down_proj`가 존재한다. 블록당 7개 Linear 모듈을 양자화하고, RMSNorm 및 Embedding/LM Head는 BF16으로 유지했다. Embedding과 LM Head는 동일 가중치를 공유하므로 독립적인 양자화 민감도 측정 범위에서 제외했다.

## 실험 구성

| 모델 | 양자화 대상 Decoder Block (0-based) | 블록 수 | INT4 Linear 모듈 수 |
|---|---|---:|---:|
| Baseline BF16 | 없음 | 0 | 0 |
| Early INT4 | 0–8 | 9 | 63 |
| Middle INT4 | 9–17 | 9 | 63 |
| Late INT4 | 19–27 | 9 | 63 |
| Full INT4 | 0–27 | 28 | 196 |

![Decoder Block별 BF16 및 INT4 적용 범위](images/layer_assignment.png)

*그림: 28개 Decoder Block의 양자화 범위. 선택된 블록 내 7개 Linear 모듈만 INT4로 변환한다.*

부분 양자화 실험은 블록 수를 9개로 통제하며 Layer 18은 모든 부분 양자화 구성에서 BF16으로 유지한다. Full은 전체 Decoder Linear 모듈을 의미하며 모든 모델 파라미터가 INT4라는 뜻은 아니다.

양자화 대상은 저장 후 재로딩한 모델에서 `qweight` 텐서의 존재 및 모듈 이름으로 검증했다. 양자화된 모듈의 클래스는 `MarlinQuantLinear`, 제외된 Linear 모듈의 가중치는 BF16임을 확인했다. Embedding/LM Head의 동일 메모리 주소도 검증했다.

## 측정 방법

| 구분 | 측정 방법 |
|---|---|
| 정확도 | 동일한 MMLU-Pro 70문항과 HumanEval 20문항을 모델별로 평가 (Greedy Decoding) |
| 생성 성능 | 고정된 4개 입력 × 3회, 출력 128토큰, 배치 1, 워밍업 제외 |
| TTFT | 로컬 생성 호출부터 첫 출력 토큰의 streamer 수신까지의 시간 |
| TPOT | 첫 토큰과 마지막 토큰의 수신 시각 차이를 출력 토큰 수−1로 나눈 값 |
| Decode 속도 | 요청별 `1000 / TPOT(ms)`의 중앙값 |
| GPU 메모리 | PyTorch 로딩 직후 할당 메모리 및 추론별 최대 할당 메모리 |
| 모델 크기 | GPTQModel 양자화 로그의 원본 및 양자화 모델 크기 |

HumanEval은 Docker 격리 환경에서 채점했다. 모델별 입력, 출력 한도, 토크나이저 및 디코딩 설정을 동일하게 유지했다. 구체적인 설정은 [ENVIRONMENT.md](ENVIRONMENT.md)에 기록한다.

## 주요 실측 결과

| 모델 | MMLU-Pro (%) | HumanEval pass@1 (%) | Decode (tok/s) | 최대 GPU 할당 (MiB) |
|---|---:|---:|---:|---:|
| Baseline BF16 | 24.29 | 50.00 | 55.40 | 3,048.75 |
| Early INT4 | 20.00 | 35.00 | 53.23 | 2,459.71 |
| Middle INT4 | 24.29 | 25.00 | 53.16 | 2,469.02 |
| Late INT4 | 25.71 | 35.00 | 52.54 | 2,479.24 |
| Full INT4 | 10.00 | 20.00 | 52.85 | 1,232.81 |

전체 Decoder 양자화에서 모델 크기는 62.76%, 최대 GPU 할당 메모리는 59.56% 감소했다. 반면 단일 요청 추론에서 모든 양자화 모델의 Decode 속도는 BF16보다 낮았다. 부분 양자화의 정확도 변화는 평가 작업에 따라 달랐다. MMLU-Pro에서는 Early, HumanEval에서는 Middle 구간의 점수 감소가 부분 양자화 구성 중 가장 컸다. 이는 고정 표본에서 관찰된 결과로 일반적인 레이어 민감도 순위를 확정하지 않는다.

상세 측정값, 그래프, 해석 및 실험 한계는 [RESULTS.md](RESULTS.md)에 기록한다.

## 실험 코드 및 실행 명령

| 파일 | 구현 내용 |
|---|---|
| [`scripts/inspect_model.py`](scripts/inspect_model.py) | 모델 구조 및 가중치 공유 확인 |
| [`scripts/test_partial_quantization.py`](scripts/test_partial_quantization.py) | Layer 0 양자화·재로딩·생성 검증 |
| [`scripts/prepare_calibration.py`](scripts/prepare_calibration.py) | 고정 calibration 입력 구성 |
| [`scripts/quantize_layerwise.py`](scripts/quantize_layerwise.py) | 레이어별 GPTQ 및 구조 검증 |
| [`scripts/benchmark_layerwise.py`](scripts/benchmark_layerwise.py) | Greedy 평가, Docker 채점, streamer 성능 측정, 정확도 결과 복구 |
| [`constraints.txt`](constraints.txt) | 핵심 라이브러리 버전 제약 |

실험 루트에서 실행하는 명령은 다음과 같다. 기존 고정 평가 데이터, 채점 모듈, Docker 이미지 및 모델 스냅샷이 필요하며 위치는 [ENVIRONMENT.md](ENVIRONMENT.md)에 기록한다. 결과와 모델이 이미 존재하는 경우 덮어쓰지 않는다.

```bash
python scripts/inspect_model.py
python scripts/test_partial_quantization.py
python scripts/prepare_calibration.py
set -o pipefail
for group in early middle late full; do
    python -u scripts/quantize_layerwise.py "$group" 2>&1 | tee "results/${group}_quantization.log" || break
done
for group in baseline early middle late full; do
    python -u scripts/benchmark_layerwise.py "$group" 2>&1 | tee "results/${group}_benchmark.log" || break
done
```

## 원본 결과 및 분석 코드

| 자료 | 내용 |
|---|---|
| [`results/calibration.json`](results/calibration.json) | 고정 calibration 입력 294개 |
| [Baseline](results/baseline_benchmark.json) · [Early](results/early_benchmark.json) · [Middle](results/middle_benchmark.json) · [Late](results/late_benchmark.json) · [Full](results/full_benchmark.json) | 모델별 원본 응답, 채점 결과, 요청별 지연 및 메모리 |
| [Early](results/early_quantization.log) · [Middle](results/middle_quantization.log) · [Late](results/late_quantization.log) · [Full](results/full_quantization.log) | GPTQ 모듈별 loss 및 양자화 로그 |
| [실측 집계 CSV](results/measured_summary.csv) · [JSON](results/measured_summary.json) | 전체 모델의 측정 지표 |
| [모듈별 loss CSV](results/module_loss.csv) | 네 양자화 구성의 모듈별 GPTQ loss 385건 |
| [문항 대응 비교 CSV](results/paired_accuracy.csv) | BF16 기준 문항별 정오 변화 |
| [`analysis/summarize_results.py`](analysis/summarize_results.py) | 원본 데이터 검증, 집계 및 추가 시각화 |

```bash
python analysis/summarize_results.py
```

원본 측정 파일은 수정하지 않는다. 전체 비교에는 최종 벤치마크 JSON 5개만 사용하며 smoke test 및 중단된 측정 파일은 제외한다.
