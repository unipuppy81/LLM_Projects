# CUDA Graph 기반 LLM 추론 최적화

## 실험 목적

vLLM과 SGLang의 CUDA Graph ON/OFF 조건에서 추론 처리량, 응답 지연, GPU 메모리 및 호스트 작업 제출 비용을 비교한다.

## 구현 원리

CUDA Graph는 커널, 메모리 작업 및 의존 관계를 기록(Capture)하고 인스턴스화한 실행 그래프를 재사용(Replay)한다. 반복되는 Decode 단계의 작업 제출 비용을 줄이는 방식이며, 개별 GPU 커널을 융합하는 Kernel Fusion과 구분된다. Capture에 필요한 메모리와 실행 형태 제약이 추가된다.

```mermaid
flowchart LR
    A[Decode] --> B{CUDA Graph}
    B -->|OFF| C[Individual kernel launch]
    B -->|ON| D[Graph replay]
    C --> E[GPU kernels]
    D --> E
```

## 실험 설계

- Qwen2.5-1.5B-Instruct, FP16, RTX 3080 Ti, Prefix Cache OFF.
- 입력 512토큰, 출력 128토큰, 동시 요청 1/2/4/8/16/32.
- 조건당 워밍업 1회, 본 측정 5회. 서버는 순차 실행하고 요청 묶음은 스레드 장벽으로 시작한다.
- 동일 합성 프롬프트, greedy sampling, `ignore_eos=True`를 사용한다.
- vLLM 컴파일 수준 3을 유지하며 Graph NONE/PIECEWISE를 변경한다. SGLang은 Triton attention 및 PyTorch sampling backend를 유지한다.
- 일반 벤치마크는 프로파일러 없이 실행한다. Nsight Systems는 각 조건에서 워밍업 후 C1 요청 1회를 별도로 추적한다.

## 구현 및 측정 방법

[benchmark_cuda_graph.py](scripts/benchmark_cuda_graph.py)는 [benchmark_engines.py](scripts/benchmark_engines.py)의 HTTP 스트리밍 측정과 서버 설정을 재사용한다. 동일 입력에 대한 ON/OFF 출력 텍스트를 비교하고 산술 질문 3개로 기본 동작을 검증한다.

| 지표 | 정의 |
|---|---|
| First text | HTTP 요청 시작부터 첫 비어 있지 않은 SSE 텍스트 수신까지; TTFT 대용 지표 |
| TPOT 추정 | (마지막 텍스트 수신 시간 − 첫 텍스트 수신 시간) / 127 |
| E2E latency | 요청 시작부터 SSE 처리 완료까지 |
| Aggregate throughput | 요청 묶음의 전체 출력 토큰 / 최초 요청 시작~최종 완료 경과 시간 |
| P50/P95 | 선형 보간 분위수; 처리량 P50은 5개 묶음 기준 |
| Peak sampled VRAM | 약 0.5초 간격으로 수집한 GPU 전체 사용량 표본의 최댓값 |
| CUDA API count | Runtime/Driver API 호출 레코드 수 |
| GPU kernel count | 추적된 GPU 커널 인스턴스 수 |
| Kernel sum | 개별 GPU 커널 duration의 합 |
| Kernel-free time | 첫 커널 시작~마지막 커널 종료 범위에서 커널 실행 interval 합집합을 제외한 시간 |

[profile_cuda_graph.py](scripts/profile_cuda_graph.py)는 `nsys launch`로 서버를 실행하고 health check 및 워밍업 후 `nsys start`/`stop`으로 수집 범위를 제어한다. `nsys stats`로 API 및 커널 통계를 생성하고 SQLite의 GPU 커널 interval을 병합해 미실행 시간을 계산한다.

## 주요 결과

| 지표 | Graph OFF | Graph ON | 변화 |
|---|---:|---:|---:|
| vLLM C1 처리량 (tok/s) | 90.46 | 129.07 | +42.68% |
| SGLang C1 처리량 (tok/s) | 77.72 | 134.49 | +73.05% |
| vLLM Decode 커널 미실행 시간 P50 (ms) | 7.153 | 1.360 | −80.99% |
| vLLM Decode 커널 사이 평균 간격 P50 (µs) | 17.567 | 2.727 | −84.48% |

Graph ON에서 개별 커널 실행 API 호출과 커널 미실행 시간이 감소했다. 단일 요청의 First text 지연 및 관측 Peak VRAM은 증가했으며, ON/OFF 출력 텍스트 630쌍 중 22쌍이 불일치했다.

![Decode 범위별 시간](images/decode_timeline.png)

## 상세 자료

- [실험 환경 및 재현 명령](ENVIRONMENT.md)
- [측정 결과 및 분석](RESULTS.md)
- [벤치마크 원본](results/cuda_graph/), [스모크 측정](results/cuda_graph_smoke/), [프로파일링](results/cuda_graph_profile_c1_4/)
- [분석 코드](analysis/analyze_cuda_graph.py), [집계 데이터](analysis/derived/), [그래프](images/)
- [원본 체크섬](SHA256SUMS.txt)
