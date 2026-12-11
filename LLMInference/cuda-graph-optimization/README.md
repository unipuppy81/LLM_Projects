# CUDA Graph 기반 LLM 추론 최적화

## 실험 목적

vLLM과 SGLang에서 CUDA Graph의 활성화 여부가 동일 모델의 추론 처리량, 응답 지연, GPU 메모리 및 CPU 작업 제출 구조에 미치는 영향을 측정한다. 엔진별 기본 성능을 비교하는 것이 아니라 각 엔진 내부에서 ON/OFF 조건을 비교한다.

CUDA Graph는 커널, 메모리 작업 및 의존 관계를 기록(Capture)하고 인스턴스화된 실행 그래프를 재사용(Replay)한다. 반복되는 Decode의 실행 구조를 재사용함으로써 호스트의 작업 제출 부담을 줄일 수 있다. Kernel Fusion과 달리 GPU 커널을 하나로 합치는 기술이 아니며 그래프 사용에 따른 추가 메모리와 실행 형태 제약이 존재한다.

## 실험 방법

- 동일 HF snapshot의 Qwen2.5-1.5B-Instruct, FP16, 단일 GPU, Prefix Cache OFF.
- 입력 512토큰, 출력 128토큰, 동시 요청 1/2/4/8/16/32, 조건당 워밍업 1회 및 본 측정 5회. 서버는 순차 실행하고 각 요청 묶음은 스레드 장벽으로 시작한다.
- 동일 프롬프트와 greedy 설정(temperature=0), `ignore_eos=True`로 출력 길이를 고정한다. 입력은 단일 토큰 영어 단어의 합성 시퀀스이며 원본 입력을 저장한다.
- vLLM 컴파일 수준 3 유지, CUDA Graph NONE/PIECEWISE 변경. SGLang은 Triton attention 및 PyTorch sampling backend 유지, CUDA Graph 활성화 여부만 변경한다.
- Nsight Systems는 각 설정에서 C=1, 동일 본 측정 입력으로 워밍업 이후 1회 요청을 별도 추적한다. 일반 성능 측정은 프로파일러 없이 수행한다.

## 구현 및 측정 지표

[benchmark_cuda_graph.py](scripts/benchmark_cuda_graph.py)는 기존 [benchmark_engines.py](scripts/benchmark_engines.py)의 HTTP 스트리밍 측정 및 서버 설정을 재사용한다. `output_consistency.csv`는 엔진 내부의 동일 입력 ON/OFF 텍스트를 비교한다. 정답형 품질 검증은 산술 질문 3개로 제한된다.

| 지표 | 정의 |
|---|---|
| First text | HTTP 요청 시작부터 첫 비어 있지 않은 SSE 텍스트까지; TTFT 대용 지표 |
| TPOT 추정 | (마지막 텍스트 수신 시간 − 첫 텍스트 수신 시간) / 127 |
| E2E latency | 요청 시작부터 SSE 처리 완료까지 |
| Aggregate throughput | 요청 묶음의 전체 출력 토큰 / 최초 요청 시작~최종 완료 경과 시간 |
| P50/P95 | 선형 보간 분위수; 처리량 P50은 5개 묶음 기준 |
| Peak sampled VRAM | 요청 구간 `nvidia-smi` 장치 전체 사용량 표본 최대값, 약 0.5초 간격 |
| CUDA API count | 기록된 API 호출 레코드 수; Runtime/Driver 중첩 가능 |
| GPU kernel count | 실제 추적된 GPU 커널 인스턴스 수 |
| Kernel sum | 각 GPU 커널 duration 합, 겹치는 실행 구간 중복 가능 |
| Kernel-free time | 첫 커널 시작~마지막 커널 종료 구간에서 모든 커널 실행 interval 합집합을 제외한 시간 |

[profile_cuda_graph.py](scripts/profile_cuda_graph.py)는 `nsys launch`로 서버를 실행하고 health check 및 워밍업 후 `nsys start`/`stop`으로 수집 범위를 제어한다. `nsys stats`로 API 및 커널 통계를 생성한다. 그래프 내부 노드 추적은 실행 부담을 추가하므로 프로파일링된 처리량을 일반 벤치마크 수치와 혼합하지 않는다.

## 실행 및 분석

원본 스크립트는 `engine-comparison`의 기존 환경과 모델 인벤토리를 사용한다. 공용 `.venv`, 프로젝트 내부 `.venv-sglang`, 로컬 HF 가중치와 기존 llama.cpp 경로를 요구한다(공통 `load_assets()`의 경로 검사 때문이며 llama.cpp 자체는 본 실험에서 실행하지 않는다). 이 패키지에는 가중치, 바이너리 및 가상환경이 포함되지 않는다. 실제 절대 경로는 환경 인벤토리와 metadata에 기록되어 있다.

```bash
python scripts/benchmark_cuda_graph.py --smoke
python scripts/benchmark_cuda_graph.py
python scripts/profile_cuda_graph.py
```

기존 결과 폴더가 있으면 실험 스크립트는 새 경로를 생성한다. 원본 분석은 GPU 없이 가능하다. 분석 코드의 의존성은 pandas와 matplotlib이며, 분석 경로는 첨부된 실제 성공 프로파일 폴더를 지정한다.

```bash
python analysis/analyze_cuda_graph.py
```

GUI 분석은 [프로파일링 원본](results/cuda_graph_profile_c1_4/)의 `.nsys-rep` 파일을 Nsight Systems GUI로 열어 CUDA API Summary, CUDA GPU Kernel Summary 및 NVTX/커널 타임라인을 비교한다. GUI 캡처 대신 원본 보고서와 원시 통계 로그를 근거로 보존한다. GUI와 CLI는 같은 프로파일 데이터의 분석 수단이다.

## 산출물

- [ENVIRONMENT.md](ENVIRONMENT.md): 실측 환경과 ON/OFF 설정.
- [RESULTS.md](RESULTS.md): 실측 결과, 프로파일 통계, 결과 해석과 한계.
- [본 측정](results/cuda_graph/), [스모크 측정](results/cuda_graph_smoke/), [프로파일링](results/cuda_graph_profile_c1_4/): 원본 요청, 응답, 로그, 보고서.
- [분석 코드](analysis/analyze_cuda_graph.py), [집계 데이터](analysis/derived/), [그래프](images/).
- [SHA256SUMS.txt](SHA256SUMS.txt): 패키지 파일 무결성 확인용 SHA-256.
