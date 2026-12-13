# 실험 환경

## 하드웨어 및 시스템

| 항목 | 환경 |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti, 단일 GPU |
| VRAM | 12,288 MiB |
| Compute Capability | 8.6 (Ampere) |
| GPU 전력 제한 | 200 W |
| 플랫폼 | WSL2, x86_64, glibc 2.35 |
| Linux 커널 | 6.18.58.1-microsoft-standard-WSL2 |
| Windows GPU 드라이버 | 610.88 |
| WSL NVIDIA-SMI | 610.57.01 |
| CUDA 드라이버 UMD | 13.3 |
| PyTorch CUDA 런타임 | 12.8 |
| Python | 3.10.12 |
| Nsight Systems | 2025.6.3.541-256337736014v0 |

## 소프트웨어

| 항목 | vLLM 공용 환경 | SGLang 전용 환경 |
|---|---|---|
| 엔진 | 0.10.2 | 0.5.2 |
| PyTorch | 2.8.0+cu128 | 2.8.0+cu128 |
| Transformers | 4.57.3 | 4.56.1 |
| Triton | 3.4.0 | 3.4.0 |
| sgl-kernel | — | 0.3.9.post2 |
| FlashInfer | — | 0.3.1 (attention은 Triton 사용) |

## 모델 및 서버 설정

| 항목 | 설정 |
|---|---|
| Model | Qwen/Qwen2.5-1.5B-Instruct |
| 저장 정밀도 | BF16 |
| 실행 정밀도 | FP16 |
| Quantization | None |
| Server Context Length | 4,352 |

| 설정 | vLLM | SGLang |
|---|---|---|
| Graph OFF | `cudagraph_mode=NONE` | `--disable-cuda-graph` |
| Graph ON | `cudagraph_mode=PIECEWISE` | disable 옵션 제거 |
| 컴파일 | level 3 (ON/OFF 동일) | torch.compile 비활성 |
| Capture batch sizes | 1,2,4,8,16,32 | 1,2,4,8,16,24,32 |
| 메모리 예산 | `--gpu-memory-utilization 0.75` | `--mem-fraction-static 0.65` |
| 최대 동시 요청 | 32 | 32 |
| Prefix Cache | OFF | OFF (Radix Cache 비활성) |
| Attention backend | FlashAttention | Triton |
| Sampling | temperature=0 | PyTorch, seed 42, temperature=0 |

## 벤치마크 설정

| 항목 | 값 |
|---|---|
| 입력 / 출력 | 512 / 128 tokens |
| 동시 요청 | 1, 2, 4, 8, 16, 32 |
| 워밍업 / 본 측정 | 조건별 1 / 5회 |
| EOS | `ignore_eos=True` |
| GPU 메모리 표본 간격 | 약 0.5초 |

## 프로파일러 설정

- `--trace=cuda,nvtx --cuda-graph-trace=node`
- 수집 시작: `--sample=none --cpuctxsw=none` (CPU 샘플링 및 context-switch trace 비활성)
- 워밍업 이후 C1 요청 1회 수집
- 실행 명령: [프로파일 폴더](results/cuda_graph_profile_c1_4/)의 `commands.json`

## 실행 및 재현

`engine-comparison`에서 사용한 공용 `.venv`, SGLang 전용 `.venv-sglang`, 로컬 HF 모델 및 llama.cpp 경로를 사용한다. llama.cpp 경로는 공통 `load_assets()`의 경로 검사에 필요하다. 본 실험에서 llama.cpp 서버는 실행하지 않는다. 기존 결과와 분리된 경로에서 다음 명령을 실행한다.

```bash
python scripts/benchmark_cuda_graph.py --smoke
python scripts/benchmark_cuda_graph.py
python scripts/profile_cuda_graph.py
python analysis/analyze_cuda_graph.py
```

오프라인 분석에는 pandas와 matplotlib를 사용한다. [프로파일링 원본](results/cuda_graph_profile_c1_4/)의 `.nsys-rep`는 Nsight Systems GUI에서 CUDA API Summary, CUDA GPU Kernel Summary 및 NVTX 타임라인을 확인할 수 있다.

## 환경 자료

- [환경 인벤토리](results/environment.json), [GPU 기록](results/environment_reference/nvidia-smi.txt)
- [서버 상태 및 실행 명령](results/cuda_graph/status.json)
- [공용 freeze](constraints.txt), [SGLang freeze](results/environment_reference/sglang_setup/constraints.txt), [vLLM 버전 기록](results/environment_reference/server_check/vllm/version.txt), [SGLang CUDA 검증](results/environment_reference/sglang_setup/cuda_check.log)
- [모델 재현성 메타데이터](document_metadata.json)

[실험 개요](README.md) · [측정 결과](RESULTS.md)
