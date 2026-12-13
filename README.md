# LLM Projects

LLM 모델 직접 구현, AI 서비스 개발, 검색·랭킹 시스템 및 추론 성능 최적화 프로젝트.

## 1. [MiniGPT](MiniGPT/README.md)

- LLM 아키텍처 이해 및 구현
- PyTorch 기반 Decoder-only Transformer구현
- 모델 학습·평가·추론 파이프라인 구현

## 2. [IBMTechSupport](IBMTechSupport/README.md)

IBM 기술 문서 기반 질의응답 서비스 개발.

- End-to-End 시스템 설계
- RAG 및 모델 품질 개선
- [검색·랭킹 모델 학습 및 최적화](IBMTechSupport/SearchRanking/README.md)
- Agent 및 Harness 구현
- GPU 서빙 및 Docker 배포

## 3. [LLMInference](LLMInference/README.md)

LLM 추론 엔진 내부 구조 분석 및 GPU 성능 최적화. 총 13개 실험으로 구성.

- [모델 양자화](LLMInference/ModelQuantization/README.md)
- [vLLM 내부 실행 구조 분석](LLMInference/vllm_internals/README.md)
- [Triton Kernel Fusion](LLMInference/triton-kernel-fusion/README.md)
- [CUDA Graph 실행 최적화](LLMInference/cuda-graph-optimization/README.md)
- [추론 엔진 성능 비교](LLMInference/engine-comparison/README.md)