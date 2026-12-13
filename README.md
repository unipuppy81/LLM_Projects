# LLM Projects

LLM 모델 직접 구현, 기술지원 질의응답 서비스 개발, 검색·랭킹 모델 학습 및 추론 성능 최적화 프로젝트.

## 1. MiniGPT

PyTorch 기반 GPT 모델을 직접 구현하고 언어 모델의 학습 및 추론 구조를 분석했다.

| 개발 분야 | 주요 내용 |
|---|---|
| 모델 아키텍처 | Decoder-only Transformer 직접 구현 |
| 모델 학습 | 문자 단위 언어 모델 학습 및 평가 |
| 모델 추론 | 자기회귀 방식의 텍스트 생성 구현 |

[상세 문서](MiniGPT/README.md)

## 2. IBMTechSupport

28,481개 IBM 기술 문서를 기반으로 기술지원 질의응답 서비스를 구축했다.

| 개발 분야 | 주요 내용 |
|---|---|
| 시스템 아키텍처 | 데이터 처리부터 답변 생성까지 전체 서비스 설계 |
| 모델 학습 | LoRA·QLoRA 기반 Fine-tuning 및 응답 품질 개선 |
| 검색 시스템 | Hybrid Retrieval 구축 및 검색 성능 최적화 |
| 랭킹 모델 | CrossEncoder, LambdaMART 학습 및 Feature Ablation |
| Agent / Harness | 도구 호출, 답변 검증 및 실행 제어 |
| 서빙 및 배포 | GPU 추론 서비스 구축 및 Docker 배포 |

[상세 문서](IBMTechSupport/README.md) · [검색·랭킹 실험](IBMTechSupport/SearchRanking/README.md)

## 3. LLMInference

LLM 추론 엔진의 내부 실행 구조를 분석하고 GPU 연산 및 메모리 최적화 효과를 검증했다.

| 주요 실험 | 분석 및 구현 내용 |
|---|---|
| 모델 양자화 | 모델 정밀도에 따른 품질·처리량·메모리 비교 |
| vLLM 내부 구조 | 스케줄링, 배치 처리 및 KV Cache 관리 분석 |
| Triton Kernel Fusion | 융합 커널 직접 구현 및 GPU 메모리 접근 최적화 |
| CUDA Graph | 커널 실행 오버헤드 분석 및 실행 최적화 |
| 추론 엔진 비교 | 동시 요청 처리, 처리량 및 응답 지연시간 비교 |

[전체 13개 실험 및 상세 문서](LLMInference/README.md)