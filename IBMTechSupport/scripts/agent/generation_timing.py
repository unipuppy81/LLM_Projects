"""Controller 생성 호출의 토큰 단위 시간 계측. 환경 변수로 활성화한다."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from uuid import uuid4


ENV = "IBM_GENERATION_TIMING_FILE"


def new_trace_id():
    """계측이 활성화된 경우에만 요청별 내부 식별자를 생성한다."""
    return uuid4().hex if os.getenv(ENV) else None


class GenerationTiming:
    """텍스트 디코딩 없이 Streamer 콜백의 토큰 수신 시각을 기록한다."""

    def __init__(self, field, input_tokens, metadata, path):
        self.field = field
        self.input_tokens = int(input_tokens)
        self.metadata = metadata or {}
        self.path = Path(path)
        self.prompt_seen = False
        self.ended = False
        self.start_ns = None
        self.stop_ns = None
        self.tokens = []
        self.arrivals_ns = []
        self.issues = []
        self.multi_token_frames = 0

    @classmethod
    def create(cls, field, input_tokens, metadata):
        """환경 변수가 없으면 기존 생성 경로를 유지한다."""
        path = os.getenv(ENV)
        return cls(field, input_tokens, metadata, path) if path else None

    def start(self):
        self.start_ns = time.perf_counter_ns()

    def put(self, value):
        now = time.perf_counter_ns()
        # Transformers의 첫 콜백은 생성 토큰이 아니라 입력 프롬프트다.
        if not self.prompt_seen:
            self.prompt_seen = True
            if tuple(value.shape) != (1, self.input_tokens):
                self.issues.append("unexpected_prompt_shape")
            return
        # 현재 실험은 배치 크기 1, greedy decoding을 전제로 한다.
        if value.ndim not in (1, 2) or value.shape[0] != 1:
            self.issues.append("unexpected_token_shape")
            return
        ids = value.reshape(-1).tolist()
        if len(ids) != 1:
            self.multi_token_frames += 1
        self.tokens.extend(ids)
        self.arrivals_ns.extend([now] * len(ids))

    def end(self):
        self.ended = True

    def stop(self):
        self.stop_ns = time.perf_counter_ns()

    def record(self, actual_tokens, eos_id):
        """반환된 토큰 ID와 대조하고 유효한 계측값만 계산한다."""
        issues = list(self.issues)
        if not self.prompt_seen or not self.ended:
            issues.append("incomplete_stream")
        if self.tokens != list(actual_tokens):
            issues.append("token_ids_mismatch")
        if self.multi_token_frames:
            issues.append("multi_token_frame")
        if not self.arrivals_ns:
            issues.append("no_output_tokens")
        if self.start_ns is None or self.stop_ns is None:
            issues.append("missing_clock")
        times = []
        if self.start_ns is not None:
            times = [(t - self.start_ns) / 1e6 for t in self.arrivals_ns]
        if times and (times[0] < 0 or any(b < a for a, b in zip(times, times[1:]))):
            issues.append("invalid_clock_order")
        total = (self.stop_ns - self.start_ns) / 1e6 if self.start_ns is not None and self.stop_ns is not None else None
        if total is not None and (total < 0 or (times and times[-1] > total)):
            issues.append("invalid_duration")
        n = len(actual_tokens)
        valid = not issues
        tpot = (times[-1] - times[0]) / (n - 1) if valid and n > 1 else None
        if tpot is not None and tpot <= 0:
            issues.append("nonpositive_tpot")
            valid = False
            tpot = None
        return {
            "trace_id": self.metadata.get("trace_id"),
            "controller_step": self.metadata.get("controller_step"),
            "field": self.field, "worker_pid": os.getpid(),
            "input_tokens": self.input_tokens, "output_tokens": n,
            "eos_generated": bool(n and actual_tokens[-1] == eos_id),
            "token_ids_match": self.tokens == list(actual_tokens),
            "token_arrival_ms": times, "multi_token_frames": self.multi_token_frames,
            "valid": valid, "issues": issues,
            "ttft_ms": times[0] if valid else None,
            "tpot_ms_per_token": tpot,
            "generation_tokens_per_s": 1000 / tpot if tpot else None,
            "generate_ms": total,
        }

    def save(self, actual_tokens, eos_id):
        """생성 완료 후 JSONL로 저장하고 공개 SSE 응답은 변경하지 않는다."""
        row = self.record(actual_tokens, eos_id)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        except OSError as exc:
            print(f"생성 시간 로그 저장 실패: {exc}", file=sys.stderr, flush=True)
