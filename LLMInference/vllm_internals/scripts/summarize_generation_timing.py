"""Controller 생성 계측 JSONL을 요청 및 생성 필드별로 집계한다."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def distribution(values):
    """선형 보간 백분위수와 산술평균을 계산한다."""
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    def quantile(p):
        pos = (len(values) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        return values[lo] + (values[hi] - values[lo]) * (pos - lo)
    return {"n": len(values), "mean": statistics.mean(values),
            "p50": quantile(.5), "p95": quantile(.95)}


def summarize(rows):
    """유효한 호출만 지연 통계에 반영한다. 단일 출력 토큰의 TPOT는 제외한다."""
    valid = [r for r in rows if r["valid"]]
    return {"calls": len(rows), "valid_calls": len(valid),
            "invalid_calls": len(rows) - len(valid),
            "single_token_calls": sum(r["output_tokens"] == 1 for r in valid),
            "input_tokens": distribution([r["input_tokens"] for r in valid]),
            "output_tokens": distribution([r["output_tokens"] for r in valid]),
            **{key: distribution([r[key] for r in valid]) for key in (
                "ttft_ms", "tpot_ms_per_token", "generation_tokens_per_s", "generate_ms")}}


def analyze(rows, skip_requests=0):
    """내부 추적 ID 순서대로 워밍업 요청을 제외한다."""
    groups = defaultdict(list)
    for row in rows:
        if not row.get("trace_id") or row.get("controller_step") is None:
            raise ValueError("요청 식별자가 없는 계측 데이터")
        groups[row["trace_id"]].append(row)
    keys = list(groups)
    if not 0 <= skip_requests < len(keys):
        raise ValueError("집계할 요청이 없습니다.")
    kept = {key: groups[key] for key in keys[skip_requests:]}
    selected = [r for group in kept.values() for r in group]
    fields = defaultdict(list)
    for r in selected:
        fields[r["field"]].append(r)
    return {"observed_requests": len(keys), "skipped_requests": skip_requests,
            "analyzed_requests": len(kept), "overall": summarize(selected),
            "by_field": {k: summarize(v) for k, v in sorted(fields.items())},
            "by_request": [{"trace_id": key,
                "controller_steps": len({r["controller_step"] for r in group}),
                "calls": len(group), "invalid_calls": sum(not r["valid"] for r in group),
                "sum_generate_ms": sum(r["generate_ms"] for r in group if r["generate_ms"] is not None)}
                for key, group in kept.items()],
            "scope": "Controller generate() 호출만 포함. EOS 포함. 검증 모델, 검색, 토크나이징 및 서비스 전체 지연은 별도."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--skip-requests", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = analyze(rows, args.skip_requests)
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
