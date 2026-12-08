"""GPU 없이 Streamer 계측의 시간 계산과 유효성 검사를 검증한다."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from IBMTechSupport.scripts.agent.generation_timing import GenerationTiming, new_trace_id, ENV
from LLMInference.InferenceEngine.scripts.summarize_generation_timing import analyze


class Tensor:
    """테스트에 필요한 최소 Tensor 인터페이스를 제공한다."""
    def __init__(self, values, shape):
        self.values, self.shape, self.ndim = values, shape, len(shape)

    def reshape(self, _):
        return self

    def tolist(self):
        return self.values


class TimingTests(unittest.TestCase):
    def make(self, ids, shape=(1,), actual=None):
        timer = GenerationTiming("answer", 3, {"trace_id": "a", "controller_step": 1}, "unused.jsonl")
        clock = iter([0, 1_000_000] + [10_000_000 + i * 20_000_000 for i in range(len(ids))] + [100_000_000])
        with patch("IBMTechSupport.scripts.agent.generation_timing.time.perf_counter_ns", side_effect=lambda: next(clock)):
            timer.start()
            timer.put(Tensor([1, 2, 3], (1, 3)))
            for token in ids:
                timer.put(Tensor(token, shape))
            timer.end()
            timer.stop()
        return timer, timer.record(actual if actual is not None else [x for group in ids for x in group], 99)

    def test_timing_and_eos(self):
        _, row = self.make([[5], [6], [99]])
        self.assertTrue(row["valid"])
        self.assertEqual(row["ttft_ms"], 10)
        self.assertEqual(row["tpot_ms_per_token"], 20)
        self.assertEqual(row["generation_tokens_per_s"], 50)
        self.assertEqual(row["output_tokens"], 3)
        self.assertTrue(row["eos_generated"])

    def test_single_token(self):
        _, row = self.make([[99]])
        self.assertTrue(row["valid"])
        self.assertIsNone(row["tpot_ms_per_token"])

    def test_mismatch(self):
        _, row = self.make([[5], [99]], actual=[6, 99])
        self.assertFalse(row["valid"])
        self.assertIsNone(row["ttft_ms"])

    def test_multi_token_frame(self):
        _, row = self.make([[5, 99]], shape=(1, 2))
        self.assertFalse(row["valid"])
        self.assertEqual(row["multi_token_frames"], 1)

    def test_disabled(self):
        with patch.dict(os.environ, {ENV: ""}):
            self.assertIsNone(new_trace_id())
            self.assertIsNone(GenerationTiming.create("action", 3, {}))

    def test_jsonl(self):
        timer, row = self.make([[5], [99]])
        with tempfile.TemporaryDirectory() as directory:
            timer.path = Path(directory) / "log.jsonl"
            timer.save([5, 99], 99)
            self.assertEqual(json.loads(timer.path.read_text(encoding="utf-8")), row)

    def test_summary_excludes_warmup(self):
        _, row = self.make([[5], [99]])
        _, single = self.make([[99]])
        report = analyze([row, {**row, "trace_id": "b"}, {**single, "trace_id": "b"}], 1)
        self.assertEqual(report["analyzed_requests"], 1)
        self.assertEqual(report["overall"]["calls"], 2)
        self.assertEqual(report["overall"]["tpot_ms_per_token"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
