"""모의 SSE 응답을 이용한 프로토콜 단위 테스트이며 GPU 성능 실험은 아니다."""
import json
import unittest
import httpx
from LLMInference.vllm_internals.scripts.benchmark_serving import model_request, ibm_request, summarize, distribution


def frame(data, event=None):
    return (f'event: {event}\n' if event else '') + 'data: ' + (data if isinstance(data, str) else json.dumps(data)) + '\n\n'


def client_for(body):
    return httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200,
        headers={'content-type': 'text/event-stream'}, content=body.encode())))


def clock():
    ticks = iter(i / 100 for i in range(1000))
    return lambda: next(ticks)


def model_body(ids=((11,), (22,), (33,)), usage=3, done=True):
    return ''.join(frame({'choices': [{'index': 0, 'text': '', 'token_ids': list(tokens)}]}) for tokens in ids) + frame({'choices': [{'index': 0, 'text': '', 'finish_reason': 'length', 'token_ids': []}]}) + frame({'choices': [], 'usage': {'prompt_tokens': 6, 'completion_tokens': usage}}) + (frame('[DONE]') if done else '')


def ibm_body(passed=True, reason='answered'):
    events = [('queued', {}), ('started', {}), ('verification_completed', {'passed': passed}), ('final', {'reason': reason, 'normal_termination': True})]
    return ''.join(frame({'request_id': 'x', 'seq': i, **data}, event) for i, (event, data) in enumerate(events, 1))


class Tests(unittest.TestCase):
    def model(self, **kw):
        with client_for(model_body(**kw)) as c:
            return model_request(c, 'http://test', 'test', 'prompt', 3, clock())

    def test_token_ids_even_without_text(self):
        r = self.model()
        self.assertTrue(r['ok'])
        self.assertAlmostEqual(r['ttft_ms'], 10)
        self.assertAlmostEqual(r['tpot_ms_per_token'], 10)
        self.assertAlmostEqual(r['generation_tokens_per_s'], 100)
        self.assertEqual(r['input_tokens'], 6)

    def test_multi_token_first_frame(self):
        r = self.model(ids=((11, 22), (33,)))
        self.assertTrue(r['ok'])
        self.assertIsNone(r['tpot_ms_per_token'])
        self.assertEqual(r['multi_token_frames'], 1)

    def test_usage_mismatch(self):
        self.assertFalse(self.model(usage=4)['ok'])

    def test_missing_done(self):
        self.assertFalse(self.model(done=False)['ok'])

    def test_verified(self):
        with client_for(ibm_body()) as c:
            r = ibm_request(c, 'http://test', 'question', clock())
        self.assertTrue(r['ok'])
        self.assertIsNone(r['model_ttft_ms'])
        self.assertLess(r['first_status_ms'], r['verification_passed_event_ms'])
        self.assertLess(r['verification_passed_event_ms'], r['verified_answer_ms'])

    def test_answer_without_verification(self):
        with client_for(ibm_body(False)) as c:
            self.assertFalse(ibm_request(c, 'http://test', 'q', clock())['ok'])

    def test_refusal(self):
        with client_for(ibm_body(False, 'model_refused')) as c:
            r = ibm_request(c, 'http://test', 'q', clock())
        self.assertTrue(r['ok'])
        self.assertIsNone(r['verified_answer_ms'])

    def test_throughput_errors_and_quantiles(self):
        good = self.model()
        s = summarize([good, {'ok': False}], 2, 'model')
        self.assertEqual(s['output_throughput_tokens_per_s'], 1.5)
        self.assertEqual(s['errors'], 1)
        self.assertEqual(distribution([0, 100])['p95'], 95)


if __name__ == '__main__':
    unittest.main()
