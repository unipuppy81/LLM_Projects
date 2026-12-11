"""단일 스트리밍 요청의 토큰 수신 시각과 서빙 지연 시간을 측정한다."""
import json
import time
import urllib.request


def main():
    # 기존 오프라인 추론과 동일한 생성 조건을 사용한다.
    payload = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "prompt": "The capital of South Korea is",
        "max_tokens": 128,
        "temperature": 0,
        "repetition_penalty": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
    }
    request = urllib.request.Request(
        "http://127.0.0.1:8000/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    records = []
    end = None
    finish_reason = None

    # HTTP 요청 직전과 각 SSE 데이터 줄을 읽은 시각을 기록한다.
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=60) as response:
        for raw_line in response:
            now = time.perf_counter()
            line = raw_line.decode("utf-8").strip()
            if line == "data: [DONE]":
                end = now
                break
            if not line.startswith("data: "):
                continue
            data = json.loads(line[6:])
            for choice in data["choices"]:
                for token_id in choice.get("token_ids") or []:
                    records.append((token_id, now))
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]

    # 불완전한 응답을 정상 측정 결과로 처리하지 않는다.
    if end is None or len(records) != payload["max_tokens"] or finish_reason != "length":
        raise RuntimeError("스트리밍 응답이 올바르지 않습니다.")

    # 측정 중 출력으로 인한 지연을 피하기 위해 종료 후 결과를 출력한다.
    for i, (token_id, timestamp) in enumerate(records, 1):
        elapsed = (timestamp - start) * 1000
        print(f"Token {i}: ID={token_id}, Elapsed={elapsed:.3f} ms")

    ttft = (records[0][1] - start) * 1000
    tpot = (records[-1][1] - records[0][1]) * 1000 / (len(records) - 1)
    latency = (end - start) * 1000
    print(f"\nTTFT       : {ttft:.3f} ms")
    print(f"TPOT       : {tpot:.3f} ms/token")
    if tpot > 0:
        print(f"Decode     : {1000 / tpot:.2f} tokens/s")
    else:
        print("Decode     : N/A (토큰 수신 시각 구분 불가)")
    print(f"E2E Latency: {latency:.3f} ms")
    print(f"Throughput : {len(records) * 1000 / latency:.2f} tokens/s")


if __name__ == "__main__":
    main()
