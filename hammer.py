#!/usr/bin/env python3
"""
hammer.py — Zero-dependency HTTP load driver for the C-Payne CP-0551 TP4 Gen5 wedge repro.
Waits for vLLM on http://127.0.0.1:8000/v1/models and fires 8-way concurrent prefill+decode waves.
"""
import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request


def wait_ready(base_url: str, timeout_s: int = 600) -> str:
    t0 = time.time()
    print(f"Waiting for vLLM at {base_url}/v1/models ...", flush=True)
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode())
                    model_id = data["data"][0]["id"]
                    print(f"Server ready in {time.time() - t0:.1f}s -> model={model_id}", flush=True)
                    return model_id
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"Timed out waiting for {base_url}/v1/models after {timeout_s}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=120.0, help="0 = run forever until wedge")
    ap.add_argument("--max-tokens", type=int, default=200)
    args = ap.parse_args()

    model_id = wait_ready(args.url)
    prompt = "The quick brown fox jumps over the lazy dog. " * 100  # ~1.0k tokens (fits max-model-len 2048)

    def send_one(idx: int) -> dict:
        payload = {
            "model": model_id,
            "prompt": f"[{idx}] " + prompt,
            "max_tokens": args.max_tokens,
            "temperature": 0.7,
        }
        req = urllib.request.Request(
            f"{args.url}/v1/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())

    print(
        f"Sending {args.concurrency}-way concurrent waves "
        f"({'forever' if args.seconds <= 0 else f'for {args.seconds:.0f}s'})...",
        flush=True,
    )
    t0 = time.time()
    wave = 0
    while args.seconds <= 0 or (time.time() - t0) < args.seconds:
        wave += 1
        w0 = time.time()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [ex.submit(send_one, wave * 100 + k) for k in range(args.concurrency)]
                for f in futs:
                    f.result()
            print(f"  [{time.time() - t0:6.1f}s] Wave {wave:3d} OK ({time.time() - w0:.2f}s)", flush=True)
        except Exception as e:
            print(f"\n[WEDGE / ERROR] Wave {wave} failed at {time.time() - t0:.1f}s: {e}", file=sys.stderr, flush=True)
            return 1

    print(f"\nPASS: completed {wave} waves in {time.time() - t0:.1f}s with zero errors.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
