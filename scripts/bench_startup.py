"""Benchmark cold startup time (<30s gate) and compare MPS vs CPU local model speed."""
from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def bench_models() -> None:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    for dev in ("cpu", "mps"):
        if dev == "mps" and not torch.backends.mps.is_available():
            continue
        t0 = time.perf_counter()
        emb = SentenceTransformer("BAAI/bge-small-en-v1.5", device=dev, local_files_only=True)
        ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=dev, local_files_only=True)
        t_load = time.perf_counter() - t0
        t1 = time.perf_counter()
        _ = emb.encode(["query test"] * 16, normalize_embeddings=True, show_progress_bar=False)
        _ = ce.predict([["query", "passage text about measurements and latency"]] * 30, show_progress_bar=False)
        t_inf = time.perf_counter() - t1
        print(f"device={dev:3s} | load={t_load:.2f}s | infer(16 emb + 30 ce)={t_inf*1000:.0f}ms")


def bench_server_listen(port: int = 18787) -> float:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "server.py"), "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        while time.perf_counter() - t0 < 30.0:
            if proc.poll() is not None:
                err = (proc.stderr.read() if proc.stderr else b"").decode(errors="replace")
                raise RuntimeError(f"Server exited early: {err[-400:]}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    elapsed = time.perf_counter() - t0
                    print(f"server.py listening on 127.0.0.1:{port} in {elapsed:.2f}s (limit: 30.0s)")
                    return elapsed
            except OSError:
                time.sleep(0.15)
        raise TimeoutError("server.py did not listen within 30s")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    bench_models()
    bench_server_listen()
