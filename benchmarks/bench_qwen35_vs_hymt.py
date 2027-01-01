import json
import statistics
import subprocess
import time
from pathlib import Path

import httpx

BASE = Path("/home/jkang/livetranslate")
LLAMA_SERVER = BASE / "bin/llama-cpp/llama-server"
HYMT_GGUF = BASE / "models/hy-mt1.5-1.8b-gguf/HY-MT1.5-1.8B-Q4_K_M.gguf"
QWEN_GGUF = BASE / "models/qwen3.5-2b-gguf/Qwen3.5-2B-Q4_K_M.gguf"

SENTENCES = [
    ("FR 口语", "C'est pas vrai ! Tu te fous de moi ou quoi ?"),
    ("FR 习语", "Franchement, j'en ai ras-le-bol de cette histoire, on laisse tomber."),
    ("FR 寒暄", "Ça fait un bail qu'on ne s'est pas vus, qu'est-ce que tu deviens ?"),
    ("FR 悬疑", "Inspecteur, les analyses ADN viennent de tomber : ce n'est pas lui le coupable."),
    ("FR 新闻", "Le gouvernement a annoncé aujourd'hui de nouvelles mesures pour lutter contre l'inflation et soutenir le pouvoir d'achat des ménages."),
    ("FR 财经", "En dépit des tensions économiques mondiales, la Banque centrale européenne a choisi de maintenir ses taux directeurs inchangés."),
    ("EN 电影1", "We need to unify the districts against the Capitol. But if we don't, if we let it dissipate,"),
    ("EN 电影2", "we could be waiting another seventy-five years. It's up to every one in District 13."),
    ("EN 电影3", "I see what the Capitol did to District 12. Pure destruction."),
    ("EN 电影4", "We have to have a lightning rod. They'll follow her. She's the face of the revolution."),
    ("EN 电影5", "I can't believe you're going through with this."),
    ("EN 电影6", "Sure you don't want me to go with you? Yeah, I'm sure."),
]


def get_pid_rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def bench_model(name: str, gguf: Path, port: int, extra_args: list[str], extra_payload: dict) -> dict:
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(gguf),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", "2", "-tb", "2", "-c", "2048",
        "--no-warmup", "--log-disable",
        *extra_args,
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(150):
            if proc.poll() is not None:
                raise RuntimeError(f"{name} llama-server exited with code {proc.returncode}")
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.2)
        else:
            raise TimeoutError(f"{name} timed out")
        load_s = time.perf_counter() - t0

        def run_one(client: httpx.Client, src: str) -> tuple[str, float, float]:
            prompt = f"将以下文本翻译为简体中文，只输出翻译结果，不要解释：\n\n{src}"
            payload = {
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "top_k": 20,
                "top_p": 0.6,
                "repeat_penalty": 1.05,
                "max_tokens": 180,
                "stream": True,
                "cache_prompt": True,
                **extra_payload,
            }
            ts = time.perf_counter()
            ttft = None
            chunks = []
            with client.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    body = line[6:]
                    if body == "[DONE]":
                        break
                    d = json.loads(body)
                    delta = d["choices"][0].get("delta", {}).get("content")
                    if delta:
                        if ttft is None:
                            ttft = (time.perf_counter() - ts) * 1000.0
                        chunks.append(delta)
            total = (time.perf_counter() - ts) * 1000.0
            return "".join(chunks).strip(), (ttft or total), total

        with httpx.Client(timeout=60.0) as client:
            # Warmup KV prefix cache
            _ = run_one(client, "Bonjour tout le monde.")
            outs, ttfts, totals = [], [], []
            for _, src in SENTENCES:
                zh, ttft, total = run_one(client, src)
                outs.append(zh)
                ttfts.append(ttft)
                totals.append(total)
            rss = get_pid_rss_mb(proc.pid)

        return {
            "name": name,
            "load_s": load_s,
            "rss_mb": rss,
            "outs": outs,
            "ttfts": ttfts,
            "totals": totals,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    r_hy = bench_model("HY-MT1.5-1.8B Q4_K_M", HYMT_GGUF, 18092, [], {})
    r_qw = bench_model(
        "Qwen3.5-2B Q4_K_M (Apache 2.0)",
        QWEN_GGUF,
        18093,
        ["--reasoning-budget", "0"],
        {"chat_template_kwargs": {"enable_thinking": False}},
    )

    print("\n================ 性能汇总 (2 threads, stream + cache_prompt) ================")
    for r in (r_hy, r_qw):
        print(
            f"  {r['name']:32s} | load={r['load_s']:.2f}s | RSS={r['rss_mb']:.0f}MB | "
            f"TTFT mean={statistics.mean(r['ttfts']):.0f}ms | "
            f"Total mean={statistics.mean(r['totals']):.0f}ms (max={max(r['totals']):.0f}ms)"
        )

    print("\n================ 逐句翻译质量对比 ================")
    for i, (tag, src) in enumerate(SENTENCES):
        print(f"\n#{i+1} [{tag}] {src}")
        print(f"  HY-MT   (TTFT {r_hy['ttfts'][i]:4.0f}ms / {r_hy['totals'][i]:4.0f}ms): {r_hy['outs'][i]}")
        print(f"  Qwen3.5 (TTFT {r_qw['ttfts'][i]:4.0f}ms / {r_qw['totals'][i]:4.0f}ms): {r_qw['outs'][i]}")


if __name__ == "__main__":
    main()
