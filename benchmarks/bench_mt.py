import concurrent.futures
import os
import resource
import signal
import statistics
import subprocess
import time
from pathlib import Path

import ctranslate2
import httpx
import numpy as np
import sentencepiece as spm
import sherpa_onnx
import soundfile as sf

BASE = Path("/home/jkang/livetranslate")
NLLB_DIR = BASE / "models/nllb-200-distilled-600M-ct2-int8"
HYMT_GGUF = BASE / "models/hy-mt1.5-1.8b-gguf/HY-MT1.5-1.8B-Q4_K_M.gguf"
LLAMA_SERVER = BASE / "bin/llama-cpp/llama-server"
PARAKEET_DIR = BASE / "models/parakeet-tdt-0.6b-v3-int8"

TEST_SENTENCES = [
    ("口语情绪", "C'est pas vrai ! Tu te fous de moi ou quoi ?"),
    ("口语习语", "Franchement, j'en ai ras-le-bol de cette histoire, on laisse tomber."),
    ("新闻播报", "Bonsoir à toutes et à tous, voici les titres du journal de 20 heures."),
    ("新闻长句", "Le gouvernement a annoncé aujourd'hui de nouvelles mesures pour lutter contre l'inflation et soutenir le pouvoir d'achat des ménages."),
    ("日常口语", "Attends deux secondes, je crois que j'ai oublié mes clés dans la bagnole."),
    ("寒暄习语", "Ça fait un bail qu'on ne s'est pas vus, qu'est-ce que tu deviens ?"),
    ("日常条件", "S'il pleut demain, on annulera la randonnée et on ira plutôt au musée."),
    ("悬疑剧集", "Inspecteur, les analyses ADN viennent de tomber : ce n'est pas lui le coupable."),
    ("快节奏对话", "Vas-y, balance tout ! De toute façon, tout le monde est déjà au courant."),
    ("财经新闻", "En dépit des tensions économiques mondiales, la Banque centrale européenne a choisi de maintenir ses taux directeurs inchangés."),
]


def bench_nllb(intra_threads: int, beam_size: int) -> tuple[list[str], list[float]]:
    t0 = time.perf_counter()
    sp = spm.SentencePieceProcessor(model_file=str(NLLB_DIR / "sentencepiece.bpe.model"))
    translator = ctranslate2.Translator(
        str(NLLB_DIR),
        device="cpu",
        compute_type="int8",
        intra_threads=intra_threads,
        inter_threads=1,
    )
    load_s = time.perf_counter() - t0

    def translate_one(text: str) -> str:
        tokens = ["fra_Latn"] + sp.encode(text, out_type=str) + ["</s>"]
        res = translator.translate_batch(
            [tokens],
            target_prefix=[["zho_Hans"]],
            beam_size=beam_size,
            max_decoding_length=128,
        )
        out_tokens = res[0].hypotheses[0]
        if out_tokens and out_tokens[0] == "zho_Hans":
            out_tokens = out_tokens[1:]
        return sp.decode(out_tokens)

    # warmup
    _ = translate_one("Bonjour tout le monde.")

    outputs = []
    latencies = []
    for _, src in TEST_SENTENCES:
        ts = time.perf_counter()
        zh = translate_one(src)
        latencies.append((time.perf_counter() - ts) * 1000.0)
        outputs.append(zh)

    print(
        f"\n[NLLB-200-distilled-600M CT2 INT8 | threads={intra_threads}, beam={beam_size}] "
        f"load={load_s:.2f}s | mean={statistics.mean(latencies):.0f}ms | "
        f"median={statistics.median(latencies):.0f}ms | max={max(latencies):.0f}ms"
    )
    return outputs, latencies


def wait_llama_ready(port: int, timeout_s: float = 60.0) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.2)
    raise TimeoutError("llama-server did not become ready")


def start_llama_server(threads: int, port: int = 18081) -> tuple[subprocess.Popen, float]:
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(HYMT_GGUF),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", str(threads),
        "-tb", str(threads),
        "-c", "1024",
        "--no-warmup",
        "--log-disable",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        load_s = wait_llama_ready(port)
    except Exception:
        proc.kill()
        raise
    return proc, load_s


def get_pid_rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def translate_hymt(client: httpx.Client, port: int, src: str) -> tuple[str, float, float]:
    prompt = f"将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n{src}"
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 20,
        "top_p": 0.6,
        "repeat_penalty": 1.05,
        "max_tokens": 160,
        "stream": False,
    }
    ts = time.perf_counter()
    r = client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload, timeout=60.0)
    elapsed_ms = (time.perf_counter() - ts) * 1000.0
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0]["message"]["content"].strip()
    tps = data.get("timings", {}).get("predicted_per_second", 0.0)
    return text, elapsed_ms, tps


def bench_hymt(threads: int, port: int = 18081) -> tuple[list[str], list[float], float]:
    proc, load_s = start_llama_server(threads, port)
    try:
        with httpx.Client() as client:
            # warmup
            _ = translate_hymt(client, port, "Bonjour tout le monde.")
            outputs = []
            latencies = []
            tps_list = []
            for _, src in TEST_SENTENCES:
                zh, ms, tps = translate_hymt(client, port, src)
                outputs.append(zh)
                latencies.append(ms)
                if tps:
                    tps_list.append(tps)
            rss_mb = get_pid_rss_mb(proc.pid)
        avg_tps = statistics.mean(tps_list) if tps_list else 0.0
        print(
            f"\n[HY-MT1.5-1.8B Q4_K_M llama.cpp | threads={threads}] "
            f"load={load_s:.2f}s | RSS={rss_mb:.0f}MB | gen={avg_tps:.1f} tok/s | "
            f"mean={statistics.mean(latencies):.0f}ms | median={statistics.median(latencies):.0f}ms | max={max(latencies):.0f}ms"
        )
        return outputs, latencies, rss_mb
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def bench_concurrent() -> None:
    print("\n================ 并发压力测试: Parakeet v3 (2t) + MT (2t) 同时运行 ================")
    wav_path = PARAKEET_DIR / "test_wavs" / "fr.wav"
    samples, sr = sf.read(str(wav_path), dtype="float32")
    dur = len(samples) / sr
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(PARAKEET_DIR / "encoder.int8.onnx"),
        decoder=str(PARAKEET_DIR / "decoder.int8.onnx"),
        joiner=str(PARAKEET_DIR / "joiner.int8.onnx"),
        tokens=str(PARAKEET_DIR / "tokens.txt"),
        num_threads=2,
        provider="cpu",
        model_type="nemo_transducer",
        decoding_method="greedy_search",
    )
    # Warmup ASR
    st = rec.create_stream()
    st.accept_waveform(sr, samples)
    rec.decode_stream(st)

    def run_asr_loop(n: int) -> list[float]:
        lats = []
        for _ in range(n):
            t0 = time.perf_counter()
            s = rec.create_stream()
            s.accept_waveform(sr, samples)
            rec.decode_stream(s)
            lats.append((time.perf_counter() - t0) * 1000.0)
        return lats

    # 1) Concurrent with NLLB (2t)
    sp = spm.SentencePieceProcessor(model_file=str(NLLB_DIR / "sentencepiece.bpe.model"))
    translator = ctranslate2.Translator(
        str(NLLB_DIR), device="cpu", compute_type="int8", intra_threads=2, inter_threads=1
    )

    def run_nllb_loop() -> list[float]:
        lats = []
        for _, src in TEST_SENTENCES:
            t0 = time.perf_counter()
            toks = ["fra_Latn"] + sp.encode(src, out_type=str) + ["</s>"]
            translator.translate_batch([toks], target_prefix=[["zho_Hans"]], beam_size=1, max_decoding_length=128)
            lats.append((time.perf_counter() - t0) * 1000.0)
        return lats

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_asr = ex.submit(run_asr_loop, 5)
        f_mt = ex.submit(run_nllb_loop)
        asr_lats = f_asr.result()
        nllb_lats = f_mt.result()
    print(
        f"  [并发 ASR(2t) + NLLB(2t)] ASR(dur={dur:.1f}s) mean={statistics.mean(asr_lats):.0f}ms "
        f"(RTF={statistics.mean(asr_lats)/1000/dur:.3f}) | NLLB mean={statistics.mean(nllb_lats):.0f}ms"
    )

    # 2) Concurrent with HY-MT1.5-1.8B (2t)
    proc, _ = start_llama_server(threads=2, port=18082)
    try:
        with httpx.Client() as client:
            _ = translate_hymt(client, 18082, "Bonjour.")

            def run_hymt_loop() -> list[float]:
                lats = []
                for _, src in TEST_SENTENCES[:5]:
                    _, ms, _ = translate_hymt(client, 18082, src)
                    lats.append(ms)
                return lats

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_asr = ex.submit(run_asr_loop, 5)
                f_mt = ex.submit(run_hymt_loop)
                asr_lats2 = f_asr.result()
                hymt_lats = f_mt.result()
        print(
            f"  [并发 ASR(2t) + HY-MT1.8B(2t)] ASR(dur={dur:.1f}s) mean={statistics.mean(asr_lats2):.0f}ms "
            f"(RTF={statistics.mean(asr_lats2)/1000/dur:.3f}) | HY-MT mean={statistics.mean(hymt_lats):.0f}ms, max={max(hymt_lats):.0f}ms"
        )
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def main() -> None:
    nllb_2_b1, nllb_lat_2_b1 = bench_nllb(intra_threads=2, beam_size=1)
    nllb_4_b1, _ = bench_nllb(intra_threads=4, beam_size=1)
    nllb_2_b2, _ = bench_nllb(intra_threads=2, beam_size=2)
    nllb_4_b2, _ = bench_nllb(intra_threads=4, beam_size=2)

    hymt_2, hymt_lat_2, _ = bench_hymt(threads=2, port=18081)
    hymt_4, hymt_lat_4, _ = bench_hymt(threads=4, port=18081)

    print("\n================ 翻译质量逐句对比 ================")
    for i, (tag, src) in enumerate(TEST_SENTENCES):
        print(f"\n#{i+1} [{tag}] FR: {src}")
        print(f"   NLLB (b=1, {nllb_lat_2_b1[i]:4.0f}ms@2t): {nllb_2_b1[i]}")
        print(f"   NLLB (b=2):              {nllb_2_b2[i]}")
        print(f"   HY-MT ({hymt_lat_2[i]:4.0f}ms@2t / {hymt_lat_4[i]:4.0f}ms@4t): {hymt_4[i]}")

    bench_concurrent()


if __name__ == "__main__":
    main()
