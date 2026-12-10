"""Find benchmark result folders and flatten them into one table.

A result folder is any directory holding both ``metrics.json`` and
``config.json`` (what client/main.py writes to --output_path).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

NS_TO_MS = 1e-6


def _get(d: Any, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def find_result_dirs(roots: list[Path]) -> list[Path]:
    found: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        for m in root.rglob("metrics.json"):
            if (m.parent / "config.json").exists():
                found.add(m.parent.resolve())
    return sorted(found)


def _faiss_params(faiss: dict) -> str:
    cfg = faiss.get("config") or {}
    return ", ".join(f"{k}={v}" for k, v in cfg.items()) or "-"


# ── resumed runs ────────────────────────────────────────────────────────────
# Since upstream #23, a resumed run keeps the first attempt in overall /
# hardware / faiss_metrics and every resume in *_resumes lists. These helpers
# merge all attempts: times are summed, peaks take the maximum, means are
# weighted by each attempt's duration.


def _parts(base, resumes) -> list[dict]:
    return [p for p in [base or {}] + list(resumes or []) if isinstance(p, dict)]


def _weighted_mean(values: list, weights: list):
    pairs = [(v, w) for v, w in zip(values, weights) if v is not None]
    if not pairs:
        return None
    total_w = sum(w or 0 for _, w in pairs)
    if total_w <= 0:
        return sum(v for v, _ in pairs) / len(pairs)
    return sum(v * (w or 0) for v, w in pairs) / total_w


def _max(values: list):
    vals = [v for v in values if v is not None]
    return max(vals) if vals else None


def _sum(values: list):
    vals = [v for v in values if v is not None]
    return sum(vals) if vals else None


def combined_task_metrics(m: dict) -> dict:
    """Overall time, hardware and FAISS build numbers over all attempts of a run."""
    overall = _parts(m.get("overall"), m.get("overall_resumes"))
    hardware = _parts(m.get("hardware"), m.get("hardware_resumes"))
    task = m.get("task") or {}
    faiss = _parts(task.get("faiss_metrics"), task.get("faiss_metrics_resumes"))
    times = [p.get("benchmarkTimeMs") for p in overall]
    # weight hardware means by the matching attempt's duration when the lists line up
    weights = times if len(times) == len(hardware) else [1] * len(hardware)
    return {
        "resumes": max(len(overall), len(hardware), len(faiss)) - 1,
        "benchmark_ms": _sum(times),
        "build_ms": _sum([p.get("buildTimeMs") for p in faiss]),
        "mem_before_mb": _get(hardware[0], "memory", "beforeMB") if hardware else None,
        "mem_peak_mb": _max([_get(p, "memory", "peakMB") for p in hardware]),
        "mem_mean_mb": _weighted_mean([_get(p, "memory", "meanMB") for p in hardware], weights),
        "power_mean_mw": _weighted_mean([_get(p, "power", "powerMw", "mean") for p in hardware], weights),
        "power_peak_mw": _max([_get(p, "power", "powerMw", "peak") for p in hardware]),
        "temp_mean_c": _weighted_mean([_get(p, "power", "temperatureC", "mean") for p in hardware], weights),
        "temp_peak_c": _max([_get(p, "power", "temperatureC", "peak") for p in hardware]),
        "faiss_parts": faiss,
    }


def flatten_task(run_dir: Path, cfg: dict, m: dict) -> dict:
    dt, rp = cfg.get("downstream_task", {}), cfg.get("rag_pipeline", {})
    emb, llm, faiss = rp.get("embedding", {}), rp.get("llm", {}), rp.get("faiss", {})
    gen = _get(m, "task", "generation_metrics", default={})
    acc = gen.get("accuracy", {}) or {}
    c = combined_task_metrics(m)
    retrieve_ns = _get(gen, "retrieve_top_k_docs_ns", "avg")
    return {
        # config
        "dataset": dt.get("name"),
        "questions": dt.get("limit"),
        "corpus": dt.get("corpus_limit"),
        "llm": llm.get("model_name"),
        "llm_dtype": llm.get("dtype"),
        "llm_backend": llm.get("backend"),
        "aug_method": llm.get("aug_method"),
        "max_tokens": llm.get("max_tokens"),
        "embedding": emb.get("model_name"),
        "emb_dtype": emb.get("dtype"),
        "emb_backend": emb.get("backend"),
        "chunker": _get(emb, "chunker", "method"),
        "chunk_size": _get(emb, "chunker", "size"),
        "index": faiss.get("method"),
        "metric": faiss.get("metric"),
        "top_k": faiss.get("top_k"),
        "index_params": _faiss_params(faiss),
        # accuracy
        "f1": acc.get("f1"),
        "exact_match": acc.get("exact_match"),
        "contains": acc.get("contains"),
        "rouge1": acc.get("rouge1"),
        "rougeL": acc.get("rougeL"),
        "bleu": acc.get("bleu"),
        # latency / throughput
        "ttft_avg_ms": _get(gen, "ttft_ms", "avg"),
        "ttft_p95_ms": _get(gen, "ttft_ms", "p95"),
        "decode_tok_s": _get(gen, "decoding_speed_toks_per_sec", "avg"),
        "tpot_avg_ms": _get(gen, "tpot_ms", "avg"),
        "query_embed_ms": _get(gen, "query_embeddings_ms", "avg"),
        "retrieve_ms": retrieve_ns * NS_TO_MS if retrieve_ns is not None else None,
        "index_build_s": c["build_ms"] / 1000 if c["build_ms"] is not None else None,
        "total_min": c["benchmark_ms"] / 60000 if c["benchmark_ms"] else None,
        # hardware (all attempts combined for resumed runs)
        "mem_peak_mb": c["mem_peak_mb"],
        "mem_mean_mb": c["mem_mean_mb"],
        "mem_before_mb": c["mem_before_mb"],
        "power_mean_mw": c["power_mean_mw"],
        "temp_peak_c": c["temp_peak_c"],
        "resumes": c["resumes"],
    }


def flatten_ann(run_dir: Path, cfg: dict, m: dict) -> dict:
    ds, faiss = cfg.get("ann_dataset", {}), cfg.get("faiss", {})
    dm = _get(m, "dataset", "metrics", default={}) or {}
    fm = _get(m, "dataset", "faiss_metrics", default={}) or {}
    hw = m.get("hardware", {}) or {}
    k = str(faiss.get("top_k"))
    lat = dm.get("latency", {}) or {}
    row = {
        "dataset": ds.get("name"),
        "vectors": ds.get("limit"),
        "index": faiss.get("method"),
        "metric": faiss.get("metric"),
        "top_k": faiss.get("top_k"),
        "batch_size": faiss.get("batch_size"),
        "index_params": _faiss_params(faiss),
        "recall": _get(dm, "recall@k", k),
        # added in upstream PR #20; missing (empty) for older runs
        "standard_recall": _get(dm, "standard_recall@k", k),
        "tie_aware_recall": _get(dm, "tie_aware_recall@k", k),
        "precision": _get(dm, "precision@k", k),
        "qps": dm.get("qps"),
        "latency_mean_ms": lat["mean_ns"] * NS_TO_MS if lat.get("mean_ns") is not None else None,
        "latency_p95_ms": lat["p95_ns"] * NS_TO_MS if lat.get("p95_ns") is not None else None,
        "build_ms": fm.get("buildTimeMs"),
        "train_ms": fm["trainingTimeNs"] * NS_TO_MS if fm.get("trainingTimeNs") is not None else None,
        "mem_peak_mb": _get(hw, "memory", "peakMB"),
        "mem_mean_mb": _get(hw, "memory", "meanMB"),
        "power_mean_mw": _get(hw, "power", "powerMw", "mean"),
    }
    # individual index hyperparameters as their own columns (nlist, nprobe, m, ...)
    for p, v in (faiss.get("config") or {}).items():
        row[p] = v
    return row


def load_runs(roots: list[Path], repo_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (task_runs, ann_runs). Index = run path relative to the repo."""
    task_rows, ann_rows = [], []
    for d in find_result_dirs(roots):
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        try:
            rel = str(d.relative_to(repo_root))
        except ValueError:
            rel = str(d)
        suite = str(Path(rel).parent).replace("\\", "/")
        suite = suite.removeprefix("benchmark/").removesuffix("/results") or suite
        base = {"run": d.name, "suite": suite, "path": str(d)}
        if "downstream_task" in cfg:
            task_rows.append(base | flatten_task(d, cfg, m))
        elif "ann_dataset" in cfg:
            ann_rows.append(base | flatten_ann(d, cfg, m))
    task = pd.DataFrame(task_rows)
    ann = pd.DataFrame(ann_rows)
    return task, ann


def load_generations(run_dir: Path) -> pd.DataFrame:
    """Per-question records from generation_metrics.jsonl (task runs only)."""
    rows = []
    for f in sorted(run_dir.glob("generation_metrics*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                mt = r.get("metrics") or {}
                rows.append({
                    "index": r.get("index"),
                    "question": r.get("question"),
                    "response": r.get("response"),
                    "context": r.get("context_text"),
                    "error": r.get("error"),
                    "input_tokens": mt.get("input_tokens"),
                    "generated_tokens": mt.get("generated_tokens"),
                    "ttft_ms": mt.get("ttft_ms"),
                    "prefill_ms": mt.get("prefill_ms"),
                    "decoding_ms": mt.get("decoding_duration_ms"),
                    "tok_s": mt.get("decoding_speed_toks_per_sec"),
                    "query_embed_ms": mt.get("query_embeddings_ms"),
                    "retrieve_ms": (mt.get("retrieve_top_k_docs_ns") or 0) * NS_TO_MS,
                    "total_ms": mt.get("overall_duration_ms"),
                })
    return pd.DataFrame(rows).drop_duplicates("index", keep="last") if rows else pd.DataFrame()


def config_columns(df: pd.DataFrame, kind: str) -> list[str]:
    """Columns describing the configuration (used for filters / grouping)."""
    if kind == "task":
        cols = ["suite", "resumes", "dataset", "questions", "corpus", "llm", "llm_dtype", "llm_backend", "aug_method",
                "max_tokens", "embedding", "emb_dtype", "emb_backend", "chunker", "chunk_size", "index",
                "metric", "top_k", "index_params"]
    else:
        cols = ["suite", "dataset", "vectors", "index", "metric", "top_k", "batch_size", "index_params",
                "nlist", "nprobe", "num_training_vectors", "m", "ef_construction", "ef_search"]
    return [c for c in cols if c in df.columns]
