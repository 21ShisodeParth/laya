"""GPU-instrumented benchmark runner used by the repeat notebook."""
import json
import math
import time
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from pynvml import (
    nvmlInit, nvmlShutdown, nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetUtilizationRates, nvmlDeviceGetMemoryInfo,
)

from .metrics import summarize_run


def run_benchmarks(agent, fixed_benchmarks, multirc_prepared, sample_seed,
                   repeat_id, grouping_seed, head_max_len, experiment_config):
    """Run all benchmark conditions once and return raw and summarized frames."""
    SUITE_SEED = int(sample_seed)
    REPEAT_ID = int(repeat_id)
    GROUPING_SEED = int(grouping_seed)
    HEAD_MAX_LEN = int(head_max_len)
    EXPERIMENT_CONFIG = experiment_config
    RUN_BENCHMARKS = True
    RUN_MULTIRC = True
    benchmark_prediction_frames = []
    benchmark_latency_rows = []
    benchmark_latency_sample_rows = []
    benchmark_sample_ids = {}

    # Sample actual GPU utilization during inference. Colab's W&B system monitor
    # also runs because the W&B run is initialized before this benchmark cell.
    GPU_SAMPLE_INTERVAL_SECONDS = EXPERIMENT_CONFIG["gpu_sample_interval_seconds"]
    nvmlInit()
    _gpu_handle = nvmlDeviceGetHandleByIndex(0)
    gpu_utilization_sample_rows = []
    _gpu_context_lock = threading.Lock()
    _gpu_context = {"benchmark": "warmup", "k_mode": "warmup", "document_id": ""}
    _gpu_stop_event = threading.Event()

    def _set_gpu_context(benchmark, k_mode, document_id=""):
        with _gpu_context_lock:
            _gpu_context.update({
                "benchmark": str(benchmark),
                "k_mode": str(k_mode),
                "document_id": str(document_id),
            })

    def _sample_gpu_utilization():
        started_at = time.monotonic()
        while not _gpu_stop_event.wait(GPU_SAMPLE_INTERVAL_SECONDS):
            try:
                utilization = nvmlDeviceGetUtilizationRates(_gpu_handle)
                memory = nvmlDeviceGetMemoryInfo(_gpu_handle)
                with _gpu_context_lock:
                    context = dict(_gpu_context)
                gpu_utilization_sample_rows.append({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_seconds": time.monotonic() - started_at,
                    **context,
                    "gpu_utilization_pct": float(utilization.gpu),
                    "gpu_memory_controller_utilization_pct": float(utilization.memory),
                    "gpu_memory_used_gib": float(memory.used / (1024 ** 3)),
                    "gpu_memory_total_gib": float(memory.total / (1024 ** 3)),
                })
            except Exception as exc:
                print("GPU telemetry sample failed:", repr(exc))

    _gpu_sampler_thread = threading.Thread(
        target=_sample_gpu_utilization, name="gpu-utilization-sampler", daemon=True
    )
    _gpu_sampler_thread.start()

    def _condition_name(k, n):
        if k == 0:
            return "cached_k0"
        if k == 1:
            return "fully_shared"
        if k == int(math.ceil(n / 2)):
            return "half_shared"
        if k == n:
            return "independent"
        return "k={}".format(k)

    def _call_kse(document, qs, k, max_len):
        torch.cuda.synchronize()
        baseline_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        output = agent.predict_k_state(
            document["state"], qs, k=k, grouping=EXPERIMENT_CONFIG["attention"]["grouping"], seed=GROUPING_SEED,
            within_group=EXPERIMENT_CONFIG["attention"]["within_group"],
            position_mode=EXPERIMENT_CONFIG["attention"]["position_mode"],
            execution="cached" if k == 0 else "grouped",
            max_len=max_len, head_max_len=HEAD_MAX_LEN,
        )
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_gib = peak_allocated / (1024 ** 3)
        incremental_gib = max(0, peak_allocated - baseline_allocated) / (1024 ** 3)
        if output.get("usage", {}).get("state_tokens_dropped", 0):
            raise RuntimeError("Unexpected state truncation: {}".format(output["usage"]))
        return output, elapsed, peak_gib, incremental_gib

    def _prediction_rows(name, d, qs, output, k, mode):
        rows = []
        for qid, q in qs.items():
            labels = list(q["criteria"])
            probs = {
                label: float(output["answers"][qid]["probabilities"][label])
                for label in labels
            }
            question_group_id = qid.rsplit("_a", 1)[0] if name == "multirc" else qid
            rows.append({
                "benchmark": name,
                "repeat_id": int(REPEAT_ID),
                "document_id": str(d["id"]),
                "question_id": qid,
                "question_group_id": question_group_id,
                "gold_label": d["gold"][qid],
                "prediction_label": max(probs, key=probs.get),
                "confidence": max(probs.values()),
                "probabilities_json": json.dumps(probs, sort_keys=True),
                "k_mode": mode,
                "k": int(k),
                "num_questions": len(qs),
                "k_fraction_of_questions": float(k) / len(qs),
                "state_encodings": 1 if k == 0 else int(k),
                "decisions_per_state_encoding": (
                    float(len(qs)) if k == 0 else float(len(qs)) / int(k)
                ),
            })
        return rows

    def _record_latency(name, mode, k_values, timings):
        elapsed = np.asarray([x[0] for x in timings], dtype=float)
        logical_tokens = sum(x[3] for x in timings)
        decisions = sum(x[4] for x in timings)
        total_seconds = float(elapsed.sum() / 1000)
        benchmark_latency_rows.append({
            "benchmark": name,
            "repeat_id": int(REPEAT_ID),
            "k_mode": mode,
            "k": float(np.mean(k_values)),
            "p50_ms": float(np.percentile(elapsed, 50)),
            "p95_ms": float(np.percentile(elapsed, 95)),
            "mean_ms": float(elapsed.mean()),
            "timed_calls": len(elapsed),
            "documents_sampled": len(elapsed),
            "peak_allocated_gib": float(max(x[1] for x in timings)),
            "incremental_peak_gib": float(max(x[2] for x in timings)),
            "logical_input_tokens_per_second": float(logical_tokens / total_seconds),
            "decisions_per_second": float(decisions / total_seconds),
        })

    def _logical_input_tokens(k, d, head_tokens):
        # Count the state once for cached k=0 and once per group for k>0.
        return int((1 if k == 0 else k) * d["state_tokens"] + head_tokens
                   + (1 if k == 0 else k))

    def _run_document_set(name, docs, questions_for, max_len_for, head_tokens_for, k_values_for):
        rows = []
        modes = sorted(set(
            _condition_name(k, len(questions_for(d))) for d in docs for k in k_values_for(d)
        ))
        timings = {mode: [] for mode in modes}
        rng = np.random.default_rng(SUITE_SEED)
        for i, d in enumerate(docs):
            qs = questions_for(d)
            ks = k_values_for(d)
            order = list(ks)
            rng.shuffle(order)
            for k in order:
                mode = _condition_name(k, len(qs))
                _set_gpu_context(name, mode, d["id"])
                out, elapsed, peak, incremental = _call_kse(d, qs, k, max_len_for(d))
                token_count = _logical_input_tokens(k, d, head_tokens_for(d))
                timings[mode].append((
                    elapsed, peak, incremental, token_count, len(qs)
                ))
                benchmark_latency_sample_rows.append({
                    "benchmark": name,
                    "repeat_id": int(REPEAT_ID),
                    "document_id": str(d["id"]),
                    "k_mode": mode,
                    "k": int(k),
                    "elapsed_ms": float(elapsed),
                    "peak_allocated_gib": float(peak),
                    "incremental_peak_gib": float(incremental),
                    "logical_input_tokens": int(token_count),
                    "decisions": int(len(qs)),
                })
                rows.extend(_prediction_rows(name, d, qs, out, k, mode))
            if (i + 1) % 50 == 0:
                print("{}: {}/{} documents".format(name, i + 1, len(docs)))
        benchmark_prediction_frames.append(pd.DataFrame(rows))
        benchmark_sample_ids[name] = [str(d["id"]) for d in docs]
        for mode, values in timings.items():
            ks_in_mode = [row["k"] for row in rows if row["k_mode"] == mode]
            _record_latency(name, mode, ks_in_mode, values)

    if RUN_BENCHMARKS:
        _set_gpu_context("warmup", "warmup")
        for spec in fixed_benchmarks.values():
            for warm_k in spec["k_values"]:
                _call_kse(
                    spec["documents"][0], spec["questions"], warm_k, spec["max_len"]
                )
        for name, spec in fixed_benchmarks.items():
            _run_document_set(
                name, spec["documents"], lambda d, q=spec["questions"]: q,
                lambda d, m=spec["max_len"]: m,
                lambda d, h=spec["head_tokens"]: h,
                lambda d, ks=spec["k_values"]: ks,
            )

    if RUN_MULTIRC:
        if multirc_prepared:
            first = multirc_prepared[0]
            for warm_k in sorted(set([
                0, 1, int(math.ceil(len(first["questions"]) / 2)),
                len(first["questions"]),
            ])):
                _call_kse(first, first["questions"], warm_k, first["max_len"])
        _run_document_set(
            "multirc", multirc_prepared,
            lambda d: d["questions"],
            lambda d: d["max_len"],
            lambda d: d["head_tokens"],
            lambda d: [0, 1, int(math.ceil(len(d["questions"]) / 2)),
                       len(d["questions"])],
        )

    _gpu_stop_event.set()
    _gpu_sampler_thread.join(timeout=5)
    nvmlShutdown()
    benchmark_gpu_utilization_samples = pd.DataFrame(gpu_utilization_sample_rows)
    if benchmark_gpu_utilization_samples.empty:
        raise RuntimeError("No GPU utilization samples were recorded during the benchmark.")
    print("GPU telemetry samples:", len(benchmark_gpu_utilization_samples))

    benchmark_predictions = pd.concat(benchmark_prediction_frames, ignore_index=True)

    benchmark_baselines = {
        "daily_dialog": "independent",
        "jigsaw": "independent",
        "contract_nli": "independent",
        "multirc": "independent",
    }
    benchmark_summary, benchmark_per_question = summarize_run(
        benchmark_predictions, benchmark_baselines
    )
    benchmark_latency = pd.DataFrame(benchmark_latency_rows)
    benchmark_latency_samples = pd.DataFrame(benchmark_latency_sample_rows)
    benchmark_run_aggregate = benchmark_summary.copy()

    return {
        "benchmark_predictions": benchmark_predictions,
        "benchmark_summary": benchmark_summary,
        "benchmark_per_question": benchmark_per_question,
        "benchmark_latency": benchmark_latency,
        "benchmark_latency_samples": benchmark_latency_samples,
        "benchmark_gpu_utilization_samples": benchmark_gpu_utilization_samples,
        "benchmark_run_aggregate": benchmark_run_aggregate,
        "benchmark_sample_ids": benchmark_sample_ids,
        "gpu_sample_interval_seconds": GPU_SAMPLE_INTERVAL_SECONDS,
    }
