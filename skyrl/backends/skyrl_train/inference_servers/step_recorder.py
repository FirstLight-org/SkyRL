"""Opt-in vLLM stat logger (SKYRL_VLLM_STEPS_DIR): one JSON line of scheduler, iteration and CUDA-graph stats per
engine step. Needs ``enable_logging_iteration_details`` and ``cudagraph_metrics``."""

import json
import os
import time

from vllm.v1.metrics.loggers import StatLoggerBase


class StepRecorder(StatLoggerBase):
    def __init__(self, vllm_config, engine_index: int = 0):
        directory = os.environ["SKYRL_VLLM_STEPS_DIR"]
        os.makedirs(directory, exist_ok=True)
        self._file = open(os.path.join(directory, f"engine{engine_index}-{os.getpid()}.jsonl"), "a", buffering=1)

    def record(self, scheduler_stats=None, iteration_stats=None, mm_cache_stats=None, engine_idx: int = 0, **_):
        if scheduler_stats is None:
            return
        rec = {"t": time.time(), "engine": engine_idx, "running": scheduler_stats.num_running_reqs,
               "waiting": scheduler_stats.num_waiting_reqs, "kv_usage": round(scheduler_stats.kv_cache_usage, 5)}
        d, g = scheduler_stats.iteration_details, scheduler_stats.cudagraph_stats
        if d is not None:
            rec.update(it=d.iteration_index, ctx_reqs=d.num_ctx_requests, ctx_tokens=d.num_ctx_tokens,
                       gen_reqs=d.num_generation_requests, gen_tokens=d.num_generation_tokens,
                       model_ms=round(d.elapsed_ms, 3))
        if g is not None:
            rec.update(graph=str(g.runtime_mode), unpadded=g.num_unpadded_tokens, padded=g.num_padded_tokens)
        if iteration_stats is not None:
            rec.update(out_tokens=iteration_stats.num_generation_tokens, preempted=iteration_stats.num_preempted_reqs)
        self._file.write(json.dumps(rec) + "\n")

    def log_engine_initialized(self):
        pass
