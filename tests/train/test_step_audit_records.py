"""An audited five-step run through the real trainer loop (generator and workers stubbed) writes step records.

uv run --isolated --extra dev pytest tests/train/test_step_audit_records.py -v
"""

import asyncio
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from loguru import logger

from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.train.generators.base import TrajectoryID
from skyrl.train.trainer import STEP_AUDIT_KEYS, RayPPOTrainer
from skyrl.train.utils import utils as train_utils
from tests.train.util import example_dummy_config

STEPS, PROMPTS, SAMPLES, LENGTH = 5, 2, 2, 8


class Prompts:
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return ([{"role": "user", "content": f"q{idx}"}], None)

    def collate_fn(self, batch):
        return batch


def lengths(step):
    """Response lengths of a step; step 3 has one response at the cap (LENGTH)."""
    return [3 + step % 2, 5, LENGTH if step == 3 else 6, 2 + step]


def run(tmp_path, monkeypatch, differ):
    out = tmp_path / ("native" if differ else "isoexec")
    out.mkdir()
    monkeypatch.setenv("SKYRL_ROLLOUT_AUDIT_LOG", str(out / "coordinator.log"))
    monkeypatch.setenv("SKYRL_STEP_METRICS_JSONL", str(out / "steps.jsonl"))
    monkeypatch.setattr(train_utils, "_rollout_audit_log", None)
    train_utils.add_rollout_audit_log(str(out / "coordinator.log"))

    cfg = example_dummy_config()
    cfg.trainer.epochs = 1
    cfg.trainer.train_batch_size = PROMPTS
    cfg.trainer.eval_interval = -1
    cfg.trainer.eval_before_train = False
    cfg.trainer.ckpt_interval = 0
    cfg.trainer.hf_save_interval = 0
    cfg.trainer.ckpt_path = ""
    cfg.trainer.placement.colocate_all = False
    cfg.trainer.enable_ray_gpu_monitor = False          # no cluster to scrape
    cfg.trainer.dump_data_batch = False
    cfg.trainer.algorithm.use_kl_in_reward = False
    cfg.trainer.algorithm.dynamic_sampling.type = None
    cfg.trainer.update_ref_every_epoch = False
    cfg.generator.n_samples_per_prompt = SAMPLES
    cfg.generator.sampling_params.max_generate_length = LENGTH
    cfg.generator.step_wise_trajectories = False
    cfg.generator.inference_engine.enable_ray_prometheus_stats = False

    tokenizer = MagicMock(pad_token_id=0, eos_token_id=2)
    trainer = RayPPOTrainer(cfg=cfg, tracker=MagicMock(), tokenizer=tokenizer,
                            train_dataset=Prompts(PROMPTS * STEPS), eval_dataset=None,
                            inference_engine_client=None, generator=MagicMock())
    trainer.dispatch = MagicMock(
        save_weights_for_sampler=AsyncMock(return_value=None), get_lcm_dp_size=MagicMock(return_value=1),
        stage_data=MagicMock(return_value=[["chunk"]]), optim_step=MagicMock(return_value=0.31),
        forward_backward_from_staged=MagicMock(return_value=SimpleNamespace(metrics={"policy_loss": 0.4})),
        get_timing_metrics=MagicMock(return_value={}))

    state = {}
    uids = [f"uid-{p}" for p in range(PROMPTS) for _ in range(SAMPLES)]

    async def generate(_input):
        step = trainer.global_step
        responses = [[7] * n for n in lengths(step)]
        return {"response_ids": responses, "rewards": [float(i % 2) for i in range(len(responses))],
                "loss_masks": [[1] * len(r) for r in responses], "prompt_token_ids": [[1, 1]] * len(responses),
                "stop_reasons": ["length" if len(r) == LENGTH else "stop" for r in responses],
                "rollout_metrics": None,
                "trajectory_ids": [TrajectoryID(instance_id=u, repetition_id=0) for u in uids]}

    def convert(generator_output, batch_uids):
        rows = len(generator_output["response_ids"])
        mask = torch.zeros(rows, LENGTH, dtype=torch.long)
        for i, response in enumerate(generator_output["response_ids"]):
            mask[i, : len(response)] = 1
        logprobs = -torch.arange(1, rows * LENGTH + 1, dtype=torch.float32).reshape(rows, LENGTH) / 7
        state["rollout"] = logprobs
        batch = TrainingInputBatch({
            "sequences": torch.ones(rows, 2 + LENGTH, dtype=torch.long),
            "attention_mask": torch.cat([torch.ones(rows, 2, dtype=torch.long), mask], dim=1),
            "loss_mask": mask, "response_mask": mask, "rollout_logprobs": logprobs,
            "rewards": torch.zeros(rows, LENGTH), "advantages": torch.ones(rows, LENGTH),
        })
        batch.metadata = {"uids": batch_uids, "response_length": LENGTH, "avg_response_length": 4.0,
                          "policy_mini_batch_boundaries": [(0, rows)]}
        return batch

    def policy_forward(model, data, key, mini_batch_boundaries=None):
        assert (model, key) == ("policy", "logprobs")
        trained = state["rollout"].clone()
        if differ:
            trained[0, 0] += 0.25           # one differing token per step
        return trained

    monkeypatch.setattr("skyrl.train.trainer.prepare_generator_input",
                        lambda *_a, **_k: ({"prompts": [[{"role": "user", "content": "q"}]]}, uids))
    monkeypatch.setattr(trainer, "init_weight_sync_state", lambda: None)
    monkeypatch.setattr(trainer, "generate", generate)
    monkeypatch.setattr(trainer, "convert_to_training_input", convert)
    monkeypatch.setattr(trainer, "_execute_forward_pass", policy_forward)
    monkeypatch.setattr(trainer, "compute_advantages_and_returns", lambda batch: batch)
    asyncio.run(trainer.train())
    logger.complete()
    # IsoExec's report test reads these files as its fixture.
    if fixture := os.environ.get("SKYRL_STEP_AUDIT_FIXTURE_DIR"):
        target = Path(fixture) / out.name
        target.mkdir(parents=True, exist_ok=True)
        for name in ("steps.jsonl", "coordinator.log"):
            shutil.copy(out / name, target / name)
    return out


@pytest.mark.parametrize("differ", [True, False], ids=["native", "isoexec"])
def test_audited_run_records_every_step_and_keeps_the_audit_log(tmp_path, monkeypatch, differ):
    out = run(tmp_path, monkeypatch, differ)
    records = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == list(range(1, STEPS + 1))
    log = (out / "coordinator.log").read_text()
    # The audit file survives RayPPOTrainer's configure_ray_worker_logging (which removes every Loguru sink).
    assert log.count("Rollout audit step") == STEPS and log.count("Rollout step metrics") == STEPS
    for step, record in enumerate(records, start=1):
        responses = lengths(step)
        assert record["generate/returned_response_tokens"] == sum(responses)
        assert record["generate/returned_response_count"] == PROMPTS * SAMPLES
        assert record["generate/response_length_max"] == max(responses)
        assert record["generate/responses_at_length_cap"] == record["generate/responses_stopped_by_length"] == (
            1 if step == 3 else 0)
        assert record["policy/rollout_train_audited_tokens"] == sum(responses)
        assert record["policy/rollout_train_mismatched_tokens"] == (1 if differ else 0)
        assert record["policy/rollout_train_logprobs_abs_diff_max"] == (0.25 if differ else 0.0)
        assert record["trainer/policy_train_tokens"] == sum(responses) + 2 * PROMPTS * SAMPLES
        for key in ("timing/step", "timing/generate", "timing/policy_logprob_forward",
                    "timing/policy_forward_backward", "timing/policy_optim_step", "timing/policy_train",
                    "timing/sync_weights", "generate/tokens_per_second", "trainer/policy_train_tokens_per_second",
                    "reward/avg_raw_reward", "policy/grad_norm"):
            assert record[key] > 0 or key == "reward/avg_raw_reward", key
        logged = json.loads(log.split(f"Rollout step metrics {step}: ", 1)[1].splitlines()[0])
        assert logged == {k: record[k] for k in STEP_AUDIT_KEYS if k in record}
