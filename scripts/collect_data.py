"""Collect per-episode attention dumps for detector training (no video rendering).

    MUJOCO_GL=egl PYTHONPATH=<openpi>/third_party/libero \
    python scripts/collect_data.py --config configs/default.yaml --jobs-file jobs.txt

Jobs file lines: ``suite task_id episode_idx [seed]`` (re-rolling an init state with a new seed
gives a new rollout). Each episode is saved as one npz in paths.output_dir with the schema
consumed by failure_detector.data: attn [R, heads, H, H] fp16 (denoise-averaged), replan_steps, total_steps,
success. Existing dumps are skipped, so interrupted collections resume cleanly.

``--screen-layers 0 1 ... 17`` additionally stores a head-mean map per listed layer
(``attn_by_layer``), the input of tools/select_layer.py.
"""

import argparse
import collections
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _libero_env as le  # noqa: E402
from failure_detector.capture import ActionAttentionCapture  # noqa: E402
from failure_detector.config import load_config  # noqa: E402


def run_episode(policy, capture, cfg, task, init_state, max_steps, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)  # reproducible flow-matching noise -> reproducible rollouts
    env = le.get_libero_env(task, le.LIBERO_ENV_RESOLUTION, seed)
    env.reset()
    obs = env.set_init_state(init_state)

    action_plan = collections.deque()
    t, done = 0, False
    records = []
    try:
        for _ in range(max_steps + cfg.online.num_steps_wait):
            if t < cfg.online.num_steps_wait:
                obs, _r, done, _i = env.step(le.LIBERO_DUMMY_ACTION)
                t += 1
                continue
            if not action_plan:
                element = le.build_observation(obs, cfg.online.resize_size, task.language)
                capture.reset()
                result = policy.infer(element)
                attn = capture.stack()
                if len(attn) != cfg.data.num_denoise_steps:
                    raise RuntimeError("Unexpected denoising pass count")
                rec = {"t": t, "attn": attn.mean(0).astype(np.float16)}
                if len(capture.layers) > 1:
                    rec["by_layer"] = capture.reduced_by_layer().astype(np.float16)
                records.append(rec)
                action_plan.extend(result["actions"][: cfg.online.replan_steps])
            action = action_plan.popleft()
            obs, _r, done, _i = env.step(action.tolist())
            t += 1
            if done:
                break
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    return records, bool(done), t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--jobs-file", required=True)
    ap.add_argument(
        "--screen-layers",
        type=int,
        nargs="*",
        default=None,
        help="extra layers to record head-mean maps for (layer screening only)",
    )
    args = ap.parse_intermixed_args(argv)
    cfg = load_config(args.config, args.overrides)

    out_dir = pathlib.Path(cfg.paths.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = le.load_policy(
        cfg.paths.openpi_config,
        cfg.paths.policy_checkpoint,
        cfg.online.device,
        cfg.online.action_horizon,
        cfg.data.num_denoise_steps,
    )
    capture = ActionAttentionCapture(
        policy._model,
        cfg.data.layer,
        cfg.online.action_horizon,  # noqa: SLF001
        extra_layers=args.screen_layers,
    )

    jobs = le.read_jobs(args.jobs_file, cfg.online.seed)
    bench = le.get_benchmark_dict()
    suites = {}
    print(f"=== {len(jobs)} collection episodes -> {out_dir} ===")
    failed = []
    with capture:
        for suite_name, task_id, ep, seed in jobs:
            prefix = f"attn_l{cfg.data.layer}_{suite_name}_task{task_id}_ep{ep}_s{seed}"
            if list(out_dir.glob(prefix + "_*.npz")):
                print("skip (exists):", prefix)
                continue
            try:
                if suite_name not in suites:
                    suites[suite_name] = bench[suite_name]()
                ts = suites[suite_name]
                task = ts.get_task(task_id)
                inits = ts.get_task_init_states(task_id)
                if ep >= len(inits):
                    print("skip (no init state):", prefix)
                    continue
                max_steps = le.SUITE_MAX_STEPS.get(suite_name, 220)
                records, done, total = run_episode(
                    policy, capture, cfg, task, inits[ep], max_steps, seed
                )
                if not records:
                    print("skip (no replans):", prefix)
                    continue
                slug = str(task.language).replace(" ", "_")[:50]
                stem = f"{prefix}_{'success' if done else 'failure'}_{slug}"
                extra = {}
                if "by_layer" in records[0]:
                    extra["attn_by_layer"] = np.stack([r["by_layer"] for r in records])
                    extra["screen_layers"] = np.array(capture.layers)
                np.savez_compressed(
                    out_dir / f"{stem}.npz",
                    attn=np.stack([r["attn"] for r in records]),  # [R, heads, H, H] fp16
                    replan_steps=np.array([r["t"] for r in records]),
                    total_steps=total,
                    layer=cfg.data.layer,
                    action_horizon=cfg.online.action_horizon,
                    success=done,
                    task_description=str(task.language),
                    **extra,
                )
                print(f"[{stem}] success={done} steps={total} replans={len(records)}")
            except Exception:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                failed.append(prefix)
                print("FAILED job:", prefix)
    if failed:
        raise RuntimeError(f"{len(failed)} collection job(s) failed")


if __name__ == "__main__":
    main()
