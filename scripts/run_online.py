"""Run real LIBERO rollouts with the detector attached (passive: it logs per-replan scores and
the first fire; the episode always runs to completion).

    MUJOCO_GL=egl PYTHONPATH=<openpi>/third_party/libero \
    python scripts/run_online.py --config configs/default.yaml --jobs-file jobs.txt

Jobs file lines: ``suite task_id episode_idx [seed]``. One JSON per episode -> paths.output_dir.
The firing rule comes from the checkpoint's per-suite calibration (online.rule: auto) unless
online.thr/k/alpha are set explicitly.
"""

import argparse
import collections
import json
import math
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _libero_env as le  # noqa: E402
from failure_detector import checkpoint as ckpt  # noqa: E402
from failure_detector.capture import ActionAttentionCapture  # noqa: E402
from failure_detector.config import load_config  # noqa: E402
from failure_detector.detector import Detector, resolve_rule  # noqa: E402


def run_episode(policy, capture, detector, cfg, task, init_state, max_steps, seed):
    np.random.seed(seed)
    torch.manual_seed(seed)  # reproducible flow-matching noise -> reproducible rollouts
    env = le.get_libero_env(task, le.LIBERO_ENV_RESOLUTION, seed)
    env.reset()
    obs = env.set_init_state(init_state)
    detector.reset()
    detector.max_replans = math.ceil(max_steps / cfg.online.replan_steps)

    action_plan = collections.deque()
    t, done, replan_idx = 0, False, -1
    fire_t = fire_replan = None
    log = []
    try:
        for _ in range(max_steps + cfg.online.num_steps_wait):
            if t < cfg.online.num_steps_wait:  # let objects settle
                obs, _r, done, _i = env.step(le.LIBERO_DUMMY_ACTION)
                t += 1
                continue
            if not action_plan:
                element = le.build_observation(obs, cfg.online.resize_size, task.language)
                capture.reset()
                result = policy.infer(element)
                attn = capture.stack_tensor()  # [denoise, heads, H, H], GPU-resident
                if len(attn) != cfg.data.num_denoise_steps:
                    raise RuntimeError("Unexpected denoising pass count")
                replan_idx += 1
                out = detector.observe(attn.mean(0))  # mean over the denoise axis
                if fire_t is None and detector.fired():
                    fire_t, fire_replan = t, replan_idx
                log.append({"t": t, **out})
                action_plan.extend(result["actions"][: cfg.online.replan_steps])
            action = action_plan.popleft()
            obs, _r, done, _i = env.step(action.tolist())
            t += 1
            if done:
                break
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001  EGL teardown can throw harmlessly
            pass
    return {
        "success": bool(done),
        "total_steps": t,
        "n_replan": replan_idx + 1,
        "fire_t": fire_t,
        "fire_replan": fire_replan,
        "backend": detector.backend,
        "log": log,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--jobs-file", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    oc = cfg.online

    out_dir = pathlib.Path(cfg.paths.output_dir) / "online"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = oc.device if torch.cuda.is_available() else "cpu"

    ck = ckpt.load(cfg.paths.checkpoint, device)
    if (ck["meta"] or {}).get("layer", cfg.data.layer) != cfg.data.layer:
        raise ValueError("Capture layer differs from the trained detector layer")
    policy = le.load_policy(
        cfg.paths.openpi_config,
        cfg.paths.policy_checkpoint,
        device,
        oc.action_horizon,
        cfg.data.num_denoise_steps,
    )
    capture = ActionAttentionCapture(
        policy._model,
        cfg.data.layer,
        oc.action_horizon,  # noqa: SLF001
        keep_on_device=True,
    )

    explicit = oc.rule != "auto" or any(x is not None for x in (oc.thr, oc.k, oc.alpha, oc.gate))
    detectors = {}

    def get_detector(suite):
        if suite not in detectors:
            if explicit:
                if oc.thr is None or oc.k is None or oc.alpha is None:
                    raise ValueError("explicit rule needs online.thr, online.k and online.alpha")
                rule = {"thr": oc.thr, "k": oc.k, "alpha": oc.alpha, "gate": oc.gate or 0.0}
            else:
                rule = dict(resolve_rule(ck["suite_rules"], suite))
            if not (
                0 <= rule["thr"] <= 1
                and 0 < rule["alpha"] <= 1
                and isinstance(rule["k"], int)
                and rule["k"] > 0
            ):
                raise ValueError("Invalid alarm parameters")
            detectors[suite] = Detector(
                ck["model"],
                ck["map_mu"],
                ck["map_sd"],
                ck["crop"],
                thr=rule["thr"],
                k=rule["k"],
                alpha=rule["alpha"],
                gate=rule.get("gate", 0.0),
                device=device,
                kv_cache=cfg.optimization.kv_cache,
                cuda_graph=cfg.optimization.cuda_graph,
                graph_max_len=cfg.optimization.graph_max_len,
            )
            print(f"[{suite}] rule: {rule}  backend: {detectors[suite].backend}")
        return detectors[suite]

    jobs = le.read_jobs(args.jobs_file, oc.seed)
    bench = le.get_benchmark_dict()
    suites = {}
    print(f"=== {len(jobs)} online episodes -> {out_dir} ===")
    failed = []
    with capture:
        for suite_name, task_id, ep, seed in jobs:
            stem = f"online_{suite_name}_task{task_id}_ep{ep}_s{seed}"
            if list(out_dir.glob(stem + "_*.json")):
                print("skip (exists):", stem)
                continue
            try:
                if suite_name not in suites:
                    suites[suite_name] = bench[suite_name]()
                ts = suites[suite_name]
                task = ts.get_task(task_id)
                inits = ts.get_task_init_states(task_id)
                if ep >= len(inits):
                    print("skip (no init state):", stem)
                    continue
                max_steps = le.SUITE_MAX_STEPS.get(suite_name, 220)
                r = run_episode(
                    policy, capture, get_detector(suite_name), cfg, task, inits[ep], max_steps, seed
                )
                r.update(
                    {
                        "suite": suite_name,
                        "task_id": task_id,
                        "episode": ep,
                        "seed": seed,
                        "task": str(task.language),
                    }
                )
                tag = "success" if r["success"] else "failure"
                (out_dir / f"{stem}_{tag}.json").write_text(json.dumps(r))
                ft = f"fire@{r['fire_t']}" if r["fire_t"] is not None else "no-fire"
                print(f"[{stem}] {tag} steps={r['total_steps']} replans={r['n_replan']} {ft}")
            except Exception:  # noqa: BLE001  one bad episode must not kill the worker
                import traceback

                traceback.print_exc()
                failed.append(stem)
                print("FAILED job:", stem)
    if failed:
        raise RuntimeError(f"{len(failed)} online job(s) failed")


if __name__ == "__main__":
    main()
