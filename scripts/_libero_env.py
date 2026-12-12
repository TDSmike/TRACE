"""LIBERO environment and openpi policy helpers shared by the online scripts.

Requires an openpi checkout with its PyTorch inference path and LIBERO installed
(see README, Environment setup). openpi itself needs no source modification.
"""

import dataclasses
import math
import pathlib

import numpy as np

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

# longest training demo per suite, used as the default rollout length
SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def get_libero_env(task, resolution, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution
    )
    env.seed(seed)
    return env


def get_benchmark_dict():
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()


def quat2axisangle(quat):
    quat = np.array(quat)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def build_observation(obs, resize, prompt):
    from openpi_client import image_tools

    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize, resize))
    wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, resize, resize))
    return {
        "observation/image": img,
        "observation/wrist_image": wrist,
        "observation/state": np.concatenate(
            (
                obs["robot0_eef_pos"],
                quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        ),
        "prompt": str(prompt),
    }


def load_policy(openpi_config, checkpoint_dir, device, action_horizon, num_denoise_steps):
    """Load the trained pi0/pi0.5 policy with torch.compile disabled -- the attention hook needs
    eager attention, and openpi's PyTorch path runs eager as long as compile is off."""
    import openpi.policies.policy_config as policy_config
    import openpi.training.config as config

    tc = config.get_config(openpi_config)
    updates = {"action_horizon": action_horizon}
    if any(field.name == "pytorch_compile_mode" for field in dataclasses.fields(tc.model)):
        updates["pytorch_compile_mode"] = None
    tc = dataclasses.replace(tc, model=dataclasses.replace(tc.model, **updates))
    return policy_config.create_trained_policy(
        tc, checkpoint_dir, pytorch_device=device, sample_kwargs={"num_steps": num_denoise_steps}
    )


def read_jobs(path, default_seed):
    """Parse a jobs file with lines 'suite task_id episode_idx [seed]'."""
    jobs = []
    for line in pathlib.Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            p = line.split()
            jobs.append((p[0], int(p[1]), int(p[2]), int(p[3]) if len(p) > 3 else default_seed))
    return jobs
