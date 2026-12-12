# TRACE

**Tracking Intra- and Inter-Chunk Evolution via Action-to-Action Attention for VLA Failure Detection**

[Project page](https://tdsmike.github.io/TRACE/) · [Paper](https://arxiv.org/abs/2612.06941) · [π₀.₅ policy](https://huggingface.co/TDSMike/pi05-step20000) · [Score archive](reproduction/table1_pi05/) · [Citation](#citation)

Mingxiang Shen, Tianhao Lyu, Yutong Fu, Yuting Chen, Qingchen Li, Guanglei Ding, Jiajia Chen, Yijia Zhang, Guanghui He, Ningyi Xu

[![LIBERO-10 mug placement and the corresponding layer-12 attention map](docs/media/mug-failure1.jpg)](https://tdsmike.github.io/TRACE/#demo)

**[Explore nine recorded trials](https://tdsmike.github.io/TRACE/#demo)** · [How to read the videos](guides/demonstrations.md) · [Connect another policy](guides/policy-adapter.md)

TRACE monitors a robot policy during execution. At each replan, it reads action-to-action attention from the policy's existing forward pass. A small CNN encodes each map. A causal Transformer tracks the history and predicts failure risk and progress. The first sustained threshold crossing raises an alarm. The supplied online runner logs the alarm and lets the rollout finish.

## Reproduce Table 1 on CPU

Use Python 3.10 or newer in an isolated environment.

```bash
git clone https://github.com/TDSmike/TRACE.git
cd TRACE
python -m pip install 'numpy>=1.20'
python reproduction/table1_pi05/replay.py
```

This replays **saved failure scores** for the TRACE row under π0.5 on LIBERO-10. No checkpoint, simulator or GPU is required. The script selects rules independently for three seeds, prints each result and checks the six means to the paper's rounding precision.

| Split | Episodes per seed | AUC | bACC | TWA |
| --- | ---: | ---: | ---: | ---: |
| Seen validation | 223 | 0.990 | 0.934 | 0.699 |
| Unseen test | 315 | 0.964 | 0.864 | 0.616 |

The gzip files contain task, episode, rollout seed, failure label and per-replan probabilities. The calculation covers a single table row. Training and online use require additional artifacts. The files contain no raw attention maps, control-policy weights, detector checkpoints or robot recordings.

## How the experiment works

1. The historical run used 1,238 episodes. Tasks 0, 3 and 9 were held out. The other seven tasks contributed 100 training examples each. The remaining 223 seen examples formed validation. The training seed also affects the within-task shuffle.
2. Average the eight-head attention maps over ten denoising passes at layer 12 (zero based). Keep the heads separate. Use horizon 80, replan every five actions and normalize with training statistics only.
3. Optimize weighted binary cross entropy on rollout outcomes, a success-only Huber progress loss, and a success-only monotonicity penalty with coefficients 1, 1 and 0.5. Keep the highest seen-validation AUC checkpoint over epochs 5, 10, 15 and 20.
4. Select a rule on seen validation by maximizing TWA subject to FPR ≤ 15%. Search thresholds 0.300 through 0.990 in steps of 0.005, confirmation lengths 1 through 5 and EWMA coefficients 1, 0.7, 0.5 and 0.3. Use the first optimum in the implementation's grid order. Transfer the rule unchanged to unseen tasks. The cap applies only to validation.
5. Compute episode AUC using the maximum raw failure probability. The EWMA starts at the first raw score. An alarm requires k consecutive values strictly above the threshold. For historical Table 1 TWA, the first confirmation at zero-based replan i receives credit 1 − i/max(R−1, 1) on a failed episode of R replans. Misses receive zero. TWA averages mean credit across all failures and the true-negative rate. This convention differs from elapsed-environment-step analysis.

| Training seed | Threshold | Consecutive replans | EWMA coefficient |
| ---: | ---: | ---: | ---: |
| 0 | 0.865 | 2 | 1.0 |
| 1 | 0.900 | 2 | 1.0 |
| 2 | 0.940 | 4 | 0.7 |

These values are outputs of historical calibration. Recalibrate for each new training run. The Table 1 recipe is specific to TRACE with π0.5. Other policies, baselines, the paired head ablation and real-robot trials have separate protocols.

## Train and evaluate a detector

Install a PyTorch build compatible with your hardware. Python 3.12 CPU test versions are listed in [requirements-tested.txt](requirements-tested.txt).

```bash
python -m pip install -e '.[test]'
python examples/quickstart.py
python -m pytest -q tests
```

The quickstart trains a tiny CPU model on synthetic attention maps, saves and reloads its checkpoint, evaluates held-out examples and prints a live sequence of alarm decisions. It removes its temporary files on exit. Its numbers only test the implementation. CUDA tests run only on a CUDA host. Real policy inference also requires [openpi](https://github.com/Physical-Intelligence/openpi) with its PyTorch path and LIBERO dependencies. Use a separate environment for policy integration.

Point the trainer at a directory of per-episode NPZ files named like `attn_l12_libero_10_task3_ep15_s7_failure_demo.npz`. Each file contains `attn` with shape [replans, heads, H, H], `replan_steps`, `total_steps` and `success`. Use a separate directory per collection. New simulations may produce different outcomes.

```bash
for seed in 0 1 2; do
  python scripts/train.py --config configs/default.yaml \
    paths.data_root=data/attention training.seed=$seed paths.output_dir=outputs/seed$seed
  python scripts/eval_offline.py --config configs/default.yaml --split unseen_test \
    paths.data_root=data/attention paths.checkpoint=outputs/seed$seed/detector.pt \
    --results outputs/seed$seed/unseen.json
done
```

Each output directory contains a detector checkpoint and training results with split filenames. Offline evaluation defaults to the saved unseen test records and fails on missing files. Use `--split seen_val` to verify validation or `--split external` with a separate, independently collected evaluation directory. External overlap checks use filenames only. Old checkpoints must contain a calibrated suite rule. Only use compatible tensor-only checkpoints.

For smaller collections, lower `training.n_per_task` to leave validation examples and ensure both outcomes occur in training and validation. A collection with only 50 episodes per task cannot support the historical 100-per-task recipe.

## Policy setup and online detection

The public [π0.5 policy](https://huggingface.co/TDSMike/pi05-step20000/tree/052b0ec5e791240bc947d70e63d97955cc77d8f6) contains a policy checkpoint and LIBERO normalization statistics. Its model SHA-256 matches two later 500-episode experiment manifests. The original Table 1 collection has no independently verified policy hash here. Use a detector trained for this policy and attention configuration.

```bash
# Requires the Hugging Face CLI. Downloads approximately 7.47 GB.
hf download TDSMike/pi05-step20000 --revision 052b0ec5e791240bc947d70e63d97955cc77d8f6 --local-dir weights/pi05
echo '7f4c72428778f947374b22f0e41e3bcb0a9c46bfefbe8e6841edc5a3ea3c6c27  weights/pi05/model.safetensors' | shasum -a 256 -c -
```

The openpi revision recorded for the integration test was `4c06e3b811f288beff62269e3d1f5381020485b6`. Use eager attention so the forward hook receives attention weights. The loader disables compilation when the installed model configuration exposes that option. Verify on your policy stack before relying on the measurements.

```bash
# Example smoke job only. Format is suite, task ID, initial-state index, rollout seed.
cp examples/jobs.txt jobs.txt
export MUJOCO_GL=egl
export PYTHONPATH="/path/to/openpi/third_party/libero:${PYTHONPATH}"
python scripts/collect_data.py --jobs-file jobs.txt --config configs/default.yaml \
  paths.policy_checkpoint=weights/pi05 paths.output_dir=data/smoke
# Requires a trained detector.
python scripts/run_online.py --jobs-file jobs.txt --config configs/default.yaml \
  paths.policy_checkpoint=weights/pi05 paths.checkpoint=outputs/seed0/detector.pt
```

Use a fresh output directory for each policy, detector and rule. The runner skips existing job filenames. By default it loads the validation rule from the checkpoint. For an explicit alternative supply all three of `online.thr`, `online.k` and `online.alpha`. CUDA Graph, incremental KV cache and full-history reference inference are controlled in [the configuration](configs/default.yaml). Measure detector latency and total policy overhead separately.

## Layer selection

Collect multi-layer maps using `--screen-layers 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17` at the end of the collection command. Use new filenames or a fresh directory. Supply a fixed split JSON with a `train` array of filenames, or use the split recorded in training results.

```bash
python tools/select_layer.py data/multilayer --splits outputs/seed0/train_results.json --out layer_results.json
```

Only successful training episodes contribute. The score sums the geometric means of positive monotonicity and displacement for the center of mass and the weighted top-three peak trajectory. Average ranks handle Spearman ties by default. Use `--rank-policy historical` for the older double-argsort convention. The selected layer is a heuristic and need not maximize test AUC. Multi-layer inputs are separate from the score replay files.

## Interpretation and limitations

TRACE predicts episode failure risk. An alarm can be late, premature or incorrect. Episode length may correlate with failure. Evaluate fixed observation budgets and time-only baselines when comparing policies. The videos are recorded examples and may use different thresholds from the main table. See [the video guide](guides/demonstrations.md).

The paper reports 0.28 ms per replan on an RTX 5090, including 0.05 ms for map preparation and 0.23 ms for detector inference. End-to-end cost depends on the attention backend and hardware. Reusing attention requires the policy to expose it.

## Citation

```bibtex
@article{shen2026trace,
  title = {TRACE: Tracking Intra- and Inter-Chunk Evolution via Action-to-Action Attention for VLA Failure Detection},
  author = {Shen, Mingxiang and Lyu, Tianhao and Fu, Yutong and Chen, Yuting and Li, Qingchen and Ding, Guanglei and Chen, Jiajia and Zhang, Yijia and He, Guanghui and Xu, Ningyi},
  journal = {arXiv preprint arXiv:2612.06941},
  year = {2026},
  doi = {10.48550/arXiv.2612.06941}
}
```

## License

[MIT](LICENSE) covers the software. Videos, derived frames and archived scores retain their original rights. External models and datasets have their own terms. See [NOTICE](NOTICE.md) and [contribution guidelines](CONTRIBUTING.md).
