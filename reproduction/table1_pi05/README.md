# LIBERO-10 score archive

These six gzip-compressed JSON arrays contain the TRACE predictions behind the π0.5 row in Table 1 of [Shen et al.](https://arxiv.org/abs/2612.06941). Each training seed has a seen validation file (223 episodes) and an unseen test file (315 episodes). Repeated evaluation across seeds shares examples. It does not yield three independent test sets.

Each record has five fields.

| Field | Meaning |
| --- | --- |
| task | Zero-based LIBERO-10 task index |
| episode | Initial-state index within that task |
| rollout_seed | Random seed for the policy execution |
| label | 1 for failure, 0 for success |
| scores | Raw per-replan failure probabilities in execution order |

Training examples and filesystem paths are excluded. The files support episode ranking and alarm evaluation. They cannot reconstruct attention tensors, environment states or training weights. The separate video examples are qualitative demonstrations and should not be joined to this archive by task alone.

Run `python reproduction/table1_pi05/replay.py` from the repository root. The script opens the test split only after selecting the operating point. It reports the seed-wise rule and the validation and test metrics, then checks the means against Table 1. See [the protocol](../../failure_detector/protocol.py) for tie handling, strict threshold crossings and the replan-index timing convention.

To check archive integrity from this directory, use `shasum -a 256 -c SHA256SUMS`. See [the rights notice](../../NOTICE.md) for the terms covering the scores.
