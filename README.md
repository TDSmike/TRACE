# TRACE

**Tracking Intra- and Inter-Chunk Evolution via Action-to-Action Attention for VLA Failure Detection**

[Interactive demos](https://tdsmike.github.io/TRACE/#demo) · [Paper](https://arxiv.org/abs/2612.06941) · [π₀.₅ policy](https://huggingface.co/TDSMike/pi05-step20000) · [Getting started](guides/running.md) · [Citation](#citation)

Mingxiang Shen, Tianhao Lyu, Yutong Fu, Yuting Chen, Qingchen Li, Guanglei Ding, Jiajia Chen, Yijia Zhang, Guanghui He, Ningyi Xu

**Can a robot tell when its plan is falling apart?** TRACE monitors the attention between future actions inside a vision-language-action policy. It raises an alarm when failure risk stays high across replans, without querying the policy again.

[![The gripper lifts a mug beside its layer-12 attention map](docs/media/field.jpg)](https://tdsmike.github.io/TRACE/)

**[Watch nine trials across five LIBERO tasks →](https://tdsmike.github.io/TRACE/#demo)**

Compare success and failure, explore all 18 layers, or jump to the first recorded alarm. [Video guide](guides/demonstrations.md)

## Insight · How a plan moves

Imagine a robot reaching for a mug. At first, grasping it is several actions away. As the robot moves closer, the grasp approaches the start of each new action chunk. This shift leaves a visible trace in the policy’s attention.

<p align="center"><a href="docs/media/insight.png"><img src="docs/media/insight.png" width="615" alt="Figure 2. Successful and failed trials with attention maps and blue cluster centers over four replans."></a></p>

In Figure 2, each row and column of the heatmap represents a planned action. The blue dots mark centers of attention. In the successful example they drift toward the upper left as the plan advances. In failures, centers may stall, wander or reverse direction. TRACE learns from the full sequence of maps.

## Method · From plans to alarms

![Figure 3. TRACE architecture from frozen policy to the CNN encoder, causal Transformer and two output heads](docs/media/architecture.png)

1. **Within a chunk**, a CNN encodes action-to-action attention from the frozen policy. It keeps the eight attention heads separate and averages the ten denoising passes.
2. **Across chunks**, a causal Transformer tracks how those patterns evolve using the current and earlier replans.
3. **At each replan**, two heads estimate progress and failure risk. A sustained crossing of the calibrated risk threshold raises an alarm.

The paper reports **542,562 detector parameters** and **0.28 ms of added work per replan** on an RTX 5090, including input preparation. Figures 2 and 3 come from [Shen et al. (2026)](https://arxiv.org/abs/2612.06941), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Results

| Policy | Evaluation | AUC ↑ | bACC ↑ | TWA ↑ |
| --- | --- | ---: | ---: | ---: |
| π₀ | LIBERO-10, unseen | 0.975 | 0.904 | 0.674 |
| π₀.₅ | LIBERO-10, unseen | 0.964 | 0.864 | 0.616 |
| RhinoVLA | LIBERO-10, unseen | 0.966 | 0.859 | 0.629 |
| π₀.₅ | AgiBot, 30 held-out real trajectories | 0.995 | 0.988 | 0.688 |

Reported in Tables 1, 4 and 5. The real robot evaluation uses its own data and protocol. [Compare with baselines →](https://tdsmike.github.io/TRACE/#results)

## Use TRACE

- [Train and deploy](guides/running.md) · [Adapt a new policy](guides/policy-adapter.md) · [CPU example](examples/quickstart.py)
- [LIBERO-10 score archive](reproduction/table1_pi05/) · [Default configuration](configs/default.yaml)

The release contains code for training new detectors, recorded demonstrations and historical scores. The linked π₀.₅ checkpoint is the robot policy. Original TRACE detector weights and raw training maps are not included.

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
