# Connect a new policy

The LIBERO implementation reads attention from the PyTorch action expert in openpi. A different backbone needs its own hook and its own fitted detector. Start by making one policy call with eager attention and inspecting the returned tensors.

## Capture contract

- Identify action query and key indices for the same predicted chunk. In the supplied adapter they occupy the last H positions on both axes. Check this explicitly for your model, including any special or padding tokens.
- At one layer, preserve the post-softmax probabilities over the original key sequence. Slice the action-to-action block without renormalizing it. The resulting shape for one policy query is [denoising steps, heads, H, H].
- Average over denoising steps in FP32. Keep the heads separate. The illustrated mean across heads is for display only. Set `model.in_channels` to the number of captured heads and use a fixed spatial shape within one dataset.
- With batch size one, clear the hook before each replan. Confirm the number of calls, map shape and finite values. An attention backend that discards probabilities needs an alternative implementation. Measure any change in latency and actions from switching backends.
- Save one file per episode. Include the environment step at every replan, final step count and success label. Never pass the outcome, final length or future maps into online inference.

## Fit and calibrate

For ten tasks numbered 0 through 9, follow [the training recipe](../README.md#train-and-evaluate-a-detector). For another task inventory, adapt the partition in `scripts/train.py` and record all split IDs before training. Keep related recordings in the same split. Standardize maps using only the training set. Choose a checkpoint and alarm rule using validation data, then evaluate once on held-out data.

## Observe one episode

The following function accepts an iterable yielding one already denoising-averaged map per replan. It uses the checkpoint's normalization and calibrated rule. The caller owns the robot control loop.

```python
from failure_detector import Detector, checkpoint, resolve_rule

def monitor(path, suite, attention_maps):
    ck = checkpoint.load(path, device="cpu")
    detector = Detector(ck["model"], ck["map_mu"], ck["map_sd"], ck["crop"],
                        **resolve_rule(ck["suite_rules"], suite), device="cpu",
                        cuda_graph=False)
    for index, attention in enumerate(attention_maps):
        output = detector.observe(attention)
        yield index, output, detector.fired()
```

Call `fired()` once per observation because it advances the confirmation counter. Reset the detector before a new episode. Keep the first alarm time even if the signal falls later. The probability reflects the training distribution and can change with a new policy. Validate false alarms, misses and time-to-alarm on the target setup before using the detector in a control decision.
