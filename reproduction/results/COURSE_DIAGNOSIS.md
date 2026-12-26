# Course LSTM diagnosis

The owner paused training. The trainer and review LaunchAgents are disabled and unloaded. Checkpoint 7 retains the public run's best saved course weights and Adam state. Its SHA-256 is `92c9d67fcb239b4f31d878e1bdad16f36c62e095b6f01a0ac3c457b0add9421b`. Eleven epochs were logged, but epochs after index 7 have no equivalent saved completed-epoch state. The original run and queued early evaluation remain on hold.

## Code findings

The public course label is based on a centered one-second reference displacement, uses a 0.3 m/s threshold and holds its last direction when speed drops below the threshold. The course loss uses a separate, forward one-sample velocity and starts at the first speed at or above 0.1 m/s. All later samples count, including stops. For a window with no qualifying motion, argmax returns index zero and counts the entire window.

Recreating the validation window selection yielded 1,623 windows. Of those, 164 were entirely below 0.1 m/s and still fully counted. Of the 1,565,551 samples eligible for the current direction loss, 348,193 (22.2%) were below 0.3 m/s by the one-sample speed. The two velocity estimators have different smoothing and timing, so that percentage measures the mismatch in supervision rather than the exact number of held labels.

For a controlled correction, derive the motion mask and course label from the same centered displacement. Exclude stopped samples and guard batches with no valid motion. Keep the norm term and the rest of the recipe fixed in the first comparison. Include ResNet-only direction and an unchanged course control. Evaluate on the same validation split before considering a longer training job. A useful follow-up if absolute course is still weak is a small ResNet-conditioned heading correction, with the original velocity direction retained as the fallback.

## Reproduction

Run from the RoNIN root with the existing validation exports and public recordings.

```sh
PYTHONPATH=source:runs/public_full/review .venv/bin/python -B runs/public_full/review/course-reset-probe.py
```

## Saved checkpoint replay

On all 16 validation recordings the two public loaders produced identical input features. Checkpoint 7 was replayed in consecutive 1,000-sample chunks with a fresh hidden state per chunk. The comparison uses the same ResNet distances throughout.

| Direction | Course MAE (°) | 120 s drift (°) | Trajectory RMSE (m) |
|---|---:|---:|---:|
| Saved whole-recording LSTM | 81.67 | 89.76 | 106.93 |
| LSTM with 1,000-sample resets | 82.76 | 89.93 | 62.22 |
| ResNet velocity direction | 13.98 | 18.07 | 10.95 |

The resets changed cumulative trajectory error but slightly worsened course and drift scores. They do not explain the core direction gap. Prioritize a matched motion-label and loss-mask comparison before longer training. [Per-recording replay](course-reset-diagnostic.json)
