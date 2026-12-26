# Public RoNIN development results

This is a public-data development snapshot. The split uses 72 training recordings, 16 validation recordings and 32 unseen-test recordings. The unseen split has no scores in this report.

## Validation checkpoints

| Predictor | Course MAE (°) | 120 s drift (°) | Trajectory RMSE (m) |
|---|---:|---:|---:|
| Gyro-yaw ResNet direction | 13.98 | 18.07 | 10.95 |
| Course LSTM checkpoint 3 | 90.41 | 93.47 | 211.98 |
| Course LSTM checkpoint 7 | 81.67 | 89.76 | 106.93 |
| ResNet + course checkpoint 7 | 41.67 | 57.82 | 66.59 |

All rows use common ResNet distances. The course networks in this table precede drift fine-tuning. The stock upstream ResNet run is a separate baseline and has no trajectory comparison yet. See [per-recording validation metrics](reproduction/results/public_validation/metrics.json).

## Controlled probes

Each A/B used two matched bounded epochs of 128 updates per arm on public training windows. All scores use the same 16 validation recordings. Deltas are B minus A.

| Experiment | B compared with A | Epoch | Course MAE (°) | 120 s drift (°) | RMSE (m) |
|---|---|---:|---:|---:|---:|
| Motion mask | Corrected vs legacy | 1 | −0.97 | −2.14 | −12.62 |
| Motion mask | Corrected vs legacy | 2 | +1.89 | +2.76 | −11.64 |
| Training frame | Fused vs gyro-yaw | 1 | −0.14 | +3.11 | +29.01 |
| Training frame | Fused vs gyro-yaw | 2 | +1.75 | +4.55 | +21.19 |

The motion fix excluded stopped samples using the same centered displacement as the target. It improved average trajectory error in both probes, with mixed angular results. The fused-frame probe used a common gyro-trained warm start and gyro-yaw inference in both primary arms. The tested fused training configuration increased drift and trajectory RMSE. These are development results from single short runs. [Motion A/B](reproduction/results/motion_mask_ab/HANDOFF.md) · [Frame A/B](reproduction/results/fused_frame_ab/HANDOFF.md)

## Pause state

The gyro-yaw ResNet finished nine epochs with best validation MSE 0.049701. The course run recorded 11 completed epochs and its best recoverable state is checkpoint index 7, with validation loss 1.180419 and Adam state. The upstream ResNet baseline finished one epoch with validation MSE 0.073798 and saved checkpoint index 0. The stopped jobs did not finish drift fine-tuning or unseen evaluation. [Upstream log](reproduction/results/upstream_resnet_comparison/training.log) · [Course diagnosis](reproduction/results/COURSE_DIAGNOSIS.md)
