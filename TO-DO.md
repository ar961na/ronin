# RoNIN public benchmark handoff

The full course trainer, original recovery service, and upstream baseline service are paused. Keep the 32 unseen recordings sealed until the development protocol is frozen.

1. Restore the public checkpoint bundle and verify its hashes. Follow [REPRODUCTION.md](REPRODUCTION.md) for a new host.
2. Finish the upstream ResNet-18 validation baseline. One of nine epochs completed with validation velocity MSE 0.073798. The checkpoint includes Adam state. Match splits, initialization, alignment, time coverage and scoring when comparing against the new pipeline.
3. Compare stock `game_rv` and gyro-yaw on validation with fixed weights. The fused-training A/B tested a different question.
4. Decide whether the LSTM merits more work after the matched ResNet comparison. The corrected mask improves mean trajectory RMSE in a short probe, and both LSTM arms still trail ResNet direction. If testing another model, run a small validation-only comparison first. Consider a correction conditioned on ResNet velocity direction.
5. Freeze the final recipe, then evaluate on the 32 unseen-subject recordings. Keep the historical paused run and any short validation experiments clearly labeled.
6. Treat Livox Mid-360 as a separate public-data track. The i2Nav-Robot release documents rig IMU and reference navigation data. A standalone adapter check is pending. A paired fusion benchmark still needs synchronized phone and rig IMU streams plus independent reference data.
