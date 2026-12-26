# Public training-frame A/B

Matched epochs scored: 2 of 2. Each bounded epoch is 128 Adam updates per arm. See epoch-2.json for paired scores, coverage, training losses and elapsed time. B minus A: {'moving_course_deg': 1.7451693088996496, 'drift120_deg': 4.552785494343343, 'trajectory_rmse_m': 21.186048097643678}. This short validation-only probe does not establish a generalization gain or authorize a full retrain.

Both arms completed 256 updates with the corrected motion mask and the same gyro-trained warm start. Primary inference was gyro-yaw for both. Fused training increased drift and trajectory RMSE after both matched epochs. After epoch 2 it also increased course MAE. Retain the gyro-yaw configuration for the current public phone path. The short validation-only experiment does not establish how training from scratch or a different inference frame would perform. Full training, recovery, early benchmark and unseen scoring stayed paused.

Secondary diagnostic with fused inference for both arms. Fused-minus-gyro training differences were -2.54° course MAE, +2.79° drift and +33.55 m RMSE. The first diagnostic launch failed on a missing import. After correcting that import, the diagnostic completed against the saved epoch-2 checkpoints. See fused-inference-epoch-2.json.
