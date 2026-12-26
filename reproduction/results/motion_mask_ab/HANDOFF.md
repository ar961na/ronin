# Public motion-mask A/B

Matched epochs scored: 2 of 2. Each bounded epoch is 128 Adam updates per arm. See epoch-2.json for paired scores, coverage, training losses and elapsed time. B minus A: {'moving_course_deg': 1.890591298870007, 'drift120_deg': 2.76451388676589, 'trajectory_rmse_m': -11.6389649409812}. This short validation-only probe does not establish a generalization gain or authorize a full retrain.

Across both matched epochs, B lowered trajectory RMSE relative to A, by 12.62 m then 11.64 m. Its initial angular gains reversed in epoch 2, when B had 1.89° higher course MAE and 2.76° higher drift. Both course arms remained well behind the fixed ResNet reference on all three metrics. The change fixes the motion eligibility bug, but these results do not justify another long training run. Keep the original runs paused.

Each model completed 256 Adam updates. Epoch 0 used cached predictions from the same starting checkpoint and fixed ResNet export. ResNet distances, evaluation intervals and initialization were common throughout. Epoch JSON files include per-recording values, coverage and paired differences. Training loss uses different eligible samples in each arm, so compare the held-out metrics when deciding whether to spend more compute.
