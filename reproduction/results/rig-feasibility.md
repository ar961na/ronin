# Public Mid-360 feasibility

The current rig path consumes the Livox Mid-360 built-in accelerometer and gyroscope. It predicts body-frame horizontal velocity and rotates it using a yaw estimate. Point-cloud odometry needs a separate implementation and evaluation.

No verified dataset found supplies all three required streams on the same recordings: phone IMU, Mid-360 IMU and independent reference poses. i2Nav-Robot is a candidate for standalone rig evaluation. It documents MID360 IMU increments in front-right-down axes, GNSS seconds-of-week and navigation ground truth with position, velocity and attitude. Its published sensor contract does not list a phone IMU. OmniLIVS documents PTP-synchronized MID360 data and outdoor RTK reference positions, alongside a separate ADIS IMU. The documented suite does not include a phone.

For a standalone adapter, first verify download terms, per-sequence pose or position coverage, sensor transforms and timestamp convention. Convert angular and velocity increments to rates with measured sample durations. Transform axes and the reference lever arm, check monotonic clocks and quantify alignment over turns. Use disjoint routes. Treat reference-initialized yaw and continuous reference yaw as separate assistance regimes. For fusion, require a synchronized phone motion stream and a calibrated relation between clock domains, plus phone-to-rig extrinsics or a documented time-varying carry model. Compare phone, rig and fusion on identical intervals. No adapter or model was run.

- [i2Nav-Robot sensor and reference contract](https://github.com/i2Nav-WHU/i2Nav-Robot)
- [OmniLIVS sensor suite and synchronization](https://github.com/IF-A-CAT/omni_livs)
