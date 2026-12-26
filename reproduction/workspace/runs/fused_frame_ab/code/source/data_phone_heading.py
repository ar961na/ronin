from os import path as osp

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from data_glob_speed import GlobSpeedSequence

FS = 200.0

def centered_course_motion(pos, min_speed=0.3):
    """Return one-second centered XY velocity and course-label eligibility."""
    half = int(FS / 2)
    velocity = np.zeros_like(pos[:, :2])
    velocity[half:-half] = (pos[2 * half:, :2] - pos[:-2 * half, :2]) * FS / (2 * half)
    return velocity, np.linalg.norm(velocity, axis=1) > min_speed


def course_target(pos, min_speed=0.3):
    """Course azimuth, held while slower than the target speed threshold."""
    v, moving = centered_course_motion(pos, min_speed)
    idx = np.where(moving, np.arange(len(v)), 0)
    np.maximum.accumulate(idx, out=idx)
    first = int(np.argmax(moving))
    idx[:first] = first
    return np.arctan2(v[idx, 0], v[idx, 1])

class PublicGyroYawSpeedSequence(GlobSpeedSequence):
    """Calibrated RoNIN features in the reference tracking frame with gyro-derived yaw."""

    def load(self, data_path):
        self.grv_only = True
        super().load(data_path)
        with h5py.File(osp.join(data_path, 'data.hdf5'), 'r') as data:
            grv = data['synced/game_rv'][:]
            gyro = data['synced/gyro'][:]
            ts = data['synced/time'][:]
            rotation = Rotation.from_quat(np.roll(grv, -1, axis=1))
            delta = (rotation[1:] * rotation[:-1].inv()).as_rotvec()[:, 2]
            integrated = rotation[:-1].apply(gyro[:-1])[:, 2] * np.diff(ts)
            correction = np.concatenate([[0.0], np.cumsum(integrated - delta)])
            corrected = Rotation.from_euler('z', correction[:, None]) * rotation
            initial_pose = Rotation.from_quat(np.roll(data['pose/tango_ori'][0], -1))
        calibration = Rotation.from_quat(np.roll(self.info['start_calibration'], -1))
        alignment = initial_pose * calibration * corrected[0].inv()
        start = self.info.get('start_frame', 0)
        orientation = alignment * corrected[start:]
        original = Rotation.from_quat(np.roll(self.orientations, -1, axis=1))
        correction = orientation * original.inv()
        self.features = np.column_stack((correction.apply(self.features[:, :3]),
                                         correction.apply(self.features[:, 3:])))
        self.orientations = np.roll(orientation.as_quat(), 1, axis=1)

class PublicCourseSequence(PublicGyroYawSpeedSequence):
    aux_dim = 2

    def load(self, data_path):
        super().load(data_path)
        self.velocities = self.targets
        azimuth = course_target(self.gt_pos)
        self.targets = np.column_stack((np.sin(azimuth), np.cos(azimuth)))

    def get_aux(self):
        return self.velocities


def anchored_fused_orientation(game_wxyz, rv_wxyz, ts, tau=60.0):
    """Game rotation vector with causal relative yaw correction and zero initial correction."""
    game = Rotation.from_quat(np.roll(game_wxyz, -1, axis=1))
    rv = Rotation.from_quat(np.roll(rv_wxyz, -1, axis=1))
    relative = (rv * game.inv()).as_matrix()
    yaw = np.unwrap(np.arctan2(relative[:, 1, 0], relative[:, 0, 0]))
    alpha = np.clip(np.diff(ts) / tau, 0, 1)
    correction = np.zeros(len(ts))
    for k, weight in enumerate(alpha, 1):
        error = (yaw[k] - correction[k-1] + np.pi) % (2 * np.pi) - np.pi
        correction[k] = correction[k-1] + weight * error
    return Rotation.from_euler('z', correction) * game


def fused_features_from_gyro(features, folder, frame, calibration_wxyz):
    """Rotate already-calibrated gyro-frame features into the matched fused frame."""
    with h5py.File(osp.join(folder, 'data.hdf5'), 'r') as data:
        grv = data['synced/game_rv'][:]
        gyro = data['synced/gyro'][:]
        ts = data['synced/time'][:]
        game = Rotation.from_quat(np.roll(grv, -1, axis=1))
        delta = (game[1:] * game[:-1].inv()).as_rotvec()[:, 2]
        integrated = game[:-1].apply(gyro[:-1])[:, 2] * np.diff(ts)
        correction = np.concatenate([[0.0], np.cumsum(integrated-delta)])
        gyr = Rotation.from_euler('z', correction) * game
        fused = anchored_fused_orientation(grv, data['synced/rv'][:], ts)
        initial = Rotation.from_quat(np.roll(data['pose/tango_ori'][0], -1))
    alignment = initial * Rotation.from_quat(np.roll(calibration_wxyz, -1)) * game[0].inv()
    if (fused[0] * gyr[0].inv()).magnitude() > 1e-10:
        raise ValueError('Public initial yaw anchors differ')
    end = frame + len(features)
    change = alignment * fused[frame:end] * gyr[frame:end].inv() * alignment.inv()
    return np.column_stack((change.apply(features[:, :3]), change.apply(features[:, 3:]))).astype(np.float32)
