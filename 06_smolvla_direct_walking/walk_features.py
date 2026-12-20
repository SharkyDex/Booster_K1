"""State features shared by the forward-walk dataset and evaluator."""

import numpy as np

BASE_STATE_WIDTH = 32
FORWARD_SPEED_NAME = "body_forward_speed_mps"
FORWARD_SPEED_STATE_WIDTH = BASE_STATE_WIDTH + 1
BRAKE_SIGNAL_NAME = "brake_requested"
BRAKE_STATE_WIDTH = FORWARD_SPEED_STATE_WIDTH + 1


def forward_speed(qpos, qvel):
    """Project the world-frame free-joint velocity onto the robot's horizontal heading."""
    w, x, y, z = np.moveaxis(qpos[..., 3:7], -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return (qvel[..., 0] * np.cos(yaw) + qvel[..., 1] * np.sin(yaw)).astype(np.float32)


def brake_requested(qpos, qvel, origin, goal, *, minimum_distance, speed_time):
    """Use speed along the command heading to decide when to start braking."""
    w, x, y, z = origin[3:7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    remaining = goal - (qpos[:2] - origin[:2]) @ axis
    forward = qvel[:2] @ axis
    return remaining <= max(minimum_distance, speed_time * forward)
