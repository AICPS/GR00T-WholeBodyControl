"""Isaac Lab math with SONIC's existing WXYZ quaternion convention."""

from isaaclab.utils import math as _math

from .lab_compat import as_torch, from_native_quat, to_native_quat


def __getattr__(name):
    return getattr(_math, name)


def quat_apply(quat, vec):
    return _math.quat_apply(to_native_quat(quat), as_torch(vec))


def quat_apply_inverse(quat, vec):
    return _math.quat_apply_inverse(to_native_quat(quat), as_torch(vec))


def quat_rotate_inverse(quat, vec):
    return quat_apply_inverse(quat, vec)


def quat_apply_yaw(quat, vec):
    return _math.quat_apply_yaw(to_native_quat(quat), as_torch(vec))


def quat_mul(q1, q2):
    return from_native_quat(_math.quat_mul(to_native_quat(q1), to_native_quat(q2)))


def quat_inv(quat):
    return from_native_quat(_math.quat_inv(to_native_quat(quat)))


def quat_conjugate(quat):
    return from_native_quat(_math.quat_conjugate(to_native_quat(quat)))


def quat_from_euler_xyz(roll, pitch, yaw):
    return from_native_quat(_math.quat_from_euler_xyz(roll, pitch, yaw))


def matrix_from_quat(quat):
    return _math.matrix_from_quat(to_native_quat(quat))


def axis_angle_from_quat(quat, eps=1.0e-6):
    return _math.axis_angle_from_quat(to_native_quat(quat), eps)


def quat_error_magnitude(q1, q2):
    return _math.quat_error_magnitude(to_native_quat(q1), to_native_quat(q2))


def subtract_frame_transforms(t01, q01, t02=None, q02=None):
    pos, quat = _math.subtract_frame_transforms(
        as_torch(t01), to_native_quat(q01),
        as_torch(t02) if t02 is not None else None,
        to_native_quat(q02) if q02 is not None else None,
    )
    return pos, from_native_quat(quat)
