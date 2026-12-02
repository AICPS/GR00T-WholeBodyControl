"""Physical rotation and simulation-boundary checks; no simulator is started."""

import math
from types import SimpleNamespace
import unittest

import torch

from gear_sonic.utils import lab_math
from gear_sonic.utils.lab_compat import LAB3, asset_view


class LabCompatibilityTests(unittest.TestCase):
    def test_yaw_rotates_x_to_y_and_inverse_restores_x(self):
        zero = torch.zeros(1)
        q = lab_math.quat_from_euler_xyz(zero, zero, torch.tensor([math.pi / 2]))
        x = torch.tensor([[1.0, 0.0, 0.0]])
        y = torch.tensor([[0.0, 1.0, 0.0]])
        torch.testing.assert_close(lab_math.quat_apply(q, x), y, atol=1e-6, rtol=0)
        torch.testing.assert_close(lab_math.quat_apply_inverse(q, y), x, atol=1e-6, rtol=0)
        identity = lab_math.quat_mul(q, lab_math.quat_inv(q))
        torch.testing.assert_close(identity, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))

    def test_frame_subtraction_removes_translation_and_rotation(self):
        q = torch.tensor([[2**-0.5, 0.0, 0.0, 2**-0.5]])
        p = torch.tensor([[3.0, 4.0, 5.0]])
        local_p, local_q = lab_math.subtract_frame_transforms(p, q, p, q)
        torch.testing.assert_close(local_p, torch.zeros_like(p))
        torch.testing.assert_close(local_q, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))

    @unittest.skipUnless(LAB3, "Lab 3 simulation boundary")
    def test_root_state_write_converts_orientation_only_and_skips_empty_batch(self):
        class NativeAsset:
            data = SimpleNamespace()

            def write_root_state_to_sim(self, state, env_ids=None):
                self.written = state

        native = NativeAsset()
        view = asset_view(native)
        state = torch.tensor([[1., 2., 3., 0.5, 0.5, -0.5, 0.5, 4., 5., 6., 7., 8., 9.]])
        original = state.clone()
        view.write_root_state_to_sim(state)
        torch.testing.assert_close(native.written[:, :3], original[:, :3])
        torch.testing.assert_close(native.written[:, 3:7], torch.tensor([[0.5, -0.5, 0.5, 0.5]]))
        torch.testing.assert_close(native.written[:, 7:], original[:, 7:])
        torch.testing.assert_close(state, original)
        native.written = None
        view.write_root_state_to_sim(state[:0])
        self.assertIsNone(native.written)

    @unittest.skipUnless(LAB3, "Lab 3 simulation boundary")
    def test_data_view_reads_wxyz_without_changing_native_orientation(self):
        native_quat = torch.tensor([[0.5, -0.5, 0.5, 0.5]])
        native = SimpleNamespace(data=SimpleNamespace(root_quat_w=native_quat))
        torch.testing.assert_close(
            asset_view(native).data.root_quat_w, torch.tensor([[0.5, 0.5, -0.5, 0.5]])
        )
        torch.testing.assert_close(native.data.root_quat_w, native_quat)


if __name__ == "__main__":
    unittest.main()
