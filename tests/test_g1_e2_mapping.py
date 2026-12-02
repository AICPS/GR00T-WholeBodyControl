"""Check that added E2 joints cannot shift the pretrained body's joint ordering."""

from types import SimpleNamespace
import unittest

from gear_sonic.envs.env_utils import joint_utils


class G1E2MappingTests(unittest.TestCase):
    def setUp(self):
        joint_utils._body_joint_indices_cache.clear()
        joint_utils._hand_joint_indices_cache.clear()

    def test_e2_mapping_preserves_body_order_in_a_shuffled_articulation(self):
        fingers = [
            f"{side}_{name}_joint"
            for side in ("L", "R")
            for name in (
                "thumb_proximal_yaw", "thumb_proximal_pitch", "thumb_intermediate",
                "thumb_distal", "index_proximal", "index_intermediate",
                "middle_proximal", "middle_intermediate", "ring_proximal",
                "ring_intermediate", "pinky_proximal", "pinky_intermediate",
            )
        ]
        names = list(reversed(joint_utils.G1_ISAACLab_ORDER + fingers))
        robot = SimpleNamespace(joint_names=names, device="cpu")
        body_ids = joint_utils.get_body_joint_indices(robot).tolist()
        hand_ids = joint_utils.get_hand_joint_indices(robot).tolist()
        self.assertEqual([names[i] for i in body_ids], joint_utils.G1_ISAACLab_ORDER)
        self.assertEqual({names[i] for i in hand_ids}, set(fingers))
        self.assertFalse(set(body_ids) & set(hand_ids))
        self.assertEqual(set(body_ids + hand_ids), set(range(53)))

    def test_original_hand_mapping_is_preserved(self):
        names = list(reversed(joint_utils.G1_ISAACLab_ORDER + joint_utils.G1_HAND_JOINTS))
        robot = SimpleNamespace(joint_names=names, device="cpu")
        ids = joint_utils.get_hand_joint_indices(robot).tolist()
        self.assertEqual([names[i] for i in ids], joint_utils.G1_HAND_JOINTS)


if __name__ == "__main__":
    unittest.main()
