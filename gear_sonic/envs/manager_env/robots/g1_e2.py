"""Connect the custom G1/E2 asset to SONIC's existing 29-joint body policy."""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import EventTermCfg, SceneEntityCfg
import isaaclab.sim as sim_utils

from gear_sonic.envs.env_utils.joint_utils import G1_ISAACLab_ORDER
from gear_sonic.utils.lab_compat import as_torch


def set_e2_hand_limits(robot):
    hand_ids, _ = robot.find_joints("[LR]_.*")
    if len(hand_ids) != 24:
        raise ValueError(f"Expected 24 E2 finger joints, found {len(hand_ids)}")
    # Zero is the coupled open pose, at the actual lower limits. The body's
    # 90% soft-limit margin must not move the fingers away from that pose.
    as_torch(robot.data.soft_joint_pos_limits)[:, hand_ids] = as_torch(
        robot.data.joint_pos_limits
    )[:, hand_ids]
    return hand_ids


def initialize_e2_hands(env, env_ids):
    robot = env.scene["robot"]
    hand_ids = set_e2_hand_limits(robot)
    as_torch(robot.data.default_joint_pos)[:, hand_ids] = 0.0


def configure_e2_robot(robot, usd_path, *, activate_contact_sensors=False):
    robot.spawn = sim_utils.UsdFileCfg(
        usd_path=usd_path,
        activate_contact_sensors=activate_contact_sensors,
        rigid_props=robot.spawn.rigid_props,
    )
    robot.init_state.joint_pos["[LR]_.*"] = 0.0
    # Keep the USD's hand drive gains and passive mimic followers. Body actions
    # leave the hand position targets at their initialized zero values.
    robot.actuators["e2_hands"] = ImplicitActuatorCfg(
        joint_names_expr=["[LR]_.*"], stiffness=None, damping=None
    )


def configure_e2(env_cfg, usd_path):
    configure_e2_robot(env_cfg.scene.robot, usd_path, activate_contact_sensors=True)
    env_cfg.actions.joint_pos.joint_names = list(G1_ISAACLab_ORDER)
    env_cfg.actions.joint_pos.preserve_order = True
    env_cfg.commands.motion.motion_lib_num_dof = len(G1_ISAACLab_ORDER)
    env_cfg.events.initialize_e2_hands = EventTermCfg(func=initialize_e2_hands, mode="startup")
    for group in (env_cfg.observations.policy, env_cfg.observations.critic):
        for term in (group.joint_pos, group.joint_vel):
            term.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=list(G1_ISAACLab_ORDER), preserve_order=True
            )
