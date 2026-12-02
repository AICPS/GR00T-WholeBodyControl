"""Isaac Sim backend for the original SONIC C++ controller and SDK2 DDS bridge."""

import argparse
from pathlib import Path
import time
import traceback

# Kit must start before importing simulation-dependent modules.
import charset_normalizer  # noqa: F401
from isaaclab.app import AppLauncher


def run(args, app):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation

    from gear_sonic.envs.env_utils.joint_utils import G1_ISAACLab_ORDER
    from gear_sonic.envs.manager_env.robots.g1 import (
        G1_CYLINDER_MODEL_12_DEX_CFG,
        G1_ISAACLAB_TO_MUJOCO_DOF,
    )
    from gear_sonic.envs.manager_env.robots.g1_e2 import configure_e2_robot, set_e2_hand_limits
    from gear_sonic.utils.lab_compat import asset_view
    from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import UnitreeSdk2Bridge

    dt = 0.005  # Match the reference SONIC simulator's physics timestep.
    render_interval = 4
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(device=args.device, dt=dt, render_interval=render_interval)
    )
    ground = sim_utils.GroundPlaneCfg()
    ground.func("/World/Ground", ground)
    light = sim_utils.DomeLightCfg(intensity=2000.0)
    light.func("/World/Light", light)

    cfg = G1_CYLINDER_MODEL_12_DEX_CFG.copy()
    cfg.prim_path = "/World/Robot"
    # The body drives get their gains from SONIC once control starts.
    for actuator in cfg.actuators.values():
        actuator.stiffness = 0.0
        actuator.damping = 0.0
    configure_e2_robot(cfg, args.usd)
    robot = Articulation(cfg)
    sim.set_camera_view(eye=(3.0, 3.0, 2.0), target=(0.0, 0.0, 0.7))
    sim.reset()
    data = asset_view(robot).data

    # This upstream permutation maps the Isaac body names into Unitree SDK order.
    sdk_names = [G1_ISAACLab_ORDER[i] for i in G1_ISAACLAB_TO_MUJOCO_DOF]
    body_ids, names = robot.find_joints(sdk_names, preserve_order=True)
    if names != sdk_names or len(body_ids) != 29:
        raise ValueError("Expected the G1's 29 body joints in Unitree SDK order")
    torso_ids, _ = robot.find_bodies("torso_link")
    if len(torso_ids) != 1:
        raise ValueError("Expected one torso_link for the secondary IMU")
    torso = torso_ids[0]

    hand_ids = set_e2_hand_limits(robot)
    target = robot.actuators.target_command
    q0 = data.default_joint_pos.clone()
    q0[:, hand_ids] = 0.0
    standing_targets = q0[0, body_ids].cpu().numpy()
    robot.write_joint_state_to_sim_index(position=q0, velocity=torch.zeros_like(q0))
    target.set_position_index(value=q0)
    robot.reset()
    robot.update(dt)

    ChannelFactoryInitialize(args.dds_domain, "lo")
    bridge = UnitreeSdk2Bridge(
        {"ROBOT_TYPE": "g1_29dof", "NUM_MOTORS": 29, "NUM_HAND_MOTORS": 0, "USE_SENSOR": False}
    )
    # Body PR mode; the bridge's Dex3 topics are not connected to our E2 fingers.
    bridge.low_state.mode_machine = 5
    bridge.low_state.mode_pr = 0
    limits = data.joint_effort_limits[:, body_ids]
    tau = torch.zeros((1, 29), device=robot.device)
    command = None
    command_pending = False
    applied_gains = None
    last_command_time = None
    sim_time = 0.0
    steps = 0
    started = None
    last_report = time.monotonic()
    deadline = last_report
    previous_linear_velocity = data.root_lin_vel_w[0].cpu().numpy().copy()
    acceleration = np.zeros(3)
    Path(args.ready_file).touch()
    print(f"[Isaac DDS] Ready on loopback, domain {args.dds_domain}. Waiting for C++ commands.", flush=True)

    while app.is_running():
        now = time.monotonic()
        with bridge.low_cmd_lock:
            if bridge.new_low_cmd:
                msg = bridge.low_cmd
                if msg.mode_pr != 0:
                    raise ValueError("Only joint-space PR motor commands are supported")
                command = np.array(
                    [[m.q, m.dq, m.kp, m.kd, m.tau, m.mode] for m in msg.motor_cmd[:29]],
                    dtype=np.float32,
                )
                if (
                    not np.isfinite(command).all()
                    or (command[:, 2:4] < 0).any()
                    or not np.isin(command[:, 5], [0, 1]).all()
                ):
                    raise ValueError("Received invalid motor targets/gains")
                # SONIC sends a one-shot damping command when it exits. Stop
                # stepping before the adapter can hold that command in simulation.
                if np.all(command == (0, 0, 0, 8, 0, 1)):
                    print("[Isaac DDS] SONIC shutdown command received; stopping physics.", flush=True)
                    return
                bridge.new_low_cmd = False
                command_pending = True
                last_command_time = now
        if last_command_time is not None and now - last_command_time > 1.0:
            raise RuntimeError("DDS motor commands stopped for over one second; stopping simulation")

        root_pose = data.root_link_pose_w[0].cpu().numpy()
        linear_velocity = data.root_lin_vel_w[0].cpu().numpy()
        root_angular_velocity = data.root_ang_vel_b[0].cpu().numpy()
        torso_quat = data.body_link_quat_w[0, torso].cpu().numpy()
        if not np.isfinite(torso_quat).all() or not np.any(torso_quat):
            raise RuntimeError(f"Invalid PhysX torso orientation after {sim_time:.3f}s of physics")
        torso_angular_velocity = Rotation.from_quat(torso_quat, scalar_first=True).inv().apply(
            data.body_link_ang_vel_w[0, torso].cpu().numpy()
        )
        q = data.joint_pos[:, body_ids]
        dq = data.joint_vel[:, body_ids]
        if not all(torch.isfinite(v).all().item() for v in (q, dq, data.root_link_pose_w)):
            raise RuntimeError("Non-finite robot state; stopping simulation")
        bridge.PublishLowState({
            "body_q": q[0].cpu().numpy(),
            "body_dq": dq[0].cpu().numpy(),
            "body_ddq": data.joint_acc[0, body_ids].cpu().numpy(),
            "body_tau_est": tau[0].cpu().numpy(),
            "floating_base_pose": root_pose,
            "floating_base_vel": np.concatenate((linear_velocity, root_angular_velocity)),
            "floating_base_acc": np.concatenate((acceleration, np.zeros(3))),
            "secondary_imu_quat": torso_quat,
            "secondary_imu_vel": np.concatenate((np.zeros(3), torso_angular_velocity)),
            "time": sim_time,
        })

        # SONIC's INIT and WAIT_FOR_CONTROL commands hold the configured default pose.
        # Keep publishing it until the policy sends a different target after the operator starts control.
        holding_initial_pose = started is None and command is not None and (
            np.allclose(command[:, 0], standing_targets, atol=1e-4, rtol=0)
            and not np.any(command[:, [1, 4]])
        )
        if command is None or holding_initial_pose:
            if args.stream and now - last_report >= 0.05:
                sim.render()
                last_report = now
        else:
            if started is None:
                started = now
                deadline = now
                print("[Isaac DDS] Receiving commands; physics started.", flush=True)
            if command_pending:
                position, velocity, kp, kd, feedforward, enabled = torch.as_tensor(
                    command.T.copy(), device=robot.device
                ).split(1)
                gains = torch.cat((kp * enabled, kd * enabled))
                if applied_gains is None or not torch.equal(gains, applied_gains):
                    robot.write_joint_stiffness_to_sim_index(stiffness=gains[0:1], joint_ids=body_ids)
                    robot.write_joint_damping_to_sim_index(damping=gains[1:2], joint_ids=body_ids)
                    applied_gains = gains
                feedforward = torch.clamp(feedforward * enabled, min=-limits, max=limits)
                target.set_position_index(value=position, joint_ids=body_ids)
                target.set_velocity_index(value=velocity, joint_ids=body_ids)
                target.set_effort_index(value=feedforward, joint_ids=body_ids)
                robot.write_data_to_sim()
                command_pending = False
            # DDS expects an effort estimate. PhysX solves the actual PD effort internally.
            tau = torch.clamp(
                feedforward + applied_gains[0] * (position - q) + applied_gains[1] * (velocity - dq),
                min=-limits,
                max=limits,
            )
            render = args.stream and (steps + 1) % render_interval == 0
            sim.step(render=render)
            robot.update(dt)
            sim_time += dt
            steps += 1
            new_velocity = data.root_lin_vel_w[0].cpu().numpy().copy()
            acceleration = (new_velocity - previous_linear_velocity) / dt
            previous_linear_velocity = new_velocity
            if render:
                pos = data.root_link_pos_w[0].cpu().numpy()
                sim.set_camera_view(eye=tuple(pos + [3, 3, 1.3]), target=tuple(pos))
            if now - last_report >= 5.0:
                rtf = sim_time / max(time.monotonic() - started, dt)
                print(f"[Isaac DDS] sim={sim_time:.1f}s, real-time factor={rtf:.2f}", flush=True)
                last_report = now

        # The original C++ controller runs on wall time. Do not run physics faster
        # than real time; report slow execution instead of silently changing dt.
        deadline += dt
        time.sleep(max(0.0, deadline - time.monotonic()))
        if time.monotonic() - deadline > dt:
            deadline = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usd", required=True)
    parser.add_argument("--dds-domain", type=int, required=True)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--stream", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    launcher = AppLauncher(args)
    exit_code = 0
    try:
        run(args, launcher.app)
    except Exception:
        # Kit can terminate the process before Python prints an uncaught exception.
        traceback.print_exc()
        exit_code = 1
    finally:
        Path(args.ready_file).unlink(missing_ok=True)
        launcher.app.close(exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
