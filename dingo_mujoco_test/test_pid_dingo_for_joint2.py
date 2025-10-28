#!/usr/bin/env python3
import time
import numpy as np
import csv
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt

import pdb  # 添加调试器导入

# 早期的前馈PID控制代码，整体的代码是比较简洁的，也是一开始先到一个初始位置，但是使用的是mj_forward

# --- User settings ---
MODEL_XML = 'scence.xml'
CSV_PATH = 'test.csv'
DT = 0.01  # control timestep
PAUSE_DURATION = 2.0  # seconds before start

# PID gains for each joint [x, y, yaw]
KP = np.array([50.0, 50.0, 30.0])
KI = np.array([5.0, 5.0, 3.0])
KD = np.array([1.0, 1.0, 0.5])

# Joint names in the XML
JOINT_NAMES = ['claw_free_1',  # slide x
               'claw_free_2',  # slide y
               'claw_free_3']  # hinge yaw

# --- Load trajectory from CSV ---
traj = []
with open(CSV_PATH, 'r') as f:
    reader = csv.reader(f)
    for row in reader:
        # each row: x, y, yaw
        traj.append([float(row[0]), float(row[1]), float(row[2])])
traj = np.array(traj)
n_steps = traj.shape[0]

# compute desired velocities by finite difference
vel_des = np.zeros_like(traj)
vel_des[1:] = (traj[1:] - traj[:-1]) / DT
vel_des[0] = np.zeros(3)

# --- Initialize MuJoCo model and data ---
model = mujoco.MjModel.from_xml_path(MODEL_XML)
data = mujoco.MjData(model)
viewer = mujoco.viewer.launch_passive(model, data)

# get qpos/qvel addresses for our joints
# qpos_addr = [model.joint_qposadr[model.joint_name2id[j]] for j in JOINT_NAMES]
# qvel_addr = [model.joint_qveladr[model.joint_name2id[j]] for j in JOINT_NAMES]
qpos_addr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINT_NAMES]
qvel_addr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINT_NAMES]

# --- Set initial pose ---
for i, joint_idx in enumerate(qpos_addr):
    data.qpos[joint_idx] = traj[0, i]
mujoco.mj_forward(model, data)
# render initial pose
viewer.sync()
# pause
t0 = time.time()
while time.time() - t0 < PAUSE_DURATION:
    mujoco.mj_step(model, data)
    viewer.sync()
    time.sleep(DT)

# record arrays
time_log = []
pos_des_log = []
pos_act_log = []
vel_des_log = []
vel_act_log = []

# PID state
integral = np.zeros(3)
prev_err = np.zeros(3)

print("Starting control...")
try:
    for k in range(n_steps):
        t = k * DT
        # desired
        qpos_target = traj[k]
        qvel_target = vel_des[k]
        # actual
        qpos_act = np.array([data.qpos[idx] for idx in qpos_addr])
        qvel_act = np.array([data.qvel[idx] for idx in qvel_addr])

        # PID on velocity error
        err = qvel_target - qvel_act
        integral += err * DT
        derivative = (err - prev_err) / DT
        prev_err = err
        ctrl_fb = KP * err + KI * integral + KD * derivative
        # total control = feedforward desired velocity + feedback
        ctrl = qvel_target + ctrl_fb

        # send to actuators
        for ui, joint in enumerate(JOINT_NAMES):
            # data.ctrl[model.actuator_name2id[joint]] = ctrl[ui]
            act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint)
            #? 这里的问题，我之前应该是将joint和acuator的名称设置为相同的名称了，所以这里找不到这个actuator
            data.ctrl[act_id] = ctrl[ui]
            pdb.set_trace()  # 在第250行左右添加断点

        # step
        mujoco.mj_step(model, data)
        viewer.sync()

        # record
        time_log.append(t)
        pos_des_log.append(qpos_target.copy())
        pos_act_log.append(qpos_act.copy())
        vel_des_log.append(qvel_target.copy())
        vel_act_log.append(qvel_act.copy())

        # maintain real time
        time.sleep(DT)

except KeyboardInterrupt:
    print("Simulation interrupted by user.")

# --- Close viewer ---
viewer.close()

# --- Convert logs to arrays ---
time_log = np.array(time_log)
pos_des_log = np.array(pos_des_log)
pos_act_log = np.array(pos_act_log)
vel_des_log = np.array(vel_des_log)
vel_act_log = np.array(vel_act_log)

# --- Plotting ---
# positions
for i, name in enumerate(['x', 'y', 'yaw']):
    plt.figure()
    plt.plot(time_log, pos_des_log[:, i], label='des_' + name)
    plt.plot(time_log, pos_act_log[:, i], label='act_' + name)
    plt.xlabel('Time (s)')
    plt.ylabel(name)
    plt.legend()
    plt.title(f'Position {name}')
    plt.savefig(f'pos_{name}.png')

# velocities
for i, name in enumerate(['x', 'y', 'yaw']):
    plt.figure()
    plt.plot(time_log, vel_des_log[:, i], label='des_' + name)
    plt.plot(time_log, vel_act_log[:, i], label='act_' + name)
    plt.xlabel('Time (s)')
    plt.ylabel(name + '_vel')
    plt.legend()
    plt.title(f'Velocity {name}')
    plt.savefig(f'vel_{name}.png')

print("Plots saved to current directory.")
