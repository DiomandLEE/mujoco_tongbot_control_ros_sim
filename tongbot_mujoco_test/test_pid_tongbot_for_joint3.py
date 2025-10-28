import numpy as np
import mujoco
import mujoco.viewer
import time
import csv
import matplotlib.pyplot as plt

#? 这应该是一个中间文件，反正运行的时候是报错的，主要原因是没有claw_free_4这个关节

# 加载模型
model = mujoco.MjModel.from_xml_path('scence.xml')
data = mujoco.MjData(model)

# 获取关节索引
# 底盘关节
base_joints = ["claw_free_1", "claw_free_2", "claw_free_4", "claw_free_3"]
base_joint_ids = [model.joint(name).id for name in base_joints]

# 机械臂关节
arm_joints = [f"joint_{i}" for i in range(1, 8)]
arm_joint_ids = [model.joint(name).id for name in arm_joints]

# 底盘执行器 (速度控制)
base_actuator_names = ["claw_free_1", "claw_free_2", "claw_free_3"]
base_actuator_ids = [model.actuator(name).id for name in base_actuator_names]

# 机械臂执行器 (力矩控制)
arm_actuator_names = [f"joint_t{i}" for i in range(1, 8)]
arm_actuator_ids = [model.actuator(name).id for name in arm_actuator_names]

print(f"底盘关节索引: {base_joint_ids}")
print(f"机械臂关节索引: {arm_joint_ids}")
print(f"底盘执行器索引: {base_actuator_ids}")
print(f"机械臂执行器索引: {arm_actuator_ids}")

# 读取CSV轨迹
trajectory = []
with open('test.csv', 'r') as f:
    reader = csv.reader(f)
    next(reader)  # 跳过标题行
    for row in reader:
        trajectory.append([float(x) for x in row[3:10]])  # 第4-10列是关节位置

trajectory = np.array(trajectory)
n_steps = len(trajectory)

# 计算期望速度 (前向差分)
dt = 0.01  # 100Hz控制频率
desired_pos = trajectory
desired_vel = np.zeros_like(desired_pos)
desired_vel[:-1] = (desired_pos[1:] - desired_pos[:-1]) / dt
desired_vel[-1] = desired_vel[-2]  # 最后一点使用前一时刻速度

# PD控制参数 (仅机械臂)
Kp = 2000 * np.ones(7)  # 比例增益
Kd = 100 * np.ones(7)    # 微分增益

# 存储记录
actual_positions = np.zeros((n_steps, 7))
errors = np.zeros((n_steps, 7))
base_positions = np.zeros((n_steps, 4))

# 创建查看器
with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()

    for i in range(n_steps):
        # 1. 设置目标 (机械臂部分)
        target_q_arm = desired_pos[i]
        target_qd_arm = desired_vel[i]

        # 2. 获取当前状态
        current_q = data.qpos.copy()
        current_qd = data.qvel.copy()

        # 3. 分离底盘和机械臂状态
        current_q_base = current_q[base_joint_ids]
        current_qd_base = current_qd[base_joint_ids]
        current_q_arm = current_q[arm_joint_ids]
        current_qd_arm = current_qd[arm_joint_ids]

        # 4. 仅对机械臂计算PD控制
        error_arm = target_q_arm - current_q_arm
        error_deriv_arm = target_qd_arm - current_qd_arm
        qdd_des_arm = Kp * error_arm + Kd * error_deriv_arm

        # 5. 设置整个系统的期望加速度
        # 底盘期望加速度设为0 (速度控制)
        # 机械臂使用PD计算出的期望加速度
        data.qacc[:] = 0  # 全部初始化为0

        # 设置机械臂关节的期望加速度
        for idx, joint_id in enumerate(arm_joint_ids):
            data.qacc[joint_id] = qdd_des_arm[idx]

        # 6. 逆动力学计算
        mujoco.mj_inverse(model, data)

        # 7. 应用控制
        # 底盘 - 速度控制 (这里设为0，可根据需要修改)
        base_vel_target = np.zeros(3)  # 底盘目标速度
        for idx, act_id in enumerate(base_actuator_ids):
            data.ctrl[act_id] = base_vel_target[idx]

        # 机械臂 - 力矩控制
        for idx, joint_id in enumerate(arm_joint_ids):
            act_id = arm_actuator_ids[idx]
            data.ctrl[act_id] = data.qfrc_inverse[joint_id]

        # 8. 记录数据
        actual_positions[i] = current_q_arm
        errors[i] = error_arm
        base_positions[i] = current_q_base

        # 9. 步进仿真
        mujoco.mj_step(model, data)
        viewer.sync()

        # 10. 实时控制
        elapsed = time.time() - start_time
        sleep_time = (i * dt) - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

# 转换为角度
RAD2DEG = 180 / np.pi
desired_deg = desired_pos * RAD2DEG
actual_deg = actual_positions * RAD2DEG
errors_deg = errors * RAD2DEG

# 绘制机械臂结果
plt.figure(figsize=(15, 20))
time_axis = np.arange(n_steps) * dt

# 机械臂关节位置
for j in range(7):
    plt.subplot(9, 1, j+1)
    plt.plot(time_axis, desired_deg[:, j], 'r-', label=f'Desired Joint {j+1}')
    plt.plot(time_axis, actual_deg[:, j], 'b-', label=f'Actual Joint {j+1}')
    plt.ylabel(f'Joint {j+1} (deg)')
    plt.legend()
    plt.grid(True)

# 机械臂关节误差
plt.subplot(9, 1, 8)
for j in range(7):
    plt.plot(time_axis, errors_deg[:, j], label=f'Joint {j+1}')
plt.ylabel('Arm Error (deg)')
plt.legend()
plt.grid(True)

# 底盘位置
plt.subplot(9, 1, 9)
for j in range(4):
    plt.plot(time_axis, base_positions[:, j], label=f'Base Joint {base_joints[j]}')
plt.xlabel('Time (s)')
plt.ylabel('Base Position (m/rad)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('mujoco_dynamics_results.png')
plt.show()