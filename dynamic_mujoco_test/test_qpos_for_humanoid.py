import numpy as np
import matplotlib.pyplot as plt
import csv
import mujoco
import time
import mujoco.viewer

import pdb  # 添加调试器导入

#? 这个代码的主要目的是实现一个控制动态障碍物移动的代码
#? 我在xml文件给动态障碍物添加了两个关节，分别是x_translation和y_translation
#? 区别于test_pid_for_humaniod.py
#? 这里是直接将期望位置和速度，作为qpos和qvel,来避免PID控制，然后将读取当前速度的代码移动到了下面，防止输出的速度不对

# 读取CSV轨迹文件（只读x, y两列）

def read_trajectory_csv(filename):
    positions = []
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if row:  # 跳过空行
                x = float(row[0])
                y = float(row[1])
                positions.append([x, y])
    return np.array(positions)

# 计算期望速度（使用中心差分）


def compute_velocities(positions, dt):
    n = len(positions)
    velocities = np.zeros((n, 2))
    if n > 1:
        velocities[0] = (positions[1] - positions[0]) / dt
        for i in range(1, n-1):
            velocities[i] = (positions[i+1] - positions[i-1]) / (2 * dt)
        velocities[-1] = (positions[-1] - positions[-2]) / dt
    return velocities

# 主函数


def main():
    dt = 0.01  # 控制周期 (10ms)
    pause_duration = 2.0  # 初始暂停时间 (秒)
    Kp = np.array([0, 0])  # PID比例增益 (x, y)
    Ki = np.array([0, 0])    # 积分增益
    Kd = np.array([0, 0])    # 微分增益

    # 加载模型
    model = mujoco.MjModel.from_xml_path('humanoid/humanoid.xml')
    data = mujoco.MjData(model)
    model.opt.timestep = dt

    # 获取关节ID（只取x/y）
    joint_names = ['x_translation', 'y_translation']
    joint_ids = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    qpos_adrs = [model.jnt_qposadr[jid] for jid in joint_ids]
    qvel_adrs = [model.jnt_dofadr[jid] for jid in joint_ids]

    # 读取轨迹文件（只含x, y）
    trajectory = read_trajectory_csv('test.csv')
    if len(trajectory) == 0:
        print("Error: Trajectory file is empty!")
        return

    # 计算期望速度
    desired_velocities = compute_velocities(trajectory, dt)

    # 初始化记录器
    times = []
    actual_positions = []
    actual_velocities = []
    desired_positions_list = []
    desired_velocities_list = []
    control_signals = []
    position_errors = []

    # 初始化误差积分
    integral_error = np.zeros(2)
    prev_error = np.zeros(2)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20

            # 第一阶段：移动到初始位置并暂停
            initial_pos = trajectory[0]
            data.qpos[qpos_adrs] = initial_pos
            data.qvel[qvel_adrs] = [0, 0]
            mujoco.mj_step(model, data)
            viewer.sync()

            print(
                f"Moving to initial position and pausing for {pause_duration} seconds...")
            start_time = time.time()
            while time.time() - start_time < pause_duration:
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)

            # 第二阶段：轨迹跟踪
            print("Starting trajectory tracking...")
            sim_time = 0.0
            traj_index = 0
            while viewer.is_running() and traj_index < len(trajectory):
                current_pos = data.qpos[qpos_adrs]
                # current_vel = data.qvel[qvel_adrs]  #? 修改不在这里读取，动态障碍物的速度
                desired_pos = trajectory[traj_index]
                desired_vel = desired_velocities[traj_index]
                error = desired_pos - current_pos
                position_errors.append(error.copy())

                # # PID控制（带前馈）
                # integral_error += error * dt
                # derivative = (error - prev_error) / dt
                # control = Kp * error + Ki * integral_error + Kd * derivative + desired_vel
                # prev_error = error.copy()

                # # 设置控制信号（假设ctrl[0]和ctrl[1]分别为x/y）
                # data.ctrl[0] = control[0]
                # data.ctrl[1] = control[1]

                #! 这里改为直接将期望位置和速度，作为qpos和qvel,来避免PID控制
                data.qpos[qpos_adrs] = desired_pos
                data.qvel[qvel_adrs] = [0.2,0.2] # desired_vel
                #! 这里将控制信号放大，测试直接给qpos和qvel，在经过mj_step后，qvel会变小，并且qpos也不会完全等于当前pos-vel*dt
                control = desired_vel.copy()
                current_vel = data.qvel[qvel_adrs] #? 修改在这里读取当前速度

                # 记录数据
                times.append(sim_time)
                actual_positions.append(current_pos.copy())
                actual_velocities.append(current_vel.copy())
                desired_positions_list.append(desired_pos.copy())
                desired_velocities_list.append(desired_vel.copy())
                control_signals.append(control.copy())

                #测试
                print(f"prev: {data.qpos[qpos_adrs]}, prev: {data.qvel[qvel_adrs]}")
                mujoco.mj_step(model, data)
                viewer.sync()
                print(f"after: {data.qpos[qpos_adrs]}, after: {data.qvel[qvel_adrs]}")
                # pdb.set_trace()
                sim_time += dt
                traj_index += 1
                time.sleep(max(0, dt - (time.time() - start_time) % dt))
                print(f"after——dt: {data.qpos[qpos_adrs]}, after: {data.qvel[qvel_adrs]}")
                pdb.set_trace()

            print("Trajectory completed. Press Ctrl+C to exit...")
            while viewer.is_running():
                data.ctrl[0:2] = 0
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)

    except KeyboardInterrupt:
        print("Simulation interrupted by user")

    finally:
        times = np.array(times)
        actual_positions = np.array(actual_positions)
        actual_velocities = np.array(actual_velocities)
        desired_positions = np.array(desired_positions_list)
        desired_velocities = np.array(desired_velocities_list)
        control_signals = np.array(control_signals)
        position_errors = np.array(position_errors)

        m_to_cm = 100  # 米转厘米

        fig, axs = plt.subplots(4, 2, figsize=(12, 16))
        labels = ['X', 'Y']
        pos_units = ['cm', 'cm']
        vel_units = ['cm/s', 'cm/s']
        error_units = ['cm', 'cm']

        for i in range(2):
            axs[0, i].plot(times, desired_positions[:, i]
                           * m_to_cm, 'r-', label='Desired')
            axs[0, i].plot(times, actual_positions[:, i]
                           * m_to_cm, 'b-', label='Actual')
            axs[0, i].set_title(f'{labels[i]} Position Tracking')
            axs[0, i].set_xlabel('Time (s)')
            axs[0, i].set_ylabel(f'{labels[i]} ({pos_units[i]})')
            axs[0, i].legend()
            axs[0, i].grid(True)
            # print(len(desired_positions))

            error = position_errors[:, i] * m_to_cm
            # print(len(position_errors))
            # print(len(error))
            # print(len(times))
            axs[1, i].plot(times, error, 'g-')
            axs[1, i].set_title(f'{labels[i]} Position Error')
            axs[1, i].set_xlabel('Time (s)')
            axs[1, i].set_ylabel(f'Error ({error_units[i]})')
            axs[1, i].grid(True)

            axs[2, i].plot(times, desired_velocities[:, i]
                           * m_to_cm, 'r-', label='Desired')
            axs[2, i].plot(times, actual_velocities[:, i]
                           * m_to_cm, 'b-', label='Actual')
            axs[2, i].set_title(f'{labels[i]} Velocity Tracking')
            axs[2, i].set_xlabel('Time (s)')
            axs[2, i].set_ylabel(f'Velocity ({vel_units[i]})')
            axs[2, i].legend()
            axs[2, i].grid(True)

            axs[3, i].plot(times, control_signals[:, i], 'm-')
            axs[3, i].set_title(f'{labels[i]} Control Signal')
            axs[3, i].set_xlabel('Time (s)')
            axs[3, i].set_ylabel('Control Output')
            axs[3, i].grid(True)

        plt.tight_layout()
        # plt.savefig('trajectory_tracking_results.png')
        plt.show()


if __name__ == "__main__":
    main()
