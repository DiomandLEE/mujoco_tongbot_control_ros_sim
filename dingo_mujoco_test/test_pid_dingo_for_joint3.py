import numpy as np
import matplotlib.pyplot as plt
import csv
import mujoco
import time
import mujoco.viewer

# 角度差计算函数（处理角度环绕）
def angle_diff(a, b):
    diff = a - b
    while diff > np.pi:
        diff -= 2 * np.pi
    while diff < -np.pi:
        diff += 2 * np.pi
    return diff

# 读取CSV轨迹文件
def read_trajectory_csv(filename):
    positions = []
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if row:  # 跳过空行
                x = float(row[0])
                y = float(row[1])
                yaw = float(row[2])
                positions.append([x, y, yaw])
    return np.array(positions)

# 计算期望速度（使用中心差分）
def compute_velocities(positions, dt):
    n = len(positions)
    velocities = np.zeros((n, 3))

    if n > 1:
        # 第一个点（前向差分）
        velocities[0] = (positions[1] - positions[0]) / dt
        # 中间点（中心差分）
        for i in range(1, n-1):
            velocities[i] = (positions[i+1] - positions[i-1]) / (2 * dt)
        # 最后一个点（后向差分）
        velocities[-1] = (positions[-1] - positions[-2]) / dt
    return velocities

# 主函数
def main():
    # 参数设置
    dt = 0.01  # 控制周期 (10ms)
    pause_duration = 2.0  # 初始暂停时间 (秒)
    Kp = np.array([10.0, 10.0, 10.0])  # PID比例增益 (x, y, yaw)
    Ki = np.array([0.1, 0.1, 0.1])    # 积分增益
    Kd = np.array([5.0, 5.0, 5.0])     # 微分增益

    # 加载模型
    model = mujoco.MjModel.from_xml_path('scence.xml')
    data = mujoco.MjData(model)

    # 设置仿真步长
    model.opt.timestep = dt

    # 获取关节ID
    joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    qpos_adrs = [model.jnt_qposadr[jid] for jid in joint_ids]
    qvel_adrs = [model.jnt_dofadr[jid] for jid in joint_ids]

    # 读取轨迹文件
    trajectory = read_trajectory_csv('test.csv')
    if len(trajectory) == 0:
        print("错误：轨迹文件为空!")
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

    # 初始化误差积分
    integral_error = np.zeros(3)
    prev_error = np.zeros(3)

    try:
        # 启动Mujoco查看器
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20

            # 第一阶段：移动到初始位置并暂停
            initial_pos = trajectory[0]
            data.qpos[qpos_adrs] = initial_pos
            data.qvel[qvel_adrs] = [0, 0, 0]
            mujoco.mj_step(model, data)
            viewer.sync()

            print(f"移动到初始位置并暂停{pause_duration}秒...")
            start_time = time.time()
            while time.time() - start_time < pause_duration:
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)

            # 第二阶段：轨迹跟踪
            print("开始轨迹跟踪...")
            sim_time = 0.0
            traj_index = 0
            while viewer.is_running() and traj_index < len(trajectory):
                # 获取当前状态
                current_pos = data.qpos[qpos_adrs]
                current_vel = data.qvel[qvel_adrs]

                # 获取期望状态
                desired_pos = trajectory[traj_index]
                desired_vel = desired_velocities[traj_index]

                # 计算误差（处理角度环绕）
                error = desired_pos - current_pos
                error[2] = angle_diff(desired_pos[2], current_pos[2])

                # PID控制（带前馈）
                integral_error += error * dt
                derivative = (error - prev_error) / dt
                control = Kp * error + Ki * integral_error + Kd * derivative + desired_vel
                prev_error = error.copy()

                # 设置控制信号
                data.ctrl[14] = control[0]  # claw_free_1 (x)
                data.ctrl[15] = control[1]  # claw_free_2 (y)
                data.ctrl[16] = control[2]  # claw_free_3 (yaw)

                # 记录数据
                times.append(sim_time)
                actual_positions.append(current_pos.copy())
                actual_velocities.append(current_vel.copy())
                desired_positions_list.append(desired_pos.copy())
                desired_velocities_list.append(desired_vel.copy())
                control_signals.append(control.copy())

                # 步进仿真
                mujoco.mj_step(model, data)
                viewer.sync()

                # 更新时间
                sim_time += dt
                traj_index += 1

                # 控制循环频率
                time.sleep(max(0, dt - (time.time() - start_time) % dt))

    except KeyboardInterrupt:
        print("仿真被用户中断")

    finally:
        # 转换记录数据为numpy数组
        times = np.array(times)
        actual_positions = np.array(actual_positions)
        actual_velocities = np.array(actual_velocities)
        desired_positions = np.array(desired_positions_list)
        desired_velocities = np.array(desired_velocities_list)
        control_signals = np.array(control_signals)

        # 绘制结果
        fig, axs = plt.subplots(3, 3, figsize=(15, 12))
        labels = ['X', 'Y', 'Yaw']
        units = ['m', 'm', 'rad']

        for i in range(3):
            # 位置对比
            axs[i, 0].plot(times, desired_positions[:, i], 'r-', label='期望')
            axs[i, 0].plot(times, actual_positions[:, i], 'b-', label='实际')
            axs[i, 0].set_title(f'{labels[i]}位置跟踪')
            axs[i, 0].set_xlabel('时间 (s)')
            axs[i, 0].set_ylabel(f'{labels[i]} ({units[i]})')
            axs[i, 0].legend()
            axs[i, 0].grid(True)

            # 速度对比
            axs[i, 1].plot(times, desired_velocities[:, i], 'r-', label='期望')
            axs[i, 1].plot(times, actual_velocities[:, i], 'b-', label='实际')
            axs[i, 1].set_title(f'{labels[i]}速度跟踪')
            axs[i, 1].set_xlabel('时间 (s)')
            axs[i, 1].set_ylabel(f'v{labels[i]} ({units[i]}/s)')
            axs[i, 1].legend()
            axs[i, 1].grid(True)

            # 控制信号
            axs[i, 2].plot(times, control_signals[:, i], 'g-')
            axs[i, 2].set_title(f'{labels[i]}控制信号')
            axs[i, 2].set_xlabel('时间 (s)')
            axs[i, 2].set_ylabel(f'控制量')
            axs[i, 2].grid(True)

        plt.tight_layout()
        plt.savefig('trajectory_tracking_results.png')
        plt.show()

if __name__ == "__main__":
    main()