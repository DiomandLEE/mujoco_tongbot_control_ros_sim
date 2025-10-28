import numpy as np
import matplotlib.pyplot as plt
import csv
import mujoco
import time
import mujoco.viewer

#? 这个代码还是一个读取csv，然后进行前馈PID控制的代码，好像没有什么变化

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
    Kp = np.array([10.0, 18.0, 10.0])  # PID比例增益 (x, y, yaw)
    Ki = np.array([0.1, 0.1, 0.1])    # 积分增益
    Kd = np.array([5.0, 5.0, 3.5])     # 微分增益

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

            print(f"Moving to initial position and pausing for {pause_duration} seconds...")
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
                # 获取当前状态
                current_pos = data.qpos[qpos_adrs]
                current_vel = data.qvel[qvel_adrs]

                # 获取期望状态
                desired_pos = trajectory[traj_index]
                desired_vel = desired_velocities[traj_index]

                # 计算误差（处理角度环绕）
                error = desired_pos - current_pos
                error[2] = angle_diff(desired_pos[2], current_pos[2])
                position_errors.append(error.copy())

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

            # 第三阶段：轨迹结束后保持运行直到Ctrl+C
            print("Trajectory completed. Press Ctrl+C to exit...")
            while viewer.is_running():
                # 保持最后位置
                data.ctrl[14:17] = 0
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)

    except KeyboardInterrupt:
        print("Simulation interrupted by user")

    finally:
        # 转换记录数据为numpy数组
        times = np.array(times)
        actual_positions = np.array(actual_positions)
        actual_velocities = np.array(actual_velocities)
        desired_positions = np.array(desired_positions_list)
        desired_velocities = np.array(desired_velocities_list)
        control_signals = np.array(control_signals)
        position_errors = np.array(position_errors)

        # 单位转换因子
        m_to_cm = 100  # 米转厘米
        rad_to_deg = 180 / np.pi  # 弧度转角度

        # 创建图表
        fig, axs = plt.subplots(4, 3, figsize=(18, 16))
        labels = ['X', 'Y', 'Yaw']
        pos_units = ['cm', 'cm', 'deg']
        vel_units = ['cm/s', 'cm/s', 'deg/s']
        error_units = ['cm', 'cm', 'deg']

        for i in range(3):
            # 位置跟踪 (转换为厘米/度)
            axs[0, i].plot(times, desired_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'r-', label='Desired')
            axs[0, i].plot(times, actual_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'b-', label='Actual')
            axs[0, i].set_title(f'{labels[i]} Position Tracking')
            axs[0, i].set_xlabel('Time (s)')
            axs[0, i].set_ylabel(f'{labels[i]} ({pos_units[i]})')
            axs[0, i].legend()
            axs[0, i].grid(True)

            # 位置误差 (转换为厘米/度)
            error = position_errors[:, i] * (m_to_cm if i < 2 else rad_to_deg)
            axs[1, i].plot(times, error, 'g-')
            axs[1, i].set_title(f'{labels[i]} Position Error')
            axs[1, i].set_xlabel('Time (s)')
            axs[1, i].set_ylabel(f'Error ({error_units[i]})')
            axs[1, i].grid(True)

            # 速度跟踪 (转换为厘米/秒或度/秒)
            axs[2, i].plot(times, desired_velocities[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'r-', label='Desired')
            axs[2, i].plot(times, actual_velocities[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'b-', label='Actual')
            axs[2, i].set_title(f'{labels[i]} Velocity Tracking')
            axs[2, i].set_xlabel('Time (s)')
            axs[2, i].set_ylabel(f'Velocity ({vel_units[i]})')
            axs[2, i].legend()
            axs[2, i].grid(True)

            # 控制信号
            axs[3, i].plot(times, control_signals[:, i], 'm-')
            axs[3, i].set_title(f'{labels[i]} Control Signal')
            axs[3, i].set_xlabel('Time (s)')
            axs[3, i].set_ylabel('Control Output')
            axs[3, i].grid(True)

        plt.tight_layout()
        plt.savefig('trajectory_tracking_results.png')
        plt.show()

if __name__ == "__main__":
    main()