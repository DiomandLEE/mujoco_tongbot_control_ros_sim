import numpy as np
import matplotlib.pyplot as plt
import csv
import mujoco
import time
import mujoco.viewer

#? 所以这个代码的主要意思是：设计了一个位置控制和一个速度控制的kinova部分的Mujoco仿真
#? 但是这里使用的是scene.xml的仿真文件，这里面现在是kinova的力控驱动器，我想在写这个代码的时候是不断更改它的驱动器类型的
#? 但是我现在来看这个代码，还是会有一些问题，既不是直接给qpos来指定状态,L220还是使用ctrl，也没有用前馈PID

#? 在这个代码不断更改的过程中，我应该是发现了很多问题：1、直接指定qpos，启用mj_step，也会不准。2、当时一直出现一个问题就是在tongbot上使用kinova的动力学方程进行力控，会跟踪不准，后来增大了力控的PD参数后，跟踪准确

#? 总之，这个代码文件是不起作用的

# 角度差计算函数（处理角度环绕）
def angle_diff(a, b):
    diff = a - b
    while diff > np.pi:
        diff -= 2 * np.pi
    while diff < -np.pi:
        diff += 2 * np.pi
    return diff

# 读取CSV轨迹文件 - 现在包含Kinova关节数据
def read_trajectory_csv(filename):
    positions = []
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if row:  # 跳过空行
                # 前3列: 底盘 (x, y, yaw)
                # 后7列: Kinova关节角度 (7个关节)
                all_values = [float(val) for val in row]
                positions.append(all_values)
    return np.array(positions)

# 计算期望速度（使用中心差分，带限幅）
def compute_velocities(positions, dt, max_vel=5.0):
    n = len(positions)
    velocities = np.zeros((n, len(positions[0])))  # 包括底盘和Kinova的所有状态

    if n > 1:
        # 第一个点（前向差分）
        velocities[0] = (positions[1] - positions[0]) / dt
        # 中间点（中心差分）
        for i in range(1, n-1):
            velocities[i] = (positions[i+1] - positions[i-1]) / (2 * dt)
        # 最后一个点（后向差分）
        velocities[-1] = (positions[-1] - positions[-2]) / dt

    # 速度限幅
    velocities = np.clip(velocities, -max_vel, max_vel)
    return velocities

# 控制输出限幅函数
def clamp_control(control, min_val, max_val):
    return np.clip(control, min_val, max_val)

# Kinova位置控制主函数
def main_kinova_position_control():
    # 参数设置
    dt = 0.01  # 控制周期 (10ms)
    pause_duration = 2.0  # 初始暂停时间 (秒)

    # 底盘PID参数
    Kp_base = np.array([10.0, 18.0, 10.0])  # (x, y, yaw) #! 这应该是最初的底盘PID参数
    Ki_base = np.array([0.1, 0.1, 0.1])
    Kd_base = np.array([5.0, 5.0, 3.5])

    # Kinova PID参数 (7个关节) - 调整后的参数
    Kp_kinova = np.array([350.0, 350.0, 350.0, 350.0, 80.0, 80.0, 80.0])
    Ki_kinova = np.array([2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5])
    Kd_kinova = np.array([25.0, 25.0, 25.0, 25.0, 10.0, 10.0, 10.0])

    # 控制输出限幅
    base_control_limits = [(-50, 50), (-50, 50), (-10, 10)]  # (x, y, yaw)
    kinova_control_limits = [(-500, 500)] * 7  # 7个关节

    # 加载模型
    model = mujoco.MjModel.from_xml_path('scence.xml')
    data = mujoco.MjData(model)

    # 设置仿真步长
    model.opt.timestep = dt

    # 启用约束稳定器
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    model.opt.iterations = 100
    model.opt.tolerance = 1e-6

    # 获取关节ID
    # 底盘关节
    base_joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
    base_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in base_joint_names]
    base_qpos_adrs = [model.jnt_qposadr[jid] for jid in base_joint_ids]
    base_qvel_adrs = [model.jnt_dofadr[jid] for jid in base_joint_ids]

    # Kinova关节
    kinova_joint_names = [f'joint_{i}' for i in range(1, 8)]
    kinova_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinova_joint_names]
    kinova_qpos_adrs = [model.jnt_qposadr[jid] for jid in kinova_joint_ids]
    kinova_qvel_adrs = [model.jnt_dofadr[jid] for jid in kinova_joint_ids]

    # 读取轨迹文件
    trajectory = read_trajectory_csv('test.csv')
    if len(trajectory) == 0:
        print("Error: Trajectory file is empty!")
        return

    # 计算期望速度（带限幅）
    desired_velocities = compute_velocities(trajectory, dt, max_vel=3.0)

    # 初始化记录器
    times = []

    # 底盘数据
    actual_base_positions = []
    actual_base_velocities = []
    desired_base_positions_list = []
    desired_base_velocities_list = []
    base_control_signals = []
    base_position_errors = []

    # Kinova数据
    actual_kinova_positions = []
    actual_kinova_velocities = []
    desired_kinova_positions_list = []
    desired_kinova_velocities_list = []
    kinova_control_signals = []
    kinova_position_errors = []

    # 初始化误差积分
    integral_error_base = np.zeros(3)
    prev_error_base = np.zeros(3)

    integral_error_kinova = np.zeros(7)
    prev_error_kinova = np.zeros(7)

    try:
        # 启动Mujoco查看器
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20

            # 第一阶段：移动到初始位置并暂停
            initial_pos = trajectory[0]

            # 设置底盘初始位置
            data.qpos[base_qpos_adrs] = initial_pos[:3]

            # 设置Kinova初始位置
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10]

            # 重置速度
            data.qvel[base_qvel_adrs] = [0, 0, 0]
            data.qvel[kinova_qvel_adrs] = [0]*7

            # 步进仿真以应用初始状态
            for _ in range(50):
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt/10)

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
                current_base_pos = data.qpos[base_qpos_adrs]
                current_base_vel = data.qvel[base_qvel_adrs]

                current_kinova_pos = data.qpos[kinova_qpos_adrs]
                current_kinova_vel = data.qvel[kinova_qvel_adrs]

                # 获取期望状态
                desired_base_pos = trajectory[traj_index][:3]
                desired_base_vel = desired_velocities[traj_index][:3]

                desired_kinova_pos = trajectory[traj_index][3:10]
                desired_kinova_vel = desired_velocities[traj_index][3:10]

                # 计算误差（处理角度环绕）
                base_error = desired_base_pos - current_base_pos
                base_error[2] = angle_diff(desired_base_pos[2], current_base_pos[2])

                kinova_error = desired_kinova_pos - current_kinova_pos
                # 处理关节角度环绕
                for i in range(7):
                    kinova_error[i] = angle_diff(desired_kinova_pos[i], current_kinova_pos[i])

                # PID控制（带前馈） - 底盘
                integral_error_base += base_error * dt
                base_derivative = (base_error - prev_error_base) / dt
                base_control = Kp_base * base_error + Ki_base * integral_error_base + Kd_base * base_derivative + desired_base_vel
                prev_error_base = base_error.copy()

                # 底盘控制限幅
                for i in range(3):
                    base_control[i] = clamp_control(base_control[i], *base_control_limits[i])

                # PID控制（带前馈） - Kinova (位置控制)
                integral_error_kinova += kinova_error * dt
                kinova_derivative = (kinova_error - prev_error_kinova) / dt
                kinova_control = Kp_kinova * kinova_error + Ki_kinova * integral_error_kinova + Kd_kinova * kinova_derivative
                prev_error_kinova = kinova_error.copy()

                # Kinova控制限幅
                for i in range(7):
                    kinova_control[i] = clamp_control(kinova_control[i], *kinova_control_limits[i])

                # 设置控制信号
                # 底盘使用速度控制 (索引14-16)
                data.ctrl[14] = base_control[0]  # claw_free_1 (x)
                data.ctrl[15] = base_control[1]  # claw_free_2 (y)
                data.ctrl[16] = base_control[2]  # claw_free_3 (yaw)

                # Kinova使用位置控制 (索引0-6)
                data.ctrl[0:7] = kinova_control

                # 记录数据
                times.append(sim_time)

                # 底盘数据
                actual_base_positions.append(current_base_pos.copy())
                actual_base_velocities.append(current_base_vel.copy())
                desired_base_positions_list.append(desired_base_pos.copy())
                desired_base_velocities_list.append(desired_base_vel.copy())
                base_control_signals.append(base_control.copy())
                base_position_errors.append(base_error.copy())

                # Kinova数据
                actual_kinova_positions.append(current_kinova_pos.copy())
                actual_kinova_velocities.append(current_kinova_vel.copy())
                desired_kinova_positions_list.append(desired_kinova_pos.copy())
                desired_kinova_velocities_list.append(desired_kinova_vel.copy())
                kinova_control_signals.append(kinova_control.copy())
                kinova_position_errors.append(kinova_error.copy())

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
                data.ctrl[0:7] = 0
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)

    except KeyboardInterrupt:
        print("Simulation interrupted by user. Holding position...")
        # 保持当前位置而不是重置
        for _ in range(100):  # 保持1秒
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(dt)

    finally:
        # 转换记录数据为numpy数组
        times = np.array(times)

        # 底盘数据
        actual_base_positions = np.array(actual_base_positions)
        actual_base_velocities = np.array(actual_base_velocities)
        desired_base_positions = np.array(desired_base_positions_list)
        desired_base_velocities = np.array(desired_base_velocities_list)
        base_control_signals = np.array(base_control_signals)
        base_position_errors = np.array(base_position_errors)

        # Kinova数据
        actual_kinova_positions = np.array(actual_kinova_positions)
        actual_kinova_velocities = np.array(actual_kinova_velocities)
        desired_kinova_positions = np.array(desired_kinova_positions_list)
        desired_kinova_velocities = np.array(desired_kinova_velocities_list)
        kinova_control_signals = np.array(kinova_control_signals)
        kinova_position_errors = np.array(kinova_position_errors)

        # 单位转换因子
        m_to_cm = 100  # 米转厘米
        rad_to_deg = 180 / np.pi  # 弧度转角度

        # ================== 底盘绘图 ==================
        fig_base, axs_base = plt.subplots(4, 3, figsize=(18, 16))
        fig_base.suptitle('Dingo Base Control Results (Position Control)', fontsize=16)
        base_labels = ['X', 'Y', 'Yaw']
        base_pos_units = ['cm', 'cm', 'deg']
        base_vel_units = ['cm/s', 'cm/s', 'deg/s']
        base_error_units = ['cm', 'cm', 'deg']

        for i in range(3):
            # 位置跟踪 (转换为厘米/度)
            axs_base[0, i].plot(times, desired_base_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'r-', label='Desired')
            axs_base[0, i].plot(times, actual_base_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'b-', label='Actual')
            axs_base[0, i].set_title(f'{base_labels[i]} Position Tracking')
            axs_base[0, i].set_xlabel('Time (s)')
            axs_base[0, i].set_ylabel(f'{base_labels[i]} ({base_pos_units[i]})')
            axs_base[0, i].legend()
            axs_base[0, i].grid(True)

            # 位置误差 (转换为厘米/度)
            error = base_position_errors[:, i] * (m_to_cm if i < 2 else rad_to_deg)
            axs_base[1, i].plot(times, error, 'g-')
            axs_base[1, i].set_title(f'{base_labels[i]} Position Error')
            axs_base[1, i].set_xlabel('Time (s)')
            axs_base[1, i].set_ylabel(f'Error ({base_error_units[i]})')
            axs_base[1, i].grid(True)

            # 速度跟踪 (转换为厘米/秒或度/秒)
            axs_base[2, i].plot(times, desired_base_velocities[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'r-', label='Desired')
            axs_base[2, i].plot(times, actual_base_velocities[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'b-', label='Actual')
            axs_base[2, i].set_title(f'{base_labels[i]} Velocity Tracking')
            axs_base[2, i].set_xlabel('Time (s)')
            axs_base[2, i].set_ylabel(f'Velocity ({base_vel_units[i]})')
            axs_base[2, i].legend()
            axs_base[2, i].grid(True)

            # 控制信号
            axs_base[3, i].plot(times, base_control_signals[:, i], 'm-')
            axs_base[3, i].set_title(f'{base_labels[i]} Control Signal')
            axs_base[3, i].set_xlabel('Time (s)')
            axs_base[3, i].set_ylabel('Control Output')
            axs_base[3, i].grid(True)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # ================== Kinova绘图 ==================
        fig_kinova, axs_kinova = plt.subplots(4, 7, figsize=(28, 16))
        fig_kinova.suptitle('Kinova Joint Control Results (Position Control)', fontsize=16)
        kinova_labels = [f'Joint {i+1}' for i in range(7)]
        kinova_pos_units = ['deg'] * 7
        kinova_vel_units = ['deg/s'] * 7
        kinova_error_units = ['deg'] * 7

        for i in range(7):
            # 位置跟踪 (转换为度)
            axs_kinova[0, i].plot(times, desired_kinova_positions[:, i] * rad_to_deg,
                                 'r-', label='Desired')
            axs_kinova[0, i].plot(times, actual_kinova_positions[:, i] * rad_to_deg,
                                 'b-', label='Actual')
            axs_kinova[0, i].set_title(f'{kinova_labels[i]} Position')
            axs_kinova[0, i].set_xlabel('Time (s)')
            axs_kinova[0, i].set_ylabel(f'Position ({kinova_pos_units[i]})')
            axs_kinova[0, i].legend()
            axs_kinova[0, i].grid(True)

            # 位置误差 (转换为度)
            error = kinova_position_errors[:, i] * rad_to_deg
            axs_kinova[1, i].plot(times, error, 'g-')
            axs_kinova[1, i].set_title(f'{kinova_labels[i]} Position Error')
            axs_kinova[1, i].set_xlabel('Time (s)')
            axs_kinova[1, i].set_ylabel(f'Error ({kinova_error_units[i]})')
            axs_kinova[1, i].grid(True)

            # 速度跟踪 (转换为度/秒)
            axs_kinova[2, i].plot(times, desired_kinova_velocities[:, i] * rad_to_deg,
                                 'r-', label='Desired')
            axs_kinova[2, i].plot(times, actual_kinova_velocities[:, i] * rad_to_deg,
                                 'b-', label='Actual')
            axs_kinova[2, i].set_title(f'{kinova_labels[i]} Velocity')
            axs_kinova[2, i].set_xlabel('Time (s)')
            axs_kinova[2, i].set_ylabel(f'Velocity ({kinova_vel_units[i]})')
            axs_kinova[2, i].legend()
            axs_kinova[2, i].grid(True)

            # 控制信号
            axs_kinova[3, i].plot(times, kinova_control_signals[:, i], 'm-')
            axs_kinova[3, i].set_title(f'{kinova_labels[i]} Control Signal')
            axs_kinova[3, i].set_xlabel('Time (s)')
            axs_kinova[3, i].set_ylabel('Control Output')
            axs_kinova[3, i].grid(True)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # 保存图表
        fig_base.savefig('base_position_control_results.png')
        fig_kinova.savefig('kinova_position_control_results.png')
        plt.show()

# Kinova速度控制主函数
def main_kinova_velocity_control():
    # 参数设置
    dt = 0.01  # 控制周期 (10ms)
    pause_duration = 2.0  # 初始暂停时间 (秒)

    # 底盘PID参数
    Kp_base = np.array([10.0, 18.0, 10.0])  # (x, y, yaw)
    Ki_base = np.array([0.1, 0.1, 0.1])
    Kd_base = np.array([5.0, 5.0, 3.5])

    # Kinova PID参数 (7个关节) - 更保守的参数
    Kp_kinova = np.array([0.5, 0.5, 0.5, 0.5, 0.2, 0.2, 0.2])  # 速度控制增益
    Ki_kinova = np.array([0.01, 0.01, 0.01, 0.01, 0.005, 0.005, 0.005])
    Kd_kinova = np.array([0.05, 0.05, 0.05, 0.05, 0.02, 0.02, 0.02])

    # 控制输出限幅
    base_control_limits = [(-50, 50), (-50, 50), (-10, 10)]  # (x, y, yaw)
    kinova_control_limits = [(-10, 10)] * 7  # 7个关节

    # 加载模型
    model = mujoco.MjModel.from_xml_path('scence.xml')
    data = mujoco.MjData(model)

    # 设置仿真步长
    model.opt.timestep = dt

    # 启用约束稳定器
    model.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    model.opt.iterations = 100
    model.opt.tolerance = 1e-6

    # 获取关节ID
    # 底盘关节
    base_joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
    base_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in base_joint_names]
    base_qpos_adrs = [model.jnt_qposadr[jid] for jid in base_joint_ids]
    base_qvel_adrs = [model.jnt_dofadr[jid] for jid in base_joint_ids]

    # Kinova关节
    kinova_joint_names = [f'joint_{i}' for i in range(1, 8)]
    kinova_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinova_joint_names]
    kinova_qpos_adrs = [model.jnt_qposadr[jid] for jid in kinova_joint_ids]
    kinova_qvel_adrs = [model.jnt_dofadr[jid] for jid in kinova_joint_ids]

    # 读取轨迹文件
    trajectory = read_trajectory_csv('test.csv')
    if len(trajectory) == 0:
        print("Error: Trajectory file is empty!")
        return

    # 计算期望速度（带限幅）
    desired_velocities = compute_velocities(trajectory, dt, max_vel=1.0)

    # 初始化记录器
    times = []

    # 底盘数据
    actual_base_positions = []
    actual_base_velocities = []
    desired_base_positions_list = []
    desired_base_velocities_list = []
    base_control_signals = []
    base_position_errors = []

    # Kinova数据
    actual_kinova_positions = []
    actual_kinova_velocities = []
    desired_kinova_positions_list = []
    desired_kinova_velocities_list = []
    kinova_control_signals = []
    kinova_velocity_errors = []

    # 初始化误差积分
    integral_error_base = np.zeros(3)
    prev_error_base = np.zeros(3)

    integral_error_kinova = np.zeros(7)
    prev_error_kinova = np.zeros(7)

    try:
        # 启动Mujoco查看器
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20

            # 第一阶段：移动到初始位置并暂停
            initial_pos = trajectory[0]

            # 设置底盘初始位置
            data.qpos[base_qpos_adrs] = initial_pos[:3]

            # 设置Kinova初始位置
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10]

            # 重置速度
            data.qvel[base_qvel_adrs] = [0, 0, 0]
            data.qvel[kinova_qvel_adrs] = [0]*7

            # 步进仿真以应用初始状态
            for _ in range(50):
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt/10)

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
                current_base_pos = data.qpos[base_qpos_adrs]
                current_base_vel = data.qvel[base_qvel_adrs]

                current_kinova_pos = data.qpos[kinova_qpos_adrs]
                current_kinova_vel = data.qvel[kinova_qvel_adrs]

                # 获取期望状态
                desired_base_pos = trajectory[traj_index][:3]
                desired_base_vel = desired_velocities[traj_index][:3]

                desired_kinova_pos = trajectory[traj_index][3:10]
                desired_kinova_vel = desired_velocities[traj_index][3:10]

                # 计算误差（处理角度环绕）
                base_error = desired_base_pos - current_base_pos
                base_error[2] = angle_diff(desired_base_pos[2], current_base_pos[2])

                # Kinova速度控制使用速度误差
                kinova_vel_error = desired_kinova_vel - current_kinova_vel

                # PID控制（带前馈） - 底盘
                integral_error_base += base_error * dt
                base_derivative = (base_error - prev_error_base) / dt
                base_control = Kp_base * base_error + Ki_base * integral_error_base + Kd_base * base_derivative + desired_base_vel
                prev_error_base = base_error.copy()

                # 底盘控制限幅
                for i in range(3):
                    base_control[i] = clamp_control(base_control[i], *base_control_limits[i])

                # PID控制（带前馈） - Kinova (速度控制)
                integral_error_kinova += kinova_vel_error * dt
                kinova_derivative = (kinova_vel_error - prev_error_kinova) / dt
                kinova_control = Kp_kinova * kinova_vel_error + Ki_kinova * integral_error_kinova + Kd_kinova * kinova_derivative + desired_kinova_vel
                prev_error_kinova = kinova_vel_error.copy()

                # Kinova控制限幅
                for i in range(7):
                    kinova_control[i] = clamp_control(kinova_control[i], *kinova_control_limits[i])

                # 设置控制信号
                # 底盘使用速度控制 (索引14-16)
                data.ctrl[14] = base_control[0]  # claw_free_1 (x)
                data.ctrl[15] = base_control[1]  # claw_free_2 (y)
                data.ctrl[16] = base_control[2]  # claw_free_3 (yaw)

                # Kinova使用速度控制 (索引7-13)
                data.ctrl[7:14] = kinova_control

                # 记录数据
                times.append(sim_time)

                # 底盘数据
                actual_base_positions.append(current_base_pos.copy())
                actual_base_velocities.append(current_base_vel.copy())
                desired_base_positions_list.append(desired_base_pos.copy())
                desired_base_velocities_list.append(desired_base_vel.copy())
                base_control_signals.append(base_control.copy())
                base_position_errors.append(base_error.copy())

                # Kinova数据
                actual_kinova_positions.append(current_kinova_pos.copy())
                actual_kinova_velocities.append(current_kinova_vel.copy())
                desired_kinova_positions_list.append(desired_kinova_pos.copy())
                desired_kinova_velocities_list.append(desired_kinova_vel.copy())
                kinova_control_signals.append(kinova_control.copy())
                kinova_velocity_errors.append(kinova_vel_error.copy())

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
                data.ctrl[7:14] = 0
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)

    except KeyboardInterrupt:
        print("Simulation interrupted by user. Holding position...")
        # 保持当前位置而不是重置
        for _ in range(100):  # 保持1秒
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(dt)

    finally:
        # 转换记录数据为numpy数组
        times = np.array(times)

        # 底盘数据
        actual_base_positions = np.array(actual_base_positions)
        actual_base_velocities = np.array(actual_base_velocities)
        desired_base_positions = np.array(desired_base_positions_list)
        desired_base_velocities = np.array(desired_base_velocities_list)
        base_control_signals = np.array(base_control_signals)
        base_position_errors = np.array(base_position_errors)

        # Kinova数据
        actual_kinova_positions = np.array(actual_kinova_positions)
        actual_kinova_velocities = np.array(actual_kinova_velocities)
        desired_kinova_positions = np.array(desired_kinova_positions_list)
        desired_kinova_velocities = np.array(desired_kinova_velocities_list)
        kinova_control_signals = np.array(kinova_control_signals)
        kinova_velocity_errors = np.array(kinova_velocity_errors)

        # 单位转换因子
        m_to_cm = 100  # 米转厘米
        rad_to_deg = 180 / np.pi  # 弧度转角度

        # ================== 底盘绘图 ==================
        fig_base, axs_base = plt.subplots(4, 3, figsize=(18, 16))
        fig_base.suptitle('Dingo Base Control Results (Velocity Control)', fontsize=16)
        base_labels = ['X', 'Y', 'Yaw']
        base_pos_units = ['cm', 'cm', 'deg']
        base_vel_units = ['cm/s', 'cm/s', 'deg/s']
        base_error_units = ['cm', 'cm', 'deg']

        for i in range(3):
            # 位置跟踪 (转换为厘米/度)
            axs_base[0, i].plot(times, desired_base_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'r-', label='Desired')
            axs_base[0, i].plot(times, actual_base_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'b-', label='Actual')
            axs_base[0, i].set_title(f'{base_labels[i]} Position Tracking')
            axs_base[0, i].set_xlabel('Time (s)')
            axs_base[0, i].set_ylabel(f'{base_labels[i]} ({base_pos_units[i]})')
            axs_base[0, i].legend()
            axs_base[0, i].grid(True)

            # 位置误差 (转换为厘米/度)
            error = base_position_errors[:, i] * (m_to_cm if i < 2 else rad_to_deg)
            axs_base[1, i].plot(times, error, 'g-')
            axs_base[1, i].set_title(f'{base_labels[i]} Position Error')
            axs_base[1, i].set_xlabel('Time (s)')
            axs_base[1, i].set_ylabel(f'Error ({base_error_units[i]})')
            axs_base[1, i].grid(True)

            # 速度跟踪 (转换为厘米/秒或度/秒)
            axs_base[2, i].plot(times, desired_base_velocities[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'r-', label='Desired')
            axs_base[2, i].plot(times, actual_base_velocities[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'b-', label='Actual')
            axs_base[2, i].set_title(f'{base_labels[i]} Velocity Tracking')
            axs_base[2, i].set_xlabel('Time (s)')
            axs_base[2, i].set_ylabel(f'Velocity ({base_vel_units[i]})')
            axs_base[2, i].legend()
            axs_base[2, i].grid(True)

            # 控制信号
            axs_base[3, i].plot(times, base_control_signals[:, i], 'm-')
            axs_base[3, i].set_title(f'{base_labels[i]} Control Signal')
            axs_base[3, i].set_xlabel('Time (s)')
            axs_base[3, i].set_ylabel('Control Output')
            axs_base[3, i].grid(True)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # ================== Kinova绘图 ==================
        fig_kinova, axs_kinova = plt.subplots(4, 7, figsize=(28, 16))
        fig_kinova.suptitle('Kinova Joint Control Results (Velocity Control)', fontsize=16)
        kinova_labels = [f'Joint {i+1}' for i in range(7)]
        kinova_pos_units = ['deg'] * 7
        kinova_vel_units = ['deg/s'] * 7
        kinova_error_units = ['deg/s'] * 7

        for i in range(7):
            # 位置跟踪 (转换为度)
            axs_kinova[0, i].plot(times, desired_kinova_positions[:, i] * rad_to_deg,
                                 'r-', label='Desired')
            axs_kinova[0, i].plot(times, actual_kinova_positions[:, i] * rad_to_deg,
                                 'b-', label='Actual')
            axs_kinova[0, i].set_title(f'{kinova_labels[i]} Position')
            axs_kinova[0, i].set_xlabel('Time (s)')
            axs_kinova[0, i].set_ylabel(f'Position ({kinova_pos_units[i]})')
            axs_kinova[0, i].legend()
            axs_kinova[0, i].grid(True)

            # 速度误差 (转换为度/秒)
            error = kinova_velocity_errors[:, i] * rad_to_deg
            axs_kinova[1, i].plot(times, error, 'g-')
            axs_kinova[1, i].set_title(f'{kinova_labels[i]} Velocity Error')
            axs_kinova[1, i].set_xlabel('Time (s)')
            axs_kinova[1, i].set_ylabel(f'Error ({kinova_error_units[i]})')
            axs_kinova[1, i].grid(True)

            # 速度跟踪 (转换为度/秒)
            axs_kinova[2, i].plot(times, desired_kinova_velocities[:, i] * rad_to_deg,
                                 'r-', label='Desired')
            axs_kinova[2, i].plot(times, actual_kinova_velocities[:, i] * rad_to_deg,
                                 'b-', label='Actual')
            axs_kinova[2, i].set_title(f'{kinova_labels[i]} Velocity')
            axs_kinova[2, i].set_xlabel('Time (s)')
            axs_kinova[2, i].set_ylabel(f'Velocity ({kinova_vel_units[i]})')
            axs_kinova[2, i].legend()
            axs_kinova[2, i].grid(True)

            # 控制信号
            axs_kinova[3, i].plot(times, kinova_control_signals[:, i], 'm-')
            axs_kinova[3, i].set_title(f'{kinova_labels[i]} Control Signal')
            axs_kinova[3, i].set_xlabel('Time (s)')
            axs_kinova[3, i].set_ylabel('Control Output')
            axs_kinova[3, i].grid(True)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # 保存图表
        fig_base.savefig('base_velocity_control_results.png')
        fig_kinova.savefig('kinova_velocity_control_results.png')
        plt.show()

if __name__ == "__main__":
    print("Select control mode:")
    print("1: Kinova Position Control")
    print("2: Kinova Velocity Control")
    choice = input("Enter your choice (1 or 2): ")

    if choice == '1':
        main_kinova_position_control()
    elif choice == '2':
        main_kinova_velocity_control()
    else:
        print("Invalid choice. Exiting.")