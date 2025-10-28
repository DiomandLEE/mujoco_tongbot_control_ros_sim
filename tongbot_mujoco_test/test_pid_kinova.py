import numpy as np
import matplotlib.pyplot as plt
import csv
import mujoco
import time
import mujoco.viewer

#? 使用deepmind-mujoco-mergine中的kinova gen3模型，来测试kinova的力控模式。
#? 在这个代码中，使用的PD控制参数是比较小的，但是通过plot结果来看，力控的结果是好的，这确实使得在之后迁移到tongbot上时，小的PD参数导致了跟踪不准确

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

# 计算期望速度（使用中心差分）

def compute_velocities(positions, dt):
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
    return velocities

def compute_accelerations(velocities, dt):
    n = len(velocities)
    accelerations = np.zeros((n, velocities.shape[1]))  # shape与velocities一致

    if n > 1:
        # 第一个点（前向差分）
        accelerations[0] = (velocities[1] - velocities[0]) / dt
        # 中间点（中心差分）
        for i in range(1, n-1):
            accelerations[i] = (velocities[i+1] - velocities[i-1]) / (2 * dt)
        # 最后一个点（后向差分）
        accelerations[-1] = (velocities[-1] - velocities[-2]) / dt
    return accelerations

# Kinova位置控制主函数

def main_kinova_effort_control():
    # 参数设置
    dt = 0.01  # 控制周期 (10ms)
    pause_duration = 2.0  # 初始暂停时间 (秒)

    Kp_kinova = np.array(
        [15.0, 15.0, 20.0, 20.0, 20.0, 20.0, 20.0])  # 位置控制增益

    Kd_kinova = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0])   # 微分控制增益
    # Kp_kinova = np.array([0.0]*7)  # 位置控制增益
    # Ki_kinova = np.array([0.0]*7)
    # Kd_kinova = np.array([0.0]*7)

    # 加载模型
    model = mujoco.MjModel.from_xml_path('gen3.xml')
    data = mujoco.MjData(model)

    # 设置仿真步长
    model.opt.timestep = dt

    # 获取关节ID

    # Kinova关节
    kinova_joint_names = [f'joint_{i}' for i in range(1, 8)]
    kinova_joint_ids = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinova_joint_names]
    kinova_qpos_adrs = [model.jnt_qposadr[jid] for jid in kinova_joint_ids]
    kinova_qvel_adrs = [model.jnt_dofadr[jid] for jid in kinova_joint_ids]

    print(f"机械臂关节索引: {kinova_joint_ids}")

    # 机械臂执行器 (力矩控制)
    kinova_actuator_names = [f"joint_t{i}" for i in range(1, 8)]
    kinova_actuator_ids = [model.actuator(name).id for name in kinova_actuator_names]

    print(f"机械臂执行器索引: {kinova_actuator_ids}")

    # 读取轨迹文件
    trajectory = read_trajectory_csv('test.csv')
    if len(trajectory) == 0:
        print("Error: Trajectory file is empty!")
        return

    # 计算期望速度
    desired_velocities = compute_velocities(trajectory, dt)
    desired_accelerations = compute_accelerations(desired_velocities, dt)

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
    # kinova_control_signals = []
    kinova_position_errors = []

    # 初始化误差积分，for base feedforward PID control
    integral_error_base = np.zeros(3)
    prev_error_base = np.zeros(3)
    kinova_pos_error = np.zeros(7)


    try:
        # 启动Mujoco查看器
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20
            # # 显示接触点
            # viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            # # 显示接触力
            # viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True

            # 第一阶段：移动到初始位置并暂停
            initial_pos = trajectory[0]
            start_time = time.time()
            # 设置Kinova初始位置
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10]

            data.qvel[kinova_qvel_adrs] = [0]*7

            mujoco.mj_step(model, data)
            viewer.sync()

            # 第二阶段：轨迹跟踪
            print("Starting trajectory tracking...")
            sim_time = 0.0
            traj_index = 0
            while viewer.is_running() and traj_index < len(trajectory):


                current_kinova_pos = data.qpos[kinova_qpos_adrs]
                current_kinova_vel = data.qvel[kinova_qvel_adrs]


                desired_kinova_pos = trajectory[traj_index][3:10]
                desired_kinova_vel = desired_velocities[traj_index][3:10]
                desired_kinova_acc = desired_accelerations[traj_index][3:10]
                #打印acc
                print(f"Desired Kinova Acceleration: {desired_kinova_acc}")

                kinova_pos_error = desired_kinova_pos - current_kinova_pos
                kinova_vel_error = desired_kinova_vel - current_kinova_vel
                # 处理关节角度环绕（如果适用）
                for i in range(7):
                    kinova_pos_error[i] = angle_diff(
                        desired_kinova_pos[i], current_kinova_pos[i])


                # PID控制（带前馈） - Kinova (位置控制)
                # kinova_qdd_des = Kp_kinova * kinova_pos_error + Kd_kinova * kinova_vel_error
                # tongbot_qdd_des = np.concatenate(np.zeros(3), kinova_qdd_des) # 整体的qdd，底盘期望加速度设为0（因为是速度控制），但是还有很多从动的joint
                kinova_qdd_des = desired_kinova_acc + Kp_kinova * kinova_pos_error + Kd_kinova * kinova_vel_error
                # 打印出来qdd
                print(f"kinova_qdd_des: {kinova_qdd_des}")


                # Kinova使用力控制 (索引0-6)
                # 逆动力学计算
                # 设置整个系统的期望加速度
                # 底盘期望加速度设为0 (速度控制)
                # 机械臂使用PD计算出的期望加速度
                # data.qpos[:] = desired_kinova_pos  # 设置期望位置
                # data.qvel[:] = desired_kinova_vel  # 设置期望速度
                data.qacc[:] = 0  # 全部初始化为0
                #打印出qacc的size
                print(f"qacc size: {data.qacc.size}, kinova_qdd_des size: {kinova_qdd_des.size}")
                # 设置机械臂关节的期望加速度
                for idx, joint_id in enumerate(kinova_joint_ids):
                    #打印出来idx和joint_id
                    print(f"Setting joint {idx} (ID: {joint_id}) acceleration to {kinova_qdd_des[idx]}")
                    data.qacc[joint_id] = kinova_qdd_des[idx]
                mujoco.mj_inverse(model, data)  # 计算逆动力学

                # 设置机械臂关节的期望加速度
                for idx, joint_id in enumerate(kinova_joint_ids):
                    act_id = kinova_actuator_ids[idx]
                    data.ctrl[act_id] = data.qfrc_inverse[joint_id]  # 设置力矩控制信号

                # 记录数据
                times.append(sim_time)


                # Kinova数据
                actual_kinova_positions.append(current_kinova_pos.copy())
                actual_kinova_velocities.append(current_kinova_vel.copy())
                desired_kinova_positions_list.append(desired_kinova_pos.copy())
                desired_kinova_velocities_list.append(
                    desired_kinova_vel.copy())
                kinova_position_errors.append(kinova_pos_error.copy())

                # 步进仿真
                mujoco.mj_step(model, data)
                viewer.sync()

                # 更新时间
                sim_time += dt
                traj_index += 1

                # 控制循环频率
                time.sleep(max(0, dt - (time.time() - start_time) % dt))

            # # 第三阶段：轨迹结束后保持运行直到Ctrl+C
            # print("Trajectory completed. Press Ctrl+C to exit...")
            # while viewer.is_running():
            #     # 保持最后位置
            #     # data.ctrl[14:17] = 0
            #     # data.ctrl[0:7] = 0
            #     mujoco.mj_step(model, data)
            #     viewer.sync()
            #     time.sleep(dt)

    except KeyboardInterrupt:
        print("Simulation interrupted by user")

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
        # kinova_control_signals = np.array(kinova_control_signals)
        kinova_position_errors = np.array(kinova_position_errors)

        # 单位转换因子
        m_to_cm = 100  # 米转厘米
        rad_to_deg = 180 / np.pi  # 弧度转角度

        # # ================== 底盘绘图 ==================
        # fig_base, axs_base = plt.subplots(4, 3, figsize=(18, 16))
        # fig_base.suptitle(
        #     'Dingo Base Control Results (Position Control)', fontsize=16)
        # base_labels = ['X', 'Y', 'Yaw']
        # base_pos_units = ['cm', 'cm', 'deg']
        # base_vel_units = ['cm/s', 'cm/s', 'deg/s']
        # base_error_units = ['cm', 'cm', 'deg']

        # ================== Kinova绘图 ==================
        fig_kinova, axs_kinova = plt.subplots(2, 7, figsize=(28, 16))
        fig_kinova.suptitle(
            'Kinova Joint Control Results (Position Control)', fontsize=16)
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

            # # 速度跟踪 (转换为度/秒)
            # axs_kinova[2, i].plot(times, desired_kinova_velocities[:, i] * rad_to_deg,
            #                       'r-', label='Desired')
            # axs_kinova[2, i].plot(times, actual_kinova_velocities[:, i] * rad_to_deg,
            #                       'b-', label='Actual')
            # axs_kinova[2, i].set_title(f'{kinova_labels[i]} Velocity')
            # axs_kinova[2, i].set_xlabel('Time (s)')
            # axs_kinova[2, i].set_ylabel(f'Velocity ({kinova_vel_units[i]})')
            # axs_kinova[2, i].legend()
            # axs_kinova[2, i].grid(True)

            # # 控制信号
            # axs_kinova[3, i].plot(times, kinova_control_signals[:, i], 'm-')
            # axs_kinova[3, i].set_title(f'{kinova_labels[i]} Control Signal')
            # axs_kinova[3, i].set_xlabel('Time (s)')
            # axs_kinova[3, i].set_ylabel('Control Output')
            # axs_kinova[3, i].grid(True)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # 保存图表
        # fig_base.savefig('base_position_control_results.png')
        fig_kinova.savefig('kinova_position_control_results.png')
        plt.show()



if __name__ == "__main__":

    main_kinova_effort_control()
