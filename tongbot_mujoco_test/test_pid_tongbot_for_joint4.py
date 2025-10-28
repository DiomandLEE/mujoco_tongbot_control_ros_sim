import numpy as np
import matplotlib.pyplot as plt
import csv
import mujoco
import time
import mujoco.viewer
from scipy.spatial.transform import Rotation as R

# 这个文件是测试之后，成功的控制tongbot的10个关节的文件，起到的作用是读取csv文件中的期望位置和差分得到的期望速度，
# 然后小车使用的是前馈PID的速度控制，机械臂使用的是PD控制计算的加速度，然后通过动力学计算得到的力矩控制机械臂
# 具体的一些实现注释在下面。
#? 这个代码和joint2一样，只是多了一个动态障碍物的导入，导入了两个新的joint，tongbot_hingecabinet_scene.xml中，把humanoid的注释取消掉
#? 并且添加了时间测试的代码，发现最高就是200hz
import pdb  # 添加调试器导入

import os
import datetime
import json
import shutil

# 角度差计算函数（处理角度环绕）
# 这个是担心角度环绕的问题，出现套圈的现象

def angle_diff(a, b):
    diff = a - b
    while diff > np.pi:
        diff -= 2 * np.pi
    while diff < -np.pi:
        diff += 2 * np.pi
    return diff

# 读取CSV轨迹文件 - 现在包含Kinova关节数据
# 读取到每一个关节的期望位置，csv的期望频率是100hz，所以在本文件中Mujoco的控制频率也会按照100hz设置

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
    dt = 0.01  # 控制周期 (100ms)
    pause_duration = 2.0  # 初始暂停时间 (秒) #? 这个是初始时刻暂停2s，帮助观察初始位置

    # 底盘PID参数
    # Kp_base = np.array([200.0, 500.0, 100.0])  # (x, y, yaw) #? 感觉这个太大了，导致底盘跟踪得太准了，和真机不太一样
    Kp_base = np.array([100.0, 200.0, 50.0])
    Ki_base = np.array([0.1, 0.9, 0.1])
    Kd_base = np.array([5.0, 5.0, 3.5])

    # Kinova PD控制参数 (7个关节)，用于根据位置和速度计算期望的加速度
    # Kp_kinova = np.array(
    #     [15000.0, 1500.0, 20000.0, 20000.0, 20000.0, 20000.0, 2000000.0])  # 位置控制增益

    # Kd_kinova = np.array([300.0, 100.0, 100.0, 100.0, 100.0, 300.0, 300.0])   # 微分控制增益
    Kp_kinova = np.array(
        [2200.0, 1750.0, 1200.0, 1500.0, 1500.0, 800.0, 800.0])  # 位置控制增益

    Kd_kinova = np.array(
        [100.0, 50.0, 50.0, 50.0, 10.0, 10.0, 10.0])   # 微分控制增益
    # Kp_kinova = np.array([0.0]*7)  # 位置控制增益
    # Ki_kinova = np.array([0.0]*7)
    # Kd_kinova = np.array([0.0]*7)

    # 加载模型
    model_file = 'experiment/tongbot_hingecabinet_scene.xml'  #? 导入的Mujoco的模型，不需要先启动python demo_test.py这个脚本，这个脚本只是为了展示Mujoco的模型，此代码会直接打开仿真环境的。
    model = mujoco.MjModel.from_xml_path(model_file)
    data = mujoco.MjData(model)

    # 设置仿真步长
    model.opt.timestep = dt

    # 获取关节ID
    # 底盘关节
    base_joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
    base_joint_ids = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in base_joint_names]
    base_qpos_adrs = [model.jnt_qposadr[jid] for jid in base_joint_ids]
    base_qvel_adrs = [model.jnt_dofadr[jid] for jid in base_joint_ids]
    #? 通过joint的名称获取joint的id，然后通过id获取qpos和qvel在data中的地址，即获取位置和速度

    # Kinova关节
    kinova_joint_names = [f'joint_{i}' for i in range(1, 8)]
    kinova_joint_ids = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinova_joint_names]
    kinova_qpos_adrs = [model.jnt_qposadr[jid] for jid in kinova_joint_ids]
    kinova_qvel_adrs = [model.jnt_dofadr[jid] for jid in kinova_joint_ids]
    #? 同样的，获取机械臂的关节id，然后获取位置和速度

    # 动态障碍物关节
    dynamic_obstacle_joint_names = ['x_translation', 'y_translation']
    dynamic_obstacle_joint_ids = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in dynamic_obstacle_joint_names]
    dynamic_obstacle_qpos_adrs = [model.jnt_qposadr[jid] for jid in dynamic_obstacle_joint_ids]
    dynamic_obstacle_qvel_adrs = [model.jnt_dofadr[jid] for jid in dynamic_obstacle_joint_ids]

    print(f"底盘关节索引: {base_joint_ids}")
    print(f"机械臂关节索引: {kinova_joint_ids}")
    print(f"动态障碍物关节索引: {dynamic_obstacle_joint_ids}")

    # 底盘执行器 (速度控制)
    base_actuator_names = ["velocity_x", "velocity_y", "velocity_yaw"]
    base_actuator_ids = [model.actuator(
        name).id for name in base_actuator_names]
    #? 通过底盘actuator的名称获取底盘actuator的id

    # 机械臂执行器 (力矩控制)
    kinova_actuator_names = [f"joint_t{i}" for i in range(1, 8)]
    kinova_actuator_ids = [model.actuator(
        name).id for name in kinova_actuator_names]
    #? 同样的，获取机械臂的actuator的id

    # 动态障碍物执行器 (速度控制)
    dynamic_obstacle_actuator_names = ['x_translation', 'y_translation']
    dynamic_obstacle_actuator_ids = [model.actuator(
        name).id for name in dynamic_obstacle_actuator_names]

    print(f"底盘执行器索引: {base_actuator_ids}")
    print(f"机械臂执行器索引: {kinova_actuator_ids}")
    print(f"动态障碍物执行器索引: {dynamic_obstacle_actuator_ids}")

    # 读取轨迹文件
    csv_file = 'test_place.csv'
    trajectory = read_trajectory_csv(csv_file)
    if len(trajectory) == 0:
        print("Error: Trajectory file is empty!")
        return

    # 计算期望速度
    desired_velocities = compute_velocities(trajectory, dt)
    desired_accelerations = compute_accelerations(desired_velocities, dt)
    #? 这一段是从csv文件中，计算出每一个关节的期望速度和期望加速度，这个在MPC模块中是直接可以从状态向量qva读到的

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

    # 记录Kinova每步的期望加速度和控制力
    kinova_desired_acc_list = []
    kinova_ctrl_list = []
    #? 上面的新建列表都是为了记录过程中的数据，后续画出数据图，来调节PID和PD参数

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

            # 第一阶段：移动到初始位置并暂停
            initial_pos = trajectory[0]

            # 设置底盘初始位置
            data.qpos[base_qpos_adrs] = initial_pos[:3]

            # 设置Kinova初始位置
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
            # data_kinova.qpos[:] = initial_pos[3:10]  # 设置Kinova初始位置

            # 设置动态障碍物初始位置
            data.qpos[dynamic_obstacle_joint_ids] = [-5.0, -5.0]

            # 重置速度
            data.qvel[base_qvel_adrs] = [0, 0, 0]
            data.qvel[kinova_qvel_adrs] = [0]*7
            # data_kinova.qvel[:] = [0]*7  # 重置Kinova速度
            data.qvel[dynamic_obstacle_joint_ids] = [0, 0]

            mujoco.mj_step(model, data)
            viewer.sync()
            #? 让tongbot处于csv文件中的初始位置
            #? 上面这步类似于Rviz的感觉，直接将位置和速度设置进行，更新仿真状态，直接指定的意思
            #? 但是使用的是mj_step，属于是物理仿真，所以即使设置好了，在仿真的时候，还是会和你设置的值，有一定的误差
            #? 但是如果使用的是mj_forward的话，就完全是按照你设置的值进行的，没有物理仿真

            print(
                f"Moving to initial position and pausing for {pause_duration} seconds...")
            start_time = time.time()
            while time.time() - start_time < pause_duration:  # 初始暂停2.0s
                # 设置底盘初始位置
                data.qpos[base_qpos_adrs] = initial_pos[:3]

                # 设置Kinova初始位置
                data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
                # data_kinova.qpos[:] = initial_pos[3:10]  # 设置Kinova初始位置

                # 重置速度
                data.qvel[base_qvel_adrs] = [0, 0, 0]
                data.qvel[kinova_qvel_adrs] = [0]*7
                # data_kinova.qvel[:] = [0]*7  # 重置Kinova速度

                mujoco.mj_step(model, data)
                # mujoco.mj_step(model_kinova, data_kinova)
                viewer.sync()
                time.sleep(dt)

                #? 这个的作用是让tongbot保持初始位姿2s

            data.eq_active[0] = 1  # 激活约束 #? weld Mujoco的焊点约束，使其保持机械臂末端和柜子把手的相对位置关系，来模拟夹持动作

            # 记录weld初始对齐时的相对位姿（在bracelet_link坐标系下）
            body1_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, "bracelet_link")
            body2_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, "bottom_right_handle")
            pos1 = data.body(body1_id).xpos.copy()
            mat1 = data.body(body1_id).xmat.reshape(3, 3)
            pos2 = data.body(body2_id).xpos.copy()
            mat2 = data.body(body2_id).xmat.reshape(3, 3)
            #? 获取指定ID的body的位姿和姿态矩阵，来计算weld约束的初始相对位置和姿态，这个之后，会作为一种报错检验
            #? 将会给RPY和XYZ设置一些阈值，如果超出这个阈值，那么就认为夹持失败，或者夹持不稳定，视为实验失败

            def mat2euler(mat):
                return R.from_matrix(mat).as_euler('xyz', degrees=False)
            # handle在bracelet_link坐标系下的初始位置和姿态
            init_rel_pos = np.dot(mat1.T, (pos2 - pos1))
            print(f"Initial relative position: {init_rel_pos}")
            init_rel_rot = np.dot(mat1.T, mat2)
            init_rel_rpy = mat2euler(init_rel_rot)
            #? 计算XYZ和RPY的代码

            # 第二阶段：轨迹跟踪
            print("Starting trajectory tracking...")
            sim_time = 0.0
            traj_index = 0
            while viewer.is_running() and traj_index < len(trajectory):
                iter_start = time.perf_counter()   # 每次迭代开始计时
                # 获取当前状态
                # pdb.set_trace()  # 在第250行左右添加断点
                # print(1)
                current_base_pos = data.qpos[base_qpos_adrs]
                current_base_vel = data.qvel[base_qvel_adrs]

                current_kinova_pos = data.qpos[kinova_qpos_adrs]
                current_kinova_vel = data.qvel[kinova_qvel_adrs]
                #? 获取当前的关节位置和速度，这是用来记录的

                # 获取期望状态
                desired_base_pos = trajectory[traj_index][:3]
                desired_base_vel = desired_velocities[traj_index][:3]

                desired_kinova_pos = trajectory[traj_index][3:10]
                desired_kinova_vel = desired_velocities[traj_index][3:10]
                desired_kinova_acc = desired_accelerations[traj_index][3:10]
                desired_base_acc = desired_accelerations[traj_index][:3]
                #? 这一段是获取当前时刻的期望位置，速度和加速度

                # 计算误差（处理角度环绕）
                base_error = desired_base_pos - current_base_pos
                base_error[2] = angle_diff(
                    desired_base_pos[2], current_base_pos[2])

                kinova_pos_error = desired_kinova_pos - current_kinova_pos
                kinova_vel_error = desired_kinova_vel - current_kinova_vel
                #? 计算位置误差和速度误差

                # 处理关节角度环绕（如果适用）
                for i in range(7):
                    kinova_pos_error[i] = angle_diff(
                        desired_kinova_pos[i], current_kinova_pos[i])

                # PID控制（带前馈） - 底盘
                integral_error_base += base_error * dt # 积分误差更新
                base_derivative = (base_error - prev_error_base) / dt # 微分误差计算
                base_control = Kp_base * base_error + Ki_base * \
                    integral_error_base + Kd_base * base_derivative + desired_base_vel # PID控制计算
                prev_error_base = base_error.copy()

                # PID控制（带前馈） - Kinova (位置控制)
                # kinova_qdd_des = Kp_kinova * kinova_pos_error + Kd_kinova * kinova_vel_error
                # tongbot_qdd_des = np.concatenate(np.zeros(3), kinova_qdd_des) # 整体的qdd，底盘期望加速度设为0（因为是速度控制），但是还有很多从动的joint
                kinova_qdd_des = desired_kinova_acc + Kp_kinova * \
                    kinova_pos_error + Kd_kinova * kinova_vel_error # PD控制计算,这里还是加上了期望加速度
                    #? 我在这里尝试了一下，只使用PD控制，不加期望加速度，发现误差并不会有明显的变化。

                # 设置控制信号
                # 底盘使用速度控制 (索引14-16)
                # data.ctrl[14] = base_control[0]  # claw_free_1 (x)
                # data.ctrl[15] = base_control[1]  # claw_free_2 (y)
                # data.ctrl[16] = base_control[2]  # claw_free_3 (yaw)
                for idx, act_id in enumerate(base_actuator_ids):
                    data.ctrl[act_id] = base_control[idx]  #? 底盘的控制量的赋值，赋值速度

                # Kinova使用力控制 (索引0-6)
                # 逆动力学计算
                # 设置整个系统的期望加速度
                # 底盘期望加速度设为0 (速度控制)
                # data_kinova.qpos[:] = current_kinova_pos  # 设置当前关节位置
                # data_kinova.qvel[:] = current_kinova_vel  # 设置当前关
                # 记录本步的期望加速度
                kinova_desired_acc_list.append(kinova_qdd_des.copy())

                # 机械臂使用PD计算出的期望加速度
                data.qacc[:] = 0  # 全部初始化为0
                # 设置机械臂关节的期望加速度
                for idx, joint_id in enumerate(kinova_joint_ids):
                    data.qacc[joint_id] = kinova_qdd_des[idx]
                #? 把机械臂的期望加速度赋值给data.qacc

                # for idx, joint_id in enumerate(base_joint_ids):
                #     data.qacc[joint_id] = desired_base_acc[idx]  # 底盘关节加速度设为0

                # 计算逆动力学扭矩
                # torques = kinova_calculator.calculate_id(current_kinova_pos, current_kinova_vel, kinova_qdd_des)
                mujoco.mj_inverse(model, data)  # 计算逆动力学
                #? 所以，这里的实践中常用的动力学公式是M(q)qdd + C(q,qd)qd + g(q) = tau
                #? 其中qdd是加速度，是通过qdd_desired + Kd * (qd_desired - qd) + Kp * (q_desired - q)计算得到的,qd是实际的速度
                #? 所以，在真机实验当中，如果使用Mujoco的库，来计算，那么就要赋值data.qacc，data.qpos，data.qvel，然后调用mj_inverse，不要调用forward或者step，以及Viewr，可以参考一下Mink

                # # 设置机械臂关节的期望加速度
                for idx, joint_id in enumerate(kinova_joint_ids):
                    act_id = kinova_actuator_ids[idx]
                    data.ctrl[act_id] = data.qfrc_inverse[joint_id]  # 设置力矩控制信号
                    #? qfrc_inverse读取逆运动学计算之后的力矩，然后赋值给力矩控制的actuator

                # 记录本步的ctrl力
                ctrl_this_step = [data.ctrl[act_id]
                                    for act_id in kinova_actuator_ids]
                kinova_ctrl_list.append(ctrl_this_step)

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
                desired_kinova_velocities_list.append(
                    desired_kinova_vel.copy())
                kinova_position_errors.append(kinova_pos_error.copy())
                #? 存储数据，方便可视化，调试

                # 步进仿真
                # mujoco.mj_forward(model, data)  # 前向动力学
                mujoco.mj_step(model, data) #? 积分，物理仿真
                # mujoco.mj_step(model_kinova, data_kinova)
                viewer.sync()

                # pdb.set_trace()  # 在第250行左右添加断点

                # 更新时间
                sim_time += dt
                #=====================================  这个在调试的时候可能会设置为0，让其一直保持在初始位姿  =================================================
                traj_index += 1

                # print(model.eq_data)

                # if traj_index >= 200:
                #     model.eq_data[0, 3:6] = np.array([0, 0.0, 0.24])
                #     model.eq_data[0, 6:10] = np.array([0, 0, 1, 0])

                # 检查weld约束违背（bracelet_link坐标系下）
                pos1 = data.body(body1_id).xpos
                mat1 = data.body(body1_id).xmat.reshape(3, 3)
                pos2 = data.body(body2_id).xpos
                mat2 = data.body(body2_id).xmat.reshape(3, 3)
                rel_pos = np.dot(mat1.T, (pos2 - pos1))
                rel_rot = np.dot(mat1.T, mat2)
                rel_rpy = mat2euler(rel_rot)
                pos_error = np.linalg.norm(rel_pos - init_rel_pos)
                rpy_error = np.abs(rel_rpy - init_rel_rpy)
                if pos_error > 0.005 or np.any(rpy_error > np.deg2rad(2)):
                    print(
                        f"rel_pos_for_body1: {rel_pos}, rel_rpy_for_body1: {np.rad2deg(rel_rpy)}")
                    print(
                        f"rel_pos_for_init: {pos_error}, rel_rpy_init_degree: {np.rad2deg(rpy_error)}")
                    # raise RuntimeError(
                    #     f"Weld约束违背过大！（bracelet_link系）相对位置偏差: {pos_error:.4f} m, 相对姿态偏差: {np.rad2deg(rpy_error)} deg")
                #? 这一步就是通过计算XYZ和RPY的误差，来判断weld约束是否违背，进而判断夹持是否满足

                # 记录本次迭代耗时
                iter_elapsed = time.perf_counter() - iter_start
                #换算成ms
                print(f"Iteration time: {iter_elapsed*1000:.2f} ms")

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

        kinova_desired_acc = np.array(
            kinova_desired_acc_list)  # shape: [步数, 7]
        # shape: [步数, 7]
        kinova_ctrl = np.array(kinova_ctrl_list)

        # ==========================  这一段是把存储的数据，可视化画出来，辅助debug调试  =========================================

        # 单位转换因子
        m_to_cm = 100  # 米转厘米
        rad_to_deg = 180 / np.pi  # 弧度转角度

        # 1. 创建以年月日时分命名的文件夹
        now = datetime.datetime.now()
        result_dir = now.strftime("pid_test_results/%Y%m%d_%H%M")
        os.makedirs(result_dir, exist_ok=True)

        # 2. 保存输入文件名和参数
        info = {
            "xml_file": model_file,
            "csv_file": csv_file,
            "Kp_base": Kp_base.tolist(),
            "Ki_base": Ki_base.tolist(),
            "Kd_base": Kd_base.tolist(),
            "Kp_kinova": Kp_kinova.tolist(),
            "Kd_kinova": Kd_kinova.tolist()
        }
        with open(os.path.join(result_dir, 'run_info.json'), 'w') as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

        # ================== 底盘绘图 ==================
        fig_base, axs_base = plt.subplots(4, 3, figsize=(18, 16))
        fig_base.suptitle(
            'Dingo Base Control Results (Position Control)', fontsize=16)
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
            axs_base[0, i].set_ylabel(
                f'{base_labels[i]} ({base_pos_units[i]})')
            axs_base[0, i].legend()
            axs_base[0, i].grid(True)

            # 位置误差 (转换为厘米/度)
            error = base_position_errors[:, i] * \
                (m_to_cm if i < 2 else rad_to_deg)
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

        fig_acc, axs_acc = plt.subplots(1, 7, figsize=(28, 4))
        fig_acc.suptitle('Kinova Joint Desired Acceleration', fontsize=16)
        for i in range(7):
            axs_acc[i].plot(times, kinova_desired_acc[:, i], 'b-', label='Desired Acc')
            axs_acc[i].set_title(f'Joint {i+1}')
            axs_acc[i].set_xlabel('Time (s)')
            axs_acc[i].set_ylabel('Acc (rad/s²)')
            axs_acc[i].legend()
            axs_acc[i].grid(True)


        fig_ctrl, axs_ctrl = plt.subplots(1, 7, figsize=(28, 4))
        fig_ctrl.suptitle('Kinova Joint Control Torque', fontsize=16)
        for i in range(7):
            axs_ctrl[i].plot(times, kinova_ctrl[:, i], 'm-', label='Ctrl Torque')
            axs_ctrl[i].set_title(f'Joint {i+1}')
            axs_ctrl[i].set_xlabel('Time (s)')
            axs_ctrl[i].set_ylabel('Torque (Nm)')
            axs_ctrl[i].legend()
            axs_ctrl[i].grid(True)

        plt.show()
        # # 保存图表
        # fig_base.savefig(os.path.join(result_dir, 'base_position_control_results.png'))
        # fig_kinova.savefig(os.path.join(result_dir, 'kinova_position_control_results.png'))
        # fig_acc.savefig(os.path.join(result_dir, 'kinova_desired_acceleration.png'))
        # fig_ctrl.savefig(os.path.join(result_dir, 'kinova_joint_ctrl_torque.png'))



if __name__ == "__main__":

    main_kinova_effort_control()
