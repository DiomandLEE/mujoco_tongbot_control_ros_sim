import numpy as np
import matplotlib.pyplot as plt
import csv
import mujoco
import time
import mujoco.viewer
from scipy.spatial.transform import Rotation as R

#! 本来想把之前都写成一个ros节点，这个是使用copliot gpt5-mini生成的，看不懂，感觉不对。

# 新增 ROS 相关导入和线程库
import rospy
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import threading

# 这个文件是测试之后，成功的控制tongbot的10个关节的文件，起到的作用是读取csv文件中的期望位置和差分得到的期望速度，
# 然后小车使用的是前馈PID的速度控制，机械臂使用的是PD控制计算的加速度，然后通过动力学计算得到的力矩控制机械臂
# 具体的一些实现注释在下面。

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
    dt = 0.01  # 控制周期 (10ms)
    pause_duration = 2.0  # 初始暂停时间 (秒) #? 这个是初始时刻暂停2s，帮助观察初始位置

    # 是否使用 ROS 订阅作为期望输入（默认 True）。如果为 False，则回退到 CSV 文件读取模式。
    use_ros = True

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

    # 获取关节ID（与原代码一致）
    base_joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
    base_joint_ids = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in base_joint_names]
    base_qpos_adrs = [model.jnt_qposadr[jid] for jid in base_joint_ids]
    base_qvel_adrs = [model.jnt_dofadr[jid] for jid in base_joint_ids]

    kinova_joint_names = [f'joint_{i}' for i in range(1, 8)]
    kinova_joint_ids = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinova_joint_names]
    kinova_qpos_adrs = [model.jnt_qposadr[jid] for jid in kinova_joint_ids]
    kinova_qvel_adrs = [model.jnt_dofadr[jid] for jid in kinova_joint_ids]

    base_actuator_names = ["velocity_x", "velocity_y", "velocity_yaw"]
    base_actuator_ids = [model.actuator(name).id for name in base_actuator_names]
    kinova_actuator_names = [f"joint_t{i}" for i in range(1, 8)]
    kinova_actuator_ids = [model.actuator(name).id for name in kinova_actuator_names]

    print(f"底盘关节索引: {base_joint_ids}")
    print(f"机械臂关节索引: {kinova_joint_ids}")
    print(f"底盘执行器索引: {base_actuator_ids}")
    print(f"机械臂执行器索引: {kinova_actuator_ids}")

    # --- 替代CSV：使用ROS订阅获取期望状态 ---
    # desired arrays: 全系统按顺序 [base(3), kinova(7)]
    desired_base_pos = np.zeros(3)
    desired_base_vel = np.zeros(3)
    desired_kinova_pos = np.zeros(7)
    desired_kinova_vel = np.zeros(7)
    _des_lock = threading.Lock()
    _prev_desired_kinova_vel = np.zeros(7)
    _have_desired_from_ros = False

    # 初始化回退变量（确保后续引用不会出错）
    csv_file = None
    trajectory = None
    desired_velocities = None
    desired_accelerations = None

    # 预定义 ROS 线程控制变量，避免 finally 中未定义的引用
    stop_event = None
    ros_detector_thread = None

    # ROS 回调：基于 Odometry（或含 pose/twist 的消息）更新底盘期望
    def base_odometry_callback(msg: Odometry):
        global desired_base_pos, desired_base_vel, _have_desired_from_ros
        with _des_lock:
            # 位置
            desired_base_pos[0] = msg.pose.pose.position.x
            desired_base_pos[1] = msg.pose.pose.position.y
            # 四元数转 yaw（取 z 轴欧拉角）
            q = msg.pose.pose.orientation
            try:
                yaw = R.from_quat([q.x, q.y, q.z, q.w]).as_euler('xyz', degrees=False)[2]
            except Exception:
                yaw = 0.0
            desired_base_pos[2] = yaw
            # 速度
            desired_base_vel[0] = msg.twist.twist.linear.x
            desired_base_vel[1] = msg.twist.twist.linear.y
            desired_base_vel[2] = msg.twist.twist.angular.z
            _have_desired_from_ros = True

    # ROS 回调：JointState 更新机械臂期望（需要前 7 个关节）
    def kinova_jointstate_callback(msg: JointState):
        global desired_kinova_pos, desired_kinova_vel, _have_desired_from_ros
        with _des_lock:
            if len(msg.position) >= 7:
                desired_kinova_pos[:] = np.array(msg.position[:7])
            # 如果消息里带速度则直接用，否则会在主循环中数值求导
            if len(msg.velocity) >= 7:
                desired_kinova_vel[:] = np.array(msg.velocity[:7])
            _have_desired_from_ros = True

    # 状态检测线程：200Hz 打印（或发布）当前关节值
    def state_detector_thread_fn(stop_event, model, data, base_qpos_adrs, kinova_qpos_adrs, base_joint_names, kinova_joint_names):
        pub = None
        try:
            pub = rospy.Publisher('/mujoco/state_detector/joint_states', JointState, queue_size=1)
        except Exception:
            pub = None

        rate_hz = 200.0
        period = 1.0 / rate_hz
        while not stop_event.is_set():
            # 读取当前状态（从 data 中读）
            try:
                with _des_lock:
                    base_vals = data.qpos[base_qpos_adrs].copy()
                    base_vels = data.qvel[base_qpos_adrs].copy()
                    kinova_vals = data.qpos[kinova_qpos_adrs].copy()
                    kinova_vels = data.qvel[kinova_qpos_adrs].copy()
            except Exception:
                # 在仿真还没初始化好时，跳过一次
                time.sleep(period)
                continue

            # 打印到终端（简洁格式）
            print(f"[StateDetector 200Hz] base_pos: {np.round(base_vals,4)}, base_vel: {np.round(base_vels,4)}")
            print(f"[StateDetector 200Hz] kinova_pos: {np.round(kinova_vals,4)}")

            # 如果 ROS 可用，则发布 JointState
            if pub is not None:
                try:
                    js = JointState()
                    if rospy.core.is_initialized():
                        js.header.stamp = rospy.Time.now()
                    js.name = list(base_joint_names) + list(kinova_joint_names)
                    js.position = list(base_vals) + list(kinova_vals)
                    js.velocity = list(base_vels) + list(kinova_vels)
                    pub.publish(js)
                except Exception:
                    pass

            time.sleep(period)

    # 如果系统有rospy，初始化节点（实际订阅在 use_ros 分支中创建）
    try:
        if not rospy.core.is_initialized():
            rospy.init_node('mujoco_ros_bridge', anonymous=True, disable_signals=True)
    except Exception:
        pass
    # 不在此处创建订阅器，订阅器将在 use_ros=True 的分支中创建

    # 读取轨迹文件 或 使用 ROS
    # 后续根据 use_ros 分支创建订阅器或读取CSV（见下面的 if use_ros: 分支）

    # 初始化记录器（和原有记录器分开）
    times = []
    actual_base_positions = []
    actual_base_velocities = []
    desired_base_positions_list = []
    desired_base_velocities_list = []
    base_control_signals = []
    base_position_errors = []

    actual_kinova_positions = []
    actual_kinova_velocities = []
    desired_kinova_positions_list = []
    desired_kinova_velocities_list = []
    kinova_position_errors = []
    kinova_desired_acc_list = []
    kinova_ctrl_list = []

    integral_error_base = np.zeros(3)
    prev_error_base = np.zeros(3)
    kinova_pos_error = np.zeros(7)

    # 状态检测器：200Hz，记录并（可选）打印当前所有joint状态
    detector_times = []
    detector_qpos = []
    detector_qvel = []
    running = threading.Event()
    running.set()

    def state_detector():
        rate = 1.0 / 200.0
        counter = 0
        while running.is_set():
            t0 = time.time()
            # 读取当前qpos/qvel
            # 使用深拷贝以避免竞态
            qpos = data.qpos.copy()
            qvel = data.qvel.copy()
            detector_times.append(time.time())
            detector_qpos.append(qpos.copy())
            detector_qvel.append(qvel.copy())
            if counter % 200 == 0:  # 每1秒打印一次简要信息
                print(f"[detector] qpos[:10]={qpos[:10]}")
            counter += 1
            elapsed = time.time() - t0
            to_sleep = max(0, rate - elapsed)
            time.sleep(to_sleep)

    detector_thread = threading.Thread(target=state_detector, daemon=True)
    detector_thread.start()

    try:
        # 启动Mujoco查看器
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20

            # 第一阶段：移动到初始位置并暂停
            initial_pos = None
            # 如果使用 ROS，等待首个期望消息以确定初始位置
            if use_ros:
                print("Waiting for first desired message from ROS topics...")
                wait_start = time.time()
                while not _have_desired_from_ros and time.time() - wait_start < 5.0:
                    time.sleep(0.01)
                with _des_lock:
                    initial_pos = np.concatenate((desired_base_pos.copy(), desired_kinova_pos.copy()))
                # 如果超时，则使用当前仿真 qpos 作为初始
                if initial_pos is None or len(initial_pos) < 10:
                    initial_pos = np.concatenate((data.qpos[base_qpos_adrs].copy(), data.qpos[kinova_qpos_adrs].copy()))
            else:
                initial_pos = trajectory[0]

            # 设置底盘初始位置
            data.qpos[base_qpos_adrs] = initial_pos[:3]

            # 设置Kinova初始位置
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
            # data_kinova.qpos[:] = initial_pos[3:10]  # 设置Kinova初始位置

            # 重置速度
            data.qvel[base_qvel_adrs] = [0, 0, 0]
            data.qvel[kinova_qvel_adrs] = [0]*7

            mujoco.mj_step(model, data)
            viewer.sync()

            print(
                f"Moving to initial position and pausing for {pause_duration} seconds...")
            start_time = time.time()
            while time.time() - start_time < pause_duration:  # 初始暂停2.0s
                # 设置底盘初始位置
                data.qpos[base_qpos_adrs] = initial_pos[:3]

                # 设置Kinova初始位置
                data.qpos[kinova_qpos_adrs] = initial_pos[3:10]

                # 重置速度
                data.qvel[base_qvel_adrs] = [0, 0, 0]
                data.qvel[kinova_qvel_adrs] = [0]*7

                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)

            data.eq_active[0] = 1  # 激活约束

            # 记录weld初始对齐时的相对位姿（在bracelet_link坐标系下）
            body1_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, "bracelet_link")
            body2_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, "bottom_right_handle")
            pos1 = data.body(body1_id).xpos.copy()
            mat1 = data.body(body1_id).xmat.reshape(3, 3)
            pos2 = data.body(body2_id).xpos.copy()
            mat2 = data.body(body2_id).xmat.reshape(3, 3)

            def mat2euler(mat):
                return R.from_matrix(mat).as_euler('xyz', degrees=False)
            # handle在bracelet_link坐标系下的初始位置和姿态
            init_rel_pos = np.dot(mat1.T, (pos2 - pos1))
            print(f"Initial relative position: {init_rel_pos}")
            init_rel_rot = np.dot(mat1.T, mat2)
            init_rel_rpy = mat2euler(init_rel_rot)

            # 第二阶段：轨迹跟踪
            print("Starting trajectory tracking...")
            sim_time = 0.0
            traj_index = 0
            # 如果使用 ROS，则不以 traj_index 为主，使用持续的消息；否则以 csv 的索引遍历
            while viewer.is_running() and (traj_index < len(trajectory) if trajectory is not None else True):
                # 记录循环开始时间（用于频率控制）
                loop_start = time.time()
                # 获取当前状态
                current_base_pos = data.qpos[base_qpos_adrs]
                current_base_vel = data.qvel[base_qvel_adrs]

                current_kinova_pos = data.qpos[kinova_qpos_adrs]
                current_kinova_vel = data.qvel[kinova_qvel_adrs]

                # 获取期望状态：如果使用 ROS，从共享变量读取；否则从 trajectory 中读取
                if use_ros:
                    with _des_lock:
                        tmp_desired_base_pos = desired_base_pos.copy()
                        tmp_desired_base_vel = desired_base_vel.copy()
                        tmp_desired_kinova_pos = desired_kinova_pos.copy()
                        tmp_desired_kinova_vel = desired_kinova_vel.copy()
                    # 估算期望加速度（数值微分）
                    desired_kinova_acc = (tmp_desired_kinova_vel - _prev_desired_kinova_vel) / dt
                    _prev_desired_kinova_vel[:] = tmp_desired_kinova_vel.copy()
                    desired_base_acc = np.zeros(3)
                    # 赋值为局部变量用于后续计算
                    desired_base_pos = tmp_desired_base_pos
                    desired_base_vel = tmp_desired_base_vel
                    desired_kinova_pos = tmp_desired_kinova_pos
                    desired_kinova_vel = tmp_desired_kinova_vel
                else:
                    desired_base_pos = trajectory[traj_index][:3]
                    desired_base_vel = desired_velocities[traj_index][:3]

                    desired_kinova_pos = trajectory[traj_index][3:10]
                    desired_kinova_vel = desired_velocities[traj_index][3:10]
                    desired_kinova_acc = desired_accelerations[traj_index][3:10]
                    desired_base_acc = desired_accelerations[traj_index][:3]

                # 计算误差（处理角度环绕）
                base_error = desired_base_pos - current_base_pos
                base_error[2] = angle_diff(
                    desired_base_pos[2], current_base_pos[2])

                kinova_pos_error = desired_kinova_pos - current_kinova_pos
                kinova_vel_error = desired_kinova_vel - current_kinova_vel

                # 处理关节角度环绕（如果适用）
                for i in range(7):
                    kinova_pos_error[i] = angle_diff(
                        desired_kinova_pos[i], current_kinova_pos[i])

                # 底盘PID（带前馈）
                integral_error_base += base_error * dt
                base_derivative = (base_error - prev_error_base) / dt
                base_control = Kp_base * base_error + Ki_base * integral_error_base + Kd_base * base_derivative + desired_base_vel
                prev_error_base = base_error.copy()

                # Kinova PD + 期望加速度
                kinova_qdd_des = desired_kinova_acc + Kp_kinova * kinova_pos_error + Kd_kinova * kinova_vel_error

                # 应用控制
                for idx, act_id in enumerate(base_actuator_ids):
                    data.ctrl[act_id] = base_control[idx]

                # 设置期望加速度用于逆动力学（只在关节索引处写入）
                data.qacc[:] = 0
                for idx, joint_id in enumerate(kinova_joint_ids):
                    data.qacc[joint_id] = kinova_qdd_des[idx]

                # 逆动力学
                mujoco.mj_inverse(model, data)
                for idx, joint_id in enumerate(kinova_joint_ids):
                    act_id = kinova_actuator_ids[idx]
                    data.ctrl[act_id] = data.qfrc_inverse[joint_id]

                # 记录数据（同原逻辑）
                times.append(sim_time)
                actual_base_positions.append(current_base_pos.copy())
                actual_base_velocities.append(current_base_vel.copy())
                desired_base_positions_list.append(desired_base_pos.copy())
                desired_base_velocities_list.append(desired_base_vel.copy())
                base_control_signals.append(base_control.copy())
                base_position_errors.append(base_error.copy())

                actual_kinova_positions.append(current_kinova_pos.copy())
                actual_kinova_velocities.append(current_kinova_vel.copy())
                desired_kinova_positions_list.append(desired_kinova_pos.copy())
                desired_kinova_velocities_list.append(desired_kinova_vel.copy())
                kinova_position_errors.append(kinova_pos_error.copy())
                kinova_desired_acc_list.append(kinova_qdd_des.copy())
                kinova_ctrl_list.append([data.ctrl[act_id] for act_id in kinova_actuator_ids])

                # 步进仿真
                mujoco.mj_step(model, data)
                viewer.sync()

                # 循环频率控制，确保约200Hz
                loop_elapsed = time.time() - loop_start
                sleep_time = max(0, dt - loop_elapsed)
                time.sleep(sleep_time)
                sim_time += dt

    except KeyboardInterrupt:
        print("Simulation interrupted by user")
    finally:
        running.clear()
        detector_thread.join(timeout=1.0)
        # 如果启用了 ROS 发布器线程，停止并 join
        try:
            if use_ros:
                stop_event.set()
                ros_detector_thread.join(timeout=1.0)
        except Exception:
            pass

        # 原有的保存/绘图逻辑继续复用（这里不重复全文），将列表转为数组
        times = np.array(times)
        actual_base_positions = np.array(actual_base_positions)
        actual_base_velocities = np.array(actual_base_velocities)
        desired_base_positions = np.array(desired_base_positions_list)
        desired_base_velocities = np.array(desired_base_velocities_list)
        base_control_signals = np.array(base_control_signals)
        base_position_errors = np.array(base_position_errors)

        actual_kinova_positions = np.array(actual_kinova_positions)
        actual_kinova_velocities = np.array(actual_kinova_velocities)
        desired_kinova_positions = np.array(desired_kinova_positions_list)
        desired_kinova_velocities = np.array(desired_kinova_velocities_list)
        kinova_position_errors = np.array(kinova_position_errors)

        kinova_desired_acc = np.array(kinova_desired_acc_list)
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
