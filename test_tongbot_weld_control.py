import numpy as np
import matplotlib.pyplot as plt
import csv
import mujoco
import time
import mujoco.viewer

import os
import datetime
import json
import shutil
import transforms3d

#? 这个是不同于test_pid_tongbot_for_joint2.py的一个新的控制weld约束开启或者关闭的代码
#? 这个是添加了一些phase的逻辑实现，在代码中进行注释。

#? 这个最终的代码是测试了go-pick过程，夹取(暂停)过程，place过程，weld约束生效的时间是夹取过程结尾
#? 相比于test_pid_tongbot_for_joint2.py只关注place过程，这个代码更加完整，都是测试代码
#? 并且给了一些画图的创意，可以画出夹取事件发生的时间点，以及更改颜色背景。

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
                all_values = [float(val) for val in row]
                positions.append(all_values)
    return np.array(positions)

# 计算期望速度（使用中心差分）
def compute_velocities(positions, dt):
    n = len(positions)
    velocities = np.zeros((n, len(positions[0])))

    if n > 1:
        velocities[0] = (positions[1] - positions[0]) / dt
        for i in range(1, n-1):
            velocities[i] = (positions[i+1] - positions[i-1]) / (2 * dt)
        velocities[-1] = (positions[-1] - positions[-2]) / dt
    return velocities

def compute_accelerations(velocities, dt):
    n = len(velocities)
    accelerations = np.zeros((n, velocities.shape[1]))

    if n > 1:
        accelerations[0] = (velocities[1] - velocities[0]) / dt
        for i in range(1, n-1):
            accelerations[i] = (velocities[i+1] - velocities[i-1]) / (2 * dt)
        accelerations[-1] = (velocities[-1] - velocities[-2]) / dt
    return accelerations

#? =====================  计算两个位姿之间的相对位姿,是机械臂的link和被操作物体上的link  ===============================

# 计算两个位姿之间的相对位姿
def compute_relative_pose(pose1, pose2):
    # pose1 和 pose2 都是 (x, y, z, qx, qy, qz, qw) 格式
    # pose1是机械臂的link，pose2是被操作物体上的link

    pos1 = pose1[:3]
    quat1 = pose1[3:]
    pos2 = pose2[:3]
    quat2 = pose2[3:]

    # 计算相对位置
    rel_pos = pos2 - pos1 #? 这里是pose2相对于pose1的位置，pos2和pos1都是世界坐标系下的位置

    # 计算相对旋转
    rot1_inv = transforms3d.quaternions.quat2mat(quat1).T
    rot2 = transforms3d.quaternions.quat2mat(quat2)
    rel_rot = np.dot(rot1_inv, rot2)

    # 将相对旋转转换为欧拉角（弧度）
    rel_euler = transforms3d.euler.mat2euler(rel_rot, 'sxyz')

    # 计算距离
    distance = np.linalg.norm(rel_pos)

    # 这里返回相对位置，是返回的是rel_pos在pose2系下的坐标
    # 将相对位置转换到 pose2 坐标系下
    rot2_inv = transforms3d.quaternions.quat2mat(quat2).T  # pose2的逆旋转矩阵
    rel_pos_pose2 = np.dot(rot2_inv, rel_pos)

    return np.concatenate([rel_pos_pose2, rel_euler, [distance]])

    #? 计算后的相对位姿就是作为是否active weld约束的依据

def main_kinova_grasp_control():
    # 参数设置
    dt = 0.01  # 控制周期
    initial_pause_duration = 2.0  # 初始暂停时间
    post_approach_pause_duration = 2.0  # 接近轨迹后的暂停时间
    grasp_distance_threshold = 0.27  # 抓取距离阈值(米) #? 观察的两个link在夹取时的相对距离

    # 底盘PID参数
    # Kp_base = np.array([200.0, 500.0, 100.0]) 原先的
    Kp_base = np.array([100.0, 200.0, 50.0])
    Ki_base = np.array([0.1, 0.9, 0.1])
    Kd_base = np.array([5.0, 5.0, 3.5])

    # Kinova PD控制参数
    Kp_kinova = np.array([2200.0, 1750.0, 1200.0, 1500.0, 1500.0, 800.0, 800.0])
    Kd_kinova = np.array([100.0, 50.0, 50.0, 50.0, 10.0, 10.0, 10.0])

    # 加载模型
    model_file = 'experiment/tongbot_hingecabinet_scene.xml'
    model = mujoco.MjModel.from_xml_path(model_file)
    data = mujoco.MjData(model)
    model.opt.timestep = dt

    # 获取关节ID
    base_joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
    base_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in base_joint_names]
    base_qpos_adrs = [model.jnt_qposadr[jid] for jid in base_joint_ids]
    base_qvel_adrs = [model.jnt_dofadr[jid] for jid in base_joint_ids]

    # Kinova关节
    kinova_joint_names = [f'joint_{i}' for i in range(1, 8)]
    kinova_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinova_joint_names]
    kinova_qpos_adrs = [model.jnt_qposadr[jid] for jid in kinova_joint_ids]
    kinova_qvel_adrs = [model.jnt_dofadr[jid] for jid in kinova_joint_ids]

    # 执行器
    base_actuator_names = ["velocity_x", "velocity_y", "velocity_yaw"]
    base_actuator_ids = [model.actuator(name).id for name in base_actuator_names]

    kinova_actuator_names = [f"joint_t{i}" for i in range(1, 8)]
    kinova_actuator_ids = [model.actuator(name).id for name in kinova_actuator_names]

    # 获取末端执行器(body)和抓取目标(body)的ID
    end_effector_body = "bracelet_link"
    handle_body = "bottom_right_handle"
    end_effector_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, end_effector_body)
    handle_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, handle_body)

    # 获取约束ID
    # 正确的，需要在xml给weld约束起名字
    weld_constraint_name = "grasp_constraint"
    weld_constraint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, weld_constraint_name)
    #? 通过weld约束的名称获取约束的ID，用来后面激活和关闭weld约束

    # 读取轨迹文件
    approach_csv = 'test.csv'
    grasp_csv = 'test_place.csv'

    approach_traj = read_trajectory_csv(approach_csv)
    grasp_traj = read_trajectory_csv(grasp_csv)
    #? 这里是因为go-to-pick和place是两段csv文件的轨迹，所以分开读取，分开变量存储

    if len(approach_traj) == 0 or len(grasp_traj) == 0:
        print("Error: Trajectory files are empty!")
        return

    # 计算期望速度
    approach_velocities = compute_velocities(approach_traj, dt)
    approach_accelerations = compute_accelerations(approach_velocities, dt)
    grasp_velocities = compute_velocities(grasp_traj, dt)
    grasp_accelerations = compute_accelerations(grasp_velocities, dt)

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
    kinova_position_errors = []

    # 抓取数据
    relative_poses = []  # 存储相对位姿 (x, y, z, roll, pitch, yaw, distance)
    grasp_events = []  # 记录抓取事件的时间点
    grasp_active = False
    grasp_time = None

    # Kinova控制数据
    kinova_desired_acc_list = []
    kinova_ctrl_list = []

    # 初始化误差积分
    integral_error_base = np.zeros(3)
    prev_error_base = np.zeros(3)

    # 状态标志
    APPROACH_PHASE = 0
    PAUSE_PHASE = 1
    GRASP_PHASE = 2
    current_phase = APPROACH_PHASE

    #? 所以，这里的APPROACH_PHASE是go-to-pick的阶段，PAUSE_PHASE是go-to-pick之后的暂停阶段，GRASP_PHASE是place阶段

    try:
        # 启动Mujoco查看器
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20

            # 第一阶段：移动到初始位置并暂停
            initial_pos = approach_traj[0]

            # 设置初始位置
            data.qpos[base_qpos_adrs] = initial_pos[:3]
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
            data.qvel[base_qvel_adrs] = [0, 0, 0]
            data.qvel[kinova_qvel_adrs] = [0]*7

            mujoco.mj_step(model, data)
            viewer.sync()

            print(f"Moving to initial position and pausing for {initial_pause_duration} seconds...")
            start_time = time.time()
            while time.time() - start_time < initial_pause_duration:
                # 保持初始位置
                data.qpos[base_qpos_adrs] = initial_pos[:3]
                data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
                data.qvel[base_qvel_adrs] = [0, 0, 0]
                data.qvel[kinova_qvel_adrs] = [0]*7

                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)
            #? 第一段：tongbot移动到go-to-pick的初始位置，并暂停2秒

            # 第二阶段：接近轨迹跟踪
            print("Starting approach trajectory tracking...")
            sim_time = 0.0
            traj_index = 0
            grasp_condition_met = False #? grasp_condition_met是一个标志位，表示是否满足夹取条件
            post_approach_start_time = None

            while viewer.is_running():
                # 获取当前状态
                current_base_pos = data.qpos[base_qpos_adrs]
                current_base_vel = data.qvel[base_qvel_adrs]
                current_kinova_pos = data.qpos[kinova_qpos_adrs]
                current_kinova_vel = data.qvel[kinova_qvel_adrs]

                # 获取末端执行器和把手的位姿
                end_effector_pos = data.body(end_effector_body_id).xpos
                end_effector_quat = data.body(end_effector_body_id).xquat
                handle_pos = data.body(handle_body_id).xpos
                handle_quat = data.body(handle_body_id).xquat
                #? 通过data.body().xpos和xquat获取link的位姿,id是上面代码获取的

                # 计算相对位姿和距离
                end_effector_pose = np.concatenate([end_effector_pos, end_effector_quat])
                handle_pose = np.concatenate([handle_pos, handle_quat])
                #? 将xyz位置和四元数拼接成一个位姿向量
                relative_pose = compute_relative_pose(end_effector_pose, handle_pose)
                #? 计算相对位姿,是机械臂的link和被操作物体上的link的相对xyz和rpy，以及距离
                distance = relative_pose[6]

                #? =======  通过状态机机制，go-to-pick阶段、暂停阶段、place阶段，来得到当前的期望位姿. START ============

                # 状态机控制
                if current_phase == APPROACH_PHASE:
                    # 检查是否完成接近轨迹
                    if traj_index >= len(approach_traj):
                        #? 上面这个是检查是否完成go-to-pick轨迹
                        print("Approach trajectory completed. Starting 2-second pause phase...")
                        current_phase = PAUSE_PHASE
                        post_approach_start_time = sim_time #? 记录进入暂停阶段的时间
                        # 设置期望位置为当前位置
                        # approach_final_pos = approach_traj[-1] #? 之前是把go-to-pick的轨迹的最后一个点作为期望位置
                        approach_final_pos = np.concatenate([data.qpos[base_qpos_adrs], data.qpos[kinova_qpos_adrs]])
                        #? 现在改成了把结束go-to-pick轨迹执行完，当前的tongbot实际位置作为期望位置
                        desired_base_pos = approach_final_pos[:3]
                        desired_kinova_pos = approach_final_pos[3:10] #? 读取当前时刻的位姿，作为PAUSE_PHASE的期望位置
                        # 重置积分项 #? 在注释掉这两行代码之后，好像也没什么影响，下面那个也是一样
                        integral_error_base = np.zeros(3)
                        prev_error_base = np.zeros(3)
                        continue #? 直接进入下一个循环，指的是while循环，跳过这一次循环

                    # 获取期望状态
                    desired_base_pos = approach_traj[traj_index][:3]
                    desired_base_vel = approach_velocities[traj_index][:3]
                    desired_kinova_pos = approach_traj[traj_index][3:10]
                    desired_kinova_vel = approach_velocities[traj_index][3:10]
                    desired_kinova_acc = approach_accelerations[traj_index][3:10]
                    desired_base_acc = approach_accelerations[traj_index][:3]
                    #? 这个就回到了go-to-pick轨迹的阶段，读取go-to-pick轨迹的期望位置、速度、加速度

                    # print(f"distance: {distance:.4f}m")
                    # 检查抓取条件（即使在接近阶段）
                    if not grasp_condition_met and distance < grasp_distance_threshold:
                        print(f"Grasp condition met at time {sim_time:.2f}s, distance: {distance:.4f}m")
                        #? 这个就是检查夹取条件，如果距离小于阈值，并且grasp_condition_met的flag还是False表示还未夹取，就满足夹取条件
                        grasp_condition_met = True
                        grasp_events.append(sim_time)
                        #? grasp_condition_met是一个标志位，表示是否满足夹取条件

                elif current_phase == PAUSE_PHASE:
                    #? 这个是已经进入了go-to-pick轨迹执行完之后的暂停阶段
                    # 保持2秒暂停
                    if sim_time - post_approach_start_time >= post_approach_pause_duration: #? 这里是检查暂停时间是否达到2秒
                        #? 如果满足暂停时间达到2秒，开始判断是否满足夹取条件，如果满足就激活weld约束，进入place轨迹阶段，否则退出while循环
                        if grasp_condition_met:
                            print("Pause phase completed. Activating grasp constraint and starting grasp trajectory...")
                            data.eq_active[weld_constraint_id] = 1  # 激活约束
                            current_phase = GRASP_PHASE
                            traj_index = 0
                            # 重置积分项
                            # integral_error_base = np.zeros(3)
                            # prev_error_base = np.zeros(3)
                            #? 在暂停阶段结束后，如果满足夹取条件，就激活weld约束，进入place轨迹阶段
                        else:
                            print(f"Pause phase completed but grasp condition not met. Exiting..., distance: {distance:.4f}m")
                            break #? 暂停两秒过后，如果不满足夹取条件，就退出while循环，结束仿真

                    # 设置期望位置为接近轨迹终点位置
                    approach_final_pos = approach_traj[-1]
                    desired_base_pos = approach_final_pos[:3]
                    desired_kinova_pos = approach_final_pos[3:10]
                    #? 在这里又改成了把go-to-pick轨迹的最后一个点作为期望位置，这是在暂停期间

                    # 期望速度和加速度为零
                    desired_base_vel = np.zeros(3)
                    desired_kinova_vel = np.zeros(7)
                    desired_kinova_acc = np.zeros(7)
                    desired_base_acc = np.zeros(3)

                elif current_phase == GRASP_PHASE:
                    # 检查是否完成抓取轨迹
                    if traj_index >= len(grasp_traj):
                        print("Grasp trajectory completed.")
                        break

                    # 获取期望状态
                    desired_base_pos = grasp_traj[traj_index][:3]
                    desired_base_vel = grasp_velocities[traj_index][:3]
                    desired_kinova_pos = grasp_traj[traj_index][3:10]
                    desired_kinova_vel = grasp_velocities[traj_index][3:10]
                    desired_kinova_acc = grasp_accelerations[traj_index][3:10]
                    desired_base_acc = grasp_accelerations[traj_index][:3]

                #? =======  通过状态机机制，go-to-pick阶段、暂停阶段、place阶段，来得到当前的期望位姿. END ============
                #! 以上只是拿到了当前时刻阶段的期望位置、速度、加速度，下面才是控制器的实现

                # 计算误差
                base_error = desired_base_pos - current_base_pos
                base_error[2] = angle_diff(desired_base_pos[2], current_base_pos[2])

                kinova_pos_error = desired_kinova_pos - current_kinova_pos
                kinova_vel_error = desired_kinova_vel - current_kinova_vel

                # 处理关节角度环绕
                for i in range(7):
                    kinova_pos_error[i] = angle_diff(desired_kinova_pos[i], current_kinova_pos[i])
                #? angle_diff处理底盘和机械臂的角度环绕，防止套圈

                # PID控制（带前馈） - 底盘
                integral_error_base += base_error * dt
                base_derivative = (base_error - prev_error_base) / dt
                base_control = Kp_base * base_error + Ki_base * integral_error_base + Kd_base * base_derivative + desired_base_vel
                prev_error_base = base_error.copy()
                #? 底盘的前馈PID控制，并且更新D误差项

                # PD控制 - Kinova
                kinova_qdd_des = desired_kinova_acc + Kp_kinova * kinova_pos_error + Kd_kinova * kinova_vel_error

                # 设置控制信号
                # 底盘使用速度控制
                for idx, act_id in enumerate(base_actuator_ids):
                    data.ctrl[act_id] = base_control[idx]
                #? 给出底盘的控制信号

                # Kinova使用力控制
                # 设置整个系统的期望加速度
                data.qacc[:] = 0
                for idx, joint_id in enumerate(kinova_joint_ids):
                    data.qacc[joint_id] = kinova_qdd_des[idx]
                #? 将机械臂的期望加速度设置到data.qacc中，其余joint的期望加速度为0

                # 计算逆动力学扭矩
                mujoco.mj_inverse(model, data)
                #? 更新完加速度之后，使用该函数计算逆动力学

                # 设置机械臂关节的控制信号
                for idx, joint_id in enumerate(kinova_joint_ids):
                    act_id = kinova_actuator_ids[idx]
                    data.ctrl[act_id] = data.qfrc_inverse[joint_id]
                #? 给出机械臂的控制信号

                # 记录本步的期望加速度和控制力
                kinova_desired_acc_list.append(kinova_qdd_des.copy())
                kinova_ctrl_list.append([data.ctrl[act_id] for act_id in kinova_actuator_ids])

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
                kinova_position_errors.append(kinova_pos_error.copy())

                # 抓取数据
                relative_poses.append(relative_pose.copy())

                # 步进仿真
                mujoco.mj_step(model, data)
                viewer.sync()

                # 更新时间
                sim_time += dt

                # 仅在轨迹跟踪阶段增加索引
                if current_phase == APPROACH_PHASE or current_phase == GRASP_PHASE:
                    traj_index += 1
                #? 只有在go-to-pick和place阶段，轨迹索引才增加,因为只在这两个阶段才有期望轨迹

                # 控制循环频率
                time.sleep(max(0, dt - (time.time() - start_time) % dt))

            # 第三阶段：轨迹结束后保持运行
            print("Trajectory completed. Holding position...")
            hold_duration = 2.0
            hold_start_time = time.time()
            while viewer.is_running() and (time.time() - hold_start_time) < hold_duration:
                # 保持最后位置
                for idx, act_id in enumerate(base_actuator_ids):
                    data.ctrl[act_id] = 0

                for idx, joint_id in enumerate(kinova_joint_ids):
                    act_id = kinova_actuator_ids[idx]
                    data.ctrl[act_id] = 0

                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(dt)
            #? 这个是轨迹执行完之后，保持两秒钟, 但是控制信号为0，其实并不会hold住，到达此阶段，机械臂就会松掉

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
        kinova_position_errors = np.array(kinova_position_errors)

        kinova_desired_acc = np.array(kinova_desired_acc_list)
        kinova_ctrl = np.array(kinova_ctrl_list)

        # 相对位姿数据
        relative_poses = np.array(relative_poses)

        # 单位转换因子
        m_to_cm = 100
        rad_to_deg = 180 / np.pi

        # 创建结果目录
        now = datetime.datetime.now()
        result_dir = now.strftime("grasp_test_results/%Y%m%d_%H%M")
        os.makedirs(result_dir, exist_ok=True)

        # 保存输入文件名和参数
        info = {
            "xml_file": model_file,
            "approach_csv": approach_csv,
            "grasp_csv": grasp_csv,
            "grasp_distance_threshold": grasp_distance_threshold,
            "grasp_condition_met": grasp_condition_met,
            "grasp_time": post_approach_start_time if grasp_condition_met else None,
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
        fig_base.suptitle('Dingo Base Control Results', fontsize=16)
        base_labels = ['X', 'Y', 'Yaw']
        base_pos_units = ['cm', 'cm', 'deg']
        base_vel_units = ['cm/s', 'cm/s', 'deg/s']
        base_error_units = ['cm', 'cm', 'deg']

        for i in range(3):
            # 位置跟踪
            axs_base[0, i].plot(times, desired_base_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                                'r-', label='Desired')
            axs_base[0, i].plot(times, actual_base_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                                'b-', label='Actual')
            axs_base[0, i].set_title(f'{base_labels[i]} Position Tracking')
            axs_base[0, i].set_xlabel('Time (s)')
            axs_base[0, i].set_ylabel(f'{base_labels[i]} ({base_pos_units[i]})')
            axs_base[0, i].legend()
            axs_base[0, i].grid(True)

            # 位置误差
            error = base_position_errors[:, i] * (m_to_cm if i < 2 else rad_to_deg)
            axs_base[1, i].plot(times, error, 'g-')
            axs_base[1, i].set_title(f'{base_labels[i]} Position Error')
            axs_base[1, i].set_xlabel('Time (s)')
            axs_base[1, i].set_ylabel(f'Error ({base_error_units[i]})')
            axs_base[1, i].grid(True)

            # 速度跟踪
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

            # 标记暂停阶段
            if post_approach_start_time is not None:
                pause_start = post_approach_start_time
                pause_end = pause_start + post_approach_pause_duration
                axs_base[0, i].axvspan(pause_start, pause_end, color='yellow', alpha=0.3, label='Pause Phase')
                axs_base[0, i].legend()
            #! 这个有意思，使用黄色背景标记出了暂停阶段

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # ================== Kinova绘图 ==================
        fig_kinova, axs_kinova = plt.subplots(2, 7, figsize=(28, 16))
        fig_kinova.suptitle('Kinova Joint Control Results', fontsize=16)
        kinova_labels = [f'Joint {i+1}' for i in range(7)]
        kinova_pos_units = ['deg'] * 7
        kinova_error_units = ['deg'] * 7

        for i in range(7):
            # 位置跟踪
            axs_kinova[0, i].plot(times, desired_kinova_positions[:, i] * rad_to_deg,
                                  'r-', label='Desired')
            axs_kinova[0, i].plot(times, actual_kinova_positions[:, i] * rad_to_deg,
                                  'b-', label='Actual')
            axs_kinova[0, i].set_title(f'{kinova_labels[i]} Position')
            axs_kinova[0, i].set_xlabel('Time (s)')
            axs_kinova[0, i].set_ylabel(f'Position ({kinova_pos_units[i]})')
            axs_kinova[0, i].legend()
            axs_kinova[0, i].grid(True)

            # 位置误差
            error = kinova_position_errors[:, i] * rad_to_deg
            axs_kinova[1, i].plot(times, error, 'g-')
            axs_kinova[1, i].set_title(f'{kinova_labels[i]} Position Error')
            axs_kinova[1, i].set_xlabel('Time (s)')
            axs_kinova[1, i].set_ylabel(f'Error ({kinova_error_units[i]})')
            axs_kinova[1, i].grid(True)

            # 标记暂停阶段
            if post_approach_start_time is not None:
                pause_start = post_approach_start_time
                pause_end = pause_start + post_approach_pause_duration
                axs_kinova[0, i].axvspan(pause_start, pause_end, color='yellow', alpha=0.3, label='Pause Phase')
                axs_kinova[0, i].legend()

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # ================== 抓取分析绘图 ==================
        fig_grasp, axs_grasp = plt.subplots(4, 1, figsize=(12, 16))
        fig_grasp.suptitle('Grasp Analysis', fontsize=16)

        # 相对位置
        axs_grasp[0].plot(times, relative_poses[:, 0]*100, 'r-', label='X')
        axs_grasp[0].plot(times, relative_poses[:, 1]*100, 'g-', label='Y')
        axs_grasp[0].plot(times, relative_poses[:, 2]*100, 'b-', label='Z')
        axs_grasp[0].set_title('Relative Position (cm)')
        axs_grasp[0].set_xlabel('Time (s)')
        axs_grasp[0].set_ylabel('Position (cm)')
        axs_grasp[0].legend()
        axs_grasp[0].grid(True)

        # 相对姿态
        axs_grasp[1].plot(times, relative_poses[:, 3]*rad_to_deg, 'r-', label='Roll')
        axs_grasp[1].plot(times, relative_poses[:, 4]*rad_to_deg, 'g-', label='Pitch')
        axs_grasp[1].plot(times, relative_poses[:, 5]*rad_to_deg, 'b-', label='Yaw')
        axs_grasp[1].set_title('Relative Orientation (deg)')
        axs_grasp[1].set_xlabel('Time (s)')
        axs_grasp[1].set_ylabel('Angle (deg)')
        axs_grasp[1].legend()
        axs_grasp[1].grid(True)

        # 距离
        axs_grasp[2].plot(times, relative_poses[:, 6]*100, 'm-', label='Distance')
        axs_grasp[2].axhline(y=grasp_distance_threshold*100, color='r', linestyle='--', label='Threshold')
        axs_grasp[2].set_title('Distance Between End-Effector and Handle (cm)')
        axs_grasp[2].set_xlabel('Time (s)')
        axs_grasp[2].set_ylabel('Distance (cm)')
        axs_grasp[2].legend()
        axs_grasp[2].grid(True)

        # 抓取事件标记
        for event_time in grasp_events:
            axs_grasp[0].axvline(x=event_time, color='k', linestyle='--', alpha=0.7)
            axs_grasp[1].axvline(x=event_time, color='k', linestyle='--', alpha=0.7)
            axs_grasp[2].axvline(x=event_time, color='k', linestyle='--', alpha=0.7)
        #? 这个是标记夹取事件的时间点,在图片中是竖直的黑虚线，表示的是发满足夹取条件的时间点，真正夹取即weld约束active的时间点是暂停之后

        # 标记暂停阶段
        if post_approach_start_time is not None:
            pause_start = post_approach_start_time
            pause_end = pause_start + post_approach_pause_duration
            for i in range(3):
                axs_grasp[i].axvspan(pause_start, pause_end, color='yellow', alpha=0.3, label='Pause Phase')
            axs_grasp[0].legend()

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # 保存图表
        fig_base.savefig(os.path.join(result_dir, 'base_control_results.png'))
        fig_kinova.savefig(os.path.join(result_dir, 'kinova_control_results.png'))
        fig_grasp.savefig(os.path.join(result_dir, 'grasp_analysis.png'))

        # 保存数据
        np.savez(os.path.join(result_dir, 'simulation_data.npz'),
                 times=times,
                 actual_base_positions=actual_base_positions,
                 desired_base_positions=desired_base_positions,
                 actual_kinova_positions=actual_kinova_positions,
                 desired_kinova_positions=desired_kinova_positions,
                 relative_poses=relative_poses,
                 grasp_events=grasp_events,
                 post_approach_start_time=post_approach_start_time)

        plt.show()

if __name__ == "__main__":
    main_kinova_grasp_control()