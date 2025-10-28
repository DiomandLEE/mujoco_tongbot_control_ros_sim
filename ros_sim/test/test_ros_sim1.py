#!/usr/bin/env python3

import numpy as np
import mujoco
import time
import mujoco.viewer
import rospy
import threading
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from scipy.spatial.transform import Rotation as R
import os
import datetime

#! 是写成了一个节点，逻辑上面可以看懂了，但是有一些不对和不完善的地方，在下面的注释中有标注，然后在新的sim2.py中进行修改

# 全局变量（使用锁保护）
data_lock = threading.Lock()
state_lock = threading.Lock()

# 共享数据
desired_positions = None
desired_velocities = None
desired_accelerations = None
constraint_active = False
new_data_available = False

# 记录数据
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

# 控制变量
integral_error_base = np.zeros(3)
prev_error_base = np.zeros(3)

# 初始化标志
simulation_initialized = False
model = None
data = None

def joint_state_callback(msg):
    """处理期望关节状态的回调函数"""
    global desired_positions, desired_velocities, desired_accelerations, new_data_available

    with data_lock:
        if len(msg.position) == 10 and len(msg.velocity) == 10 and len(msg.effort) == 10:
            desired_positions = np.array(msg.position)
            desired_velocities = np.array(msg.velocity)
            desired_accelerations = np.array(msg.effort)
            new_data_available = True
            rospy.logdebug("收到新的期望关节状态")
#todo 目前这部分没有什么问题,但是这里可能需要更改的是发送的期望值里面还要增加动态障碍物的两个joint的状态

def constraint_callback(msg):
    """处理约束激活状态的回调函数"""
    global constraint_active

    with data_lock:
        constraint_active = msg.data
        rospy.loginfo(f"约束状态更新: {'激活' if constraint_active else '禁用'}")
#todo 这里可能要按照OCS2的步态消息来订阅,就是在一开始place的过程和后来re-place的过程中,需要把约束激活

def publish_joint_states():
    """发布实际关节状态"""
    global model, data

    if model is None or data is None:
        return

    msg = JointState()
    msg.header.stamp = rospy.Time.now()

    # 使用锁保护状态数据
    with state_lock:
        # 底盘状态
        base_pos = data.qpos[base_qpos_adrs].copy()
        base_vel = data.qvel[base_qvel_adrs].copy()

        # 机械臂状态
        kinova_pos = data.qpos[kinova_qpos_adrs].copy()
        kinova_vel = data.qvel[kinova_qvel_adrs].copy()

    # 组合所有关节状态
    msg.name = base_joint_names + kinova_joint_names
    msg.position = np.concatenate([base_pos, kinova_pos]).tolist()
    msg.velocity = np.concatenate([base_vel, kinova_vel]).tolist()

    #todo 这里也需要把动态障碍物的位置加上,因为要模拟在Vicon System下的一样的效果,只能拿到每一个state的位置

    # 发布消息
    joint_state_pub.publish(msg)
    rospy.logdebug("发布实际关节状态")

def angle_diff(a, b):
    """计算角度差（处理角度环绕）"""
    diff = a - b
    while diff > np.pi:
        diff -= 2 * np.pi
    while diff < -np.pi:
        diff += 2 * np.pi
    return diff

def mat2euler(mat):
    """将旋转矩阵转换为欧拉角"""
    return R.from_matrix(mat).as_euler('xyz', degrees=False)

def initialize_constraint_pose():
    """记录约束初始相对位姿"""
    global model, data, body1_id, body2_id, init_rel_pos, init_rel_rpy

    pos1 = data.body(body1_id).xpos.copy()
    mat1 = data.body(body1_id).xmat.reshape(3, 3)
    pos2 = data.body(body2_id).xpos.copy()
    mat2 = data.body(body2_id).xmat.reshape(3, 3)

    # handle在bracelet_link坐标系下的初始位置和姿态
    init_rel_pos = np.dot(mat1.T, (pos2 - pos1))
    init_rel_rot = np.dot(mat1.T, mat2)
    init_rel_rpy = mat2euler(init_rel_rot)

    rospy.loginfo(f"约束初始相对位置: {init_rel_pos}")
    rospy.loginfo(f"约束初始相对欧拉角: {np.rad2deg(init_rel_rpy)} deg")
#todo 这里之所以是记录初始位姿是因为在tongbot_joint2.py中，是直接从place的初始时刻开始的，所以这里需要记录初始位姿
#todo 所以要这里要改成一个定值，就是一开始给定好的值，然后直接赋值给init_rel_pos和init_rel_rpy，这个值可以从从joint2中打印出来。

def check_constraint_violation():
    """检查约束是否违背"""
    global model, data, body1_id, body2_id, init_rel_pos, init_rel_rpy

    if init_rel_pos is None or init_rel_rpy is None:
        return False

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
        rospy.logwarn(f"约束违背: 位置误差={pos_error:.4f}m, 姿态误差={np.rad2deg(rpy_error)}deg")
        return True
    return False

#todo 这里的代码目前看起来也没有什么问题，rel_pos计算的是在body1坐标系下的相对位置，是用来检测夹爪是否保持夹持状态的

def save_results(result_dir):
    """保存结果数据"""
    global times, actual_base_positions, actual_base_velocities, desired_base_positions_list
    global desired_base_velocities_list, base_control_signals, base_position_errors
    global actual_kinova_positions, actual_kinova_velocities, desired_kinova_positions_list
    global desired_kinova_velocities_list, kinova_position_errors, kinova_desired_acc_list, kinova_ctrl_list

    # 转换记录数据为numpy数组
    times_arr = np.array(times)

    # 底盘数据
    actual_base_positions_arr = np.array(actual_base_positions)
    actual_base_velocities_arr = np.array(actual_base_velocities)
    desired_base_positions_arr = np.array(desired_base_positions_list)
    desired_base_velocities_arr = np.array(desired_base_velocities_list)
    base_control_signals_arr = np.array(base_control_signals)
    base_position_errors_arr = np.array(base_position_errors)

    # Kinova数据
    actual_kinova_positions_arr = np.array(actual_kinova_positions)
    actual_kinova_velocities_arr = np.array(actual_kinova_velocities)
    desired_kinova_positions_arr = np.array(desired_kinova_positions_list)
    desired_kinova_velocities_arr = np.array(desired_kinova_velocities_list)
    kinova_position_errors_arr = np.array(kinova_position_errors)
    kinova_desired_acc_arr = np.array(kinova_desired_acc_list)
    kinova_ctrl_arr = np.array(kinova_ctrl_list)

    # 创建时间戳目录
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(result_dir, timestamp)
    os.makedirs(result_path, exist_ok=True)

    # 保存数据为NPZ文件
    np.savez(
        os.path.join(result_path, "control_results.npz"),
        times=times_arr,
        actual_base_positions=actual_base_positions_arr,
        actual_base_velocities=actual_base_velocities_arr,
        desired_base_positions=desired_base_positions_arr,
        desired_base_velocities=desired_base_velocities_arr,
        base_control_signals=base_control_signals_arr,
        base_position_errors=base_position_errors_arr,
        actual_kinova_positions=actual_kinova_positions_arr,
        actual_kinova_velocities=actual_kinova_velocities_arr,
        desired_kinova_positions=desired_kinova_positions_arr,
        desired_kinova_velocities=desired_kinova_velocities_arr,
        kinova_position_errors=kinova_position_errors_arr,
        kinova_desired_acc=kinova_desired_acc_arr,
        kinova_ctrl=kinova_ctrl_arr
    )

    rospy.loginfo(f"结果保存到: {result_path}")

def main():
    global model, data, simulation_initialized
    global base_joint_names, kinova_joint_names, base_qpos_adrs, base_qvel_adrs
    global kinova_qpos_adrs, kinova_qvel_adrs, base_actuator_ids, kinova_actuator_ids
    global body1_id, body2_id, init_rel_pos, init_rel_rpy, joint_state_pub

    # ROS节点初始化
    rospy.init_node('mujoco_controller', anonymous=True)
    rospy.loginfo("启动Mujoco控制器节点...")

    # 设置ROS发布器 - 发布实际关节状态
    joint_state_pub = rospy.Publisher('/actual_joint_states', JointState, queue_size=10)

    # 设置ROS订阅器
    rospy.Subscriber('/desired_joint_states', JointState, joint_state_callback)
    rospy.Subscriber('/constraint_active', Bool, constraint_callback)

    # 参数设置
    model_file = rospy.get_param('~model_file', 'experiment/tongbot_hingecabinet_scene.xml')
    dt = 0.005  # 200Hz控制频率
    pause_duration = rospy.get_param('~pause_duration', 2.0)
    result_dir = rospy.get_param('~result_dir', 'mujoco_results')
    os.makedirs(result_dir, exist_ok=True)

    # 底盘PID参数
    Kp_base = np.array([100.0, 200.0, 50.0])
    Ki_base = np.array([0.1, 0.9, 0.1])
    Kd_base = np.array([5.0, 5.0, 3.5])

    # Kinova PD参数
    Kp_kinova = np.array([2200.0, 1750.0, 1200.0, 1500.0, 1500.0, 800.0, 800.0])
    Kd_kinova = np.array([100.0, 50.0, 50.0, 50.0, 10.0, 10.0, 10.0])

    # 加载Mujoco模型
    model = mujoco.MjModel.from_xml_path(model_file)
    data = mujoco.MjData(model)
    model.opt.timestep = dt

    # 获取关节ID
    base_joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
    base_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in base_joint_names]
    base_qpos_adrs = [model.jnt_qposadr[jid] for jid in base_joint_ids]
    base_qvel_adrs = [model.jnt_dofadr[jid] for jid in base_joint_ids]

    kinova_joint_names = [f'joint_{i}' for i in range(1, 8)]
    kinova_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinova_joint_names]
    kinova_qpos_adrs = [model.jnt_qposadr[jid] for jid in kinova_joint_ids]
    kinova_qvel_adrs = [model.jnt_dofadr[jid] for jid in kinova_joint_ids]

    # 动态障碍物关节
    dynamic_obstacle_joint_names = ['x_translation', 'y_translation']
    dynamic_obstacle_joint_ids = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in dynamic_obstacle_joint_names]
    dynamic_obstacle_qpos_adrs = [model.jnt_qposadr[jid] for jid in dynamic_obstacle_joint_ids]
    dynamic_obstacle_qvel_adrs = [model.jnt_dofadr[jid] for jid in dynamic_obstacle_joint_ids]

    # 获取执行器ID
    base_actuator_names = ["velocity_x", "velocity_y", "velocity_yaw"]
    base_actuator_ids = [model.actuator(name).id for name in base_actuator_names]

    kinova_actuator_names = [f"joint_t{i}" for i in range(1, 8)]
    kinova_actuator_ids = [model.actuator(name).id for name in kinova_actuator_names]

    # 动态障碍物执行器 (速度控制)
    dynamic_obstacle_actuator_names = ['x_translation', 'y_translation']
    dynamic_obstacle_actuator_ids = [model.actuator(
        name).id for name in dynamic_obstacle_actuator_names]

    # 获取约束相关body ID
    body1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bracelet_link")
    body2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottom_right_handle")

    # 初始化约束相对位姿
    init_rel_pos = None
    init_rel_rpy = None

    #todo===这一段需要更改，之前是通过读取csv的轨迹文件的第一段来获取初始位置，现在是直接给定一个初始位置
    # 等待初始数据
    rospy.loginfo("等待初始期望状态数据...")
    while not rospy.is_shutdown():
        with data_lock:
            if desired_positions is not None:
                break
        rospy.sleep(0.1)

    if rospy.is_shutdown():
        return

    # 获取初始位置
    with data_lock:
        initial_pos = desired_positions.copy()
    #todo=====end

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20

            # 设置初始位置
            data.qpos[base_qpos_adrs] = initial_pos[:3]
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
            data.qvel[base_qvel_adrs] = [0, 0, 0]
            data.qvel[kinova_qvel_adrs] = [0]*7
            mujoco.mj_step(model, data)
            viewer.sync()

            # 初始暂停
            rospy.loginfo(f"移动到初始位置并暂停{pause_duration}秒...")
            start_time = time.time()
            while time.time() - start_time < pause_duration and not rospy.is_shutdown():
                data.qpos[base_qpos_adrs] = initial_pos[:3]
                data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
                data.qvel[base_qvel_adrs] = [0, 0, 0]
                data.qvel[kinova_qvel_adrs] = [0]*7
                mujoco.mj_step(model, data)
                viewer.sync()
                rospy.sleep(dt)
            #todo 这里就不再是简单的暂停pause_duration的时间了，而是等到第一个控制信号到来，结束暂停
            #todo 所以在这之前就要发布机器人的状态。

            # 记录约束初始位姿
            initialize_constraint_pose()
            #todo 这个也不需要了，直接给定一个初始值

            # 主控制循环
            rospy.loginfo("开始轨迹跟踪...")
            sim_time = 0.0
            rate = rospy.Rate(1/dt)  # 200Hz

            while viewer.is_running() and not rospy.is_shutdown():
                # 更新约束状态
                with data_lock:
                    data.eq_active[0] = 1 if constraint_active else 0

                # 获取当前状态（使用锁保护）
                with state_lock:
                    current_base_pos = data.qpos[base_qpos_adrs].copy()
                    current_base_vel = data.qvel[base_qvel_adrs].copy()
                    current_kinova_pos = data.qpos[kinova_qpos_adrs].copy()
                    current_kinova_vel = data.qvel[kinova_qvel_adrs].copy()
                #todo 这里保留，但是对于动态障碍物的状态，qvel需要之后获取

                # 获取期望状态
                with data_lock:
                    if new_data_available:
                        desired_base_pos = desired_positions[:3].copy()
                        desired_base_vel = desired_velocities[:3].copy()
                        # desired_base_acc = desired_accelerations[:3].copy()
                        desired_kinova_pos = desired_positions[3:10].copy()
                        desired_kinova_vel = desired_velocities[3:10].copy()
                        desired_kinova_acc = desired_accelerations[3:10].copy()
                        new_data_available = False
                        #todo 这里感觉不需要有这个new_data_available的标志了，因为每次都读取这个desired_positions和desired_velocities

                # 计算误差（处理角度环绕）
                base_error = desired_base_pos - current_base_pos
                base_error[2] = angle_diff(desired_base_pos[2], current_base_pos[2])
                #todo 这里感觉并不需要处理角度环绕，而是把每一个角度都归一化到-pi到pi之间

                kinova_pos_error = desired_kinova_pos - current_kinova_pos
                kinova_vel_error = desired_kinova_vel - current_kinova_vel

                for i in range(7):
                    kinova_pos_error[i] = angle_diff(
                        desired_kinova_pos[i], current_kinova_pos[i])
                #todo 这里同理，也不需要处理角度环绕

                # PID控制 - 底盘
                integral_error_base += base_error * dt
                base_derivative = (base_error - prev_error_base) / dt
                base_control = (Kp_base * base_error +
                                Ki_base * integral_error_base +
                                Kd_base * base_derivative +
                                desired_base_vel)
                prev_error_base = base_error.copy()

                # PD控制 - Kinova
                kinova_qdd_des = (desired_kinova_acc +
                                  Kp_kinova * kinova_pos_error +
                                  Kd_kinova * kinova_vel_error)

                # 设置控制信号
                for idx, act_id in enumerate(base_actuator_ids):
                    data.ctrl[act_id] = base_control[idx]

                # 设置期望加速度
                data.qacc[:] = 0
                for idx, joint_id in enumerate(kinova_joint_ids):
                    data.qacc[joint_id] = kinova_qdd_des[idx]

                # 计算逆动力学扭矩
                mujoco.mj_inverse(model, data)

                for idx, joint_id in enumerate(kinova_joint_ids):
                    act_id = kinova_actuator_ids[idx]
                    data.ctrl[act_id] = data.qfrc_inverse[joint_id]

                # 步进仿真
                mujoco.mj_step(model, data)
                viewer.sync()

                # 发布关节状态
                publish_joint_states()
                #todo 这个应该是在mj_step仿真之前去发布，不能超前发布啊，而且要在发布之后，再更改动态障碍物的状态
                #todo 因为机器人的状态是通过ctrl来改变的，所以是mj_step之后才会改变的，但是动态障碍物的状态是直接更改qpos和qvel的

                # # 记录数据
                # times.append(sim_time)
                # actual_base_positions.append(current_base_pos.copy())
                # actual_base_velocities.append(current_base_vel.copy())
                # desired_base_positions_list.append(desired_base_pos.copy())
                # desired_base_velocities_list.append(desired_base_vel.copy())
                # base_control_signals.append(base_control.copy())
                # base_position_errors.append(base_error.copy())
                # actual_kinova_positions.append(current_kinova_pos.copy())
                # actual_kinova_velocities.append(current_kinova_vel.copy())
                # desired_kinova_positions_list.append(desired_kinova_pos.copy())
                # desired_kinova_velocities_list.append(desired_kinova_vel.copy())
                # kinova_position_errors.append(kinova_pos_error.copy())
                # kinova_desired_acc_list.append(kinova_qdd_des.copy())
                # kinova_ctrl_list.append(
                #     [data.ctrl[act_id] for act_id in kinova_actuator_ids])
                # 暂时注释掉记录数据，避免长时间等待

                # 检查约束违背
                constraint_violated = check_constraint_violation()

                # 如果约束严重违背，停止仿真
                if constraint_violated:
                    rospy.logerr("严重约束违背，停止仿真")
                    break
                #todo 这里的逻辑目前是这样设置的，停止仿真，但是之后可能需要更改只是ros输出error，仿真继续

                sim_time += dt
                rate.sleep()

    except rospy.ROSInterruptException:
        rospy.loginfo("ROS中断")
    except Exception as e:
        rospy.logerr(f"发生错误: {str(e)}")
    finally:
        rospy.loginfo("保存结果...")
        # save_results(result_dir) # 暂时注释掉保存结果，避免长时间等待
        rospy.loginfo("节点关闭")

if __name__ == "__main__":
    main()