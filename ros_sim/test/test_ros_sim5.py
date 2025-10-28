#!/usr/bin/env python3

import numpy as np
import mujoco
import time
import rospy
import threading
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from scipy.spatial.transform import Rotation as R
import os
import datetime
import traceback
import csv

#! 上来就报错      ，更夸张

# ===== 全局配置 =====
DT = 0.005  # 200Hz控制频率
RENDER_DT = 0.02  # 50Hz渲染频率
Kp_base = np.array([100.0, 200.0, 50.0])
Ki_base = np.array([0.1, 0.9, 0.1])
Kd_base = np.array([5.0, 5.0, 3.5])
Kp_kinova = np.array([2200.0, 1750.0, 1200.0, 1500.0, 1500.0, 800.0, 800.0])
Kd_kinova = np.array([100.0, 50.0, 50.0, 50.0, 10.0, 10.0, 10.0])

# ===== 全局状态 =====
# 物理状态锁
physics_lock = threading.Lock()

# 控制数据锁
data_lock = threading.Lock()
desired_positions = np.zeros(12)
desired_velocities = np.zeros(12)
new_data_available = False
have_first_desired_msg = False
constraint_active = True  # 初始约束激活

# 预分配计算缓冲区
_temp_base_error = np.zeros(3)
_temp_kinova_pos_error = np.zeros(7)
_temp_kinova_vel_error = np.zeros(7)
_temp_base_control = np.zeros(3)
_temp_kinova_qdd_des = np.zeros(7)

# 仿真状态
model = None
data = None
simulation_running = True
init_rel_pos = [4.06699445e-04, 2.64403734e-06, -2.48647725e-01]
init_rel_rpy = [1.11959481e-05, -1.88994917e-04, 7.93395829e-04]

# ROS发布器
dingo_joint_state_pub = None
kinova_joint_state_pub = None
dynamic_obstacle1_joint_state_pub = None
articulate_object_joint_state_pub = None

# 预分配消息对象
_dingo_msg = None
_kinova_msg = None
_dynamic_msg = None
_articulate_msg = None

# ===== ROS回调函数 =====
def joint_state_callback(msg):
    global desired_positions, desired_velocities, new_data_available, have_first_desired_msg
    with data_lock:
        if len(msg.position) == 12 and len(msg.velocity) == 12:
            np.copyto(desired_positions[:3], msg.position[:3])
            np.copyto(desired_positions[3:10], msg.position[3:10])
            np.copyto(desired_positions[10:12], msg.position[10:12])
            np.copyto(desired_velocities[:3], msg.velocity[:3])
            np.copyto(desired_velocities[3:10], msg.velocity[3:10])
            np.copyto(desired_velocities[10:12], msg.velocity[10:12])
            new_data_available = True
            if not have_first_desired_msg:
                have_first_desired_msg = True
                rospy.loginfo("收到第一条期望关节状态消息")

def constraint_callback(msg):
    global constraint_active
    constraint_active = msg.data
    rospy.loginfo(f"夹爪约束状态: {'激活' if constraint_active else '禁用'}")

def wrap_to_pi(angle):
    """将角度归一化到[-π, π]范围"""
    return (angle + np.pi) % (2 * np.pi) - np.pi

def mat2euler(mat):
    """将旋转矩阵转换为欧拉角"""
    return R.from_matrix(mat).as_euler('xyz', degrees=False)

def check_constraint_violation():
    """检查约束是否违背"""
    global data, init_rel_pos, init_rel_rpy
    body1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bracelet_link")
    body2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottom_right_handle")

    pos1 = data.body(body1_id).xpos
    mat1 = data.body(body1_id).xmat.reshape(3, 3)
    pos2 = data.body(body2_id).xpos
    mat2 = data.body(body2_id).xmat.reshape(3, 3)

    rel_pos = np.dot(mat1.T, (pos2 - pos1))
    rel_rot = np.dot(mat1.T, mat2)
    rel_rpy = mat2euler(rel_rot)

    pos_error = np.linalg.norm(rel_pos - init_rel_pos)
    rpy_error = np.abs(rel_rpy - init_rel_rpy)

    if pos_error > 0.03 or np.any(rpy_error > np.deg2rad(5)):
        rospy.logwarn(f"约束违背: 位置误差={pos_error:.4f}m, 姿态误差={np.rad2deg(rpy_error)}deg")
        return True
    return False

# ===== 物理仿真线程 =====
def physics_simulation_thread():
    global model, data, simulation_running, have_first_desired_msg
    global integral_error_base, prev_error_base
    global dingo_joint_state_pub, kinova_joint_state_pub
    global dynamic_obstacle1_joint_state_pub, articulate_object_joint_state_pub
    global _dingo_msg, _kinova_msg, _dynamic_msg, _articulate_msg

    rospy.loginfo("启动Mujoco物理仿真线程...")

    # 初始化关节ID
    base_joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
    base_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in base_joint_names]
    base_qpos_adrs = [model.jnt_qposadr[jid] for jid in base_joint_ids]
    base_qvel_adrs = [model.jnt_dofadr[jid] for jid in base_joint_ids]

    kinova_joint_names = [f'joint_{i}' for i in range(1, 8)]
    kinova_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinova_joint_names]
    kinova_qpos_adrs = [model.jnt_qposadr[jid] for jid in kinova_joint_ids]
    kinova_qvel_adrs = [model.jnt_dofadr[jid] for jid in kinova_joint_ids]

    # 执行器ID
    base_actuator_names = ["velocity_x", "velocity_y", "velocity_yaw"]
    base_actuator_ids = [model.actuator(name).id for name in base_actuator_names]
    kinova_actuator_names = [f"joint_t{i}" for i in range(1, 8)]
    kinova_actuator_ids = [model.actuator(name).id for name in kinova_actuator_names]

    # 初始化预分配消息
    _dingo_msg = JointState()
    _dingo_msg.name = list(base_joint_names)
    _dingo_msg.position = [0.0] * len(base_joint_names)
    _dingo_msg.velocity = [0.0] * len(base_joint_names)

    _kinova_msg = JointState()
    _kinova_msg.name = list(kinova_joint_names)
    _kinova_msg.position = [0.0] * len(kinova_joint_names)
    _kinova_msg.velocity = [0.0] * len(kinova_joint_names)

    _dynamic_msg = JointState()
    _dynamic_msg.name = ['dynamic_x', 'dynamic_y']
    _dynamic_msg.position = [0.0, 0.0]
    _dynamic_msg.velocity = [0.0, 0.0]

    _articulate_msg = JointState()
    _articulate_msg.name = ['articulate_joint']
    _articulate_msg.position = [0.0]
    _articulate_msg.velocity = [0.0]

    # 从CSV加载初始位置
    csv_file = rospy.get_param('~csv_file', 'tongbot_place_99theta03_retimed_0005med.csv')
    rospy.loginfo(f"从CSV加载初始位置: {csv_file}")
    initial_pos = []
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        initial_pos = np.array([float(val) for val in next(reader)])

    # 设置初始状态
    with physics_lock:
        data.qpos[base_qpos_adrs] = initial_pos[:3]
        data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
        data.qvel[base_qvel_adrs] = [0, 0, 0]
        data.qvel[kinova_qvel_adrs] = [0]*7
        mujoco.mj_step(model, data)

    # 初始暂停
    rospy.loginfo("等待第一条控制指令...")
    while not rospy.is_shutdown() and not have_first_desired_msg:
        rospy.sleep(0.1)

    # 主物理循环
    rospy.loginfo("开始轨迹跟踪...")
    integral_error_base = np.zeros(3)
    prev_error_base = np.zeros(3)

    while simulation_running and not rospy.is_shutdown():
        step_start = time.perf_counter()

        # ===== 物理计算部分 =====
        with physics_lock:
            # 更新约束状态
            data.eq_active[0] = 1 if constraint_active else 0

            # 获取当前状态（使用视图而非复制）
            base_pos = data.qpos[base_qpos_adrs]
            base_vel = data.qvel[base_qvel_adrs]
            kinova_pos = wrap_to_pi(data.qpos[kinova_qpos_adrs])
            kinova_vel = data.qvel[kinova_qvel_adrs]

            # 处理期望状态
            with data_lock:
                # 底盘误差计算
                np.copyto(_temp_base_error[:2], desired_positions[:2] - base_pos[:2])
                _temp_base_error[2] = wrap_to_pi(desired_positions[2]) - wrap_to_pi(base_pos[2])

                # Kinova误差计算
                np.copyto(_temp_kinova_pos_error, desired_positions[3:10] - kinova_pos)
                np.copyto(_temp_kinova_vel_error, desired_velocities[3:10] - kinova_vel)

            # PID控制 - 底盘
            base_error = _temp_base_error
            integral_error_base += base_error * DT
            base_derivative = (base_error - prev_error_base) / DT
            np.copyto(_temp_base_control,
                     Kp_base * base_error +
                     Ki_base * integral_error_base +
                     Kd_base * base_derivative +
                     desired_velocities[:3])
            np.copyto(prev_error_base, base_error)

            # PD控制 - Kinova
            np.copyto(_temp_kinova_qdd_des,
                     Kp_kinova * _temp_kinova_pos_error +
                     Kd_kinova * _temp_kinova_vel_error)

            # 设置控制信号
            for idx, act_id in enumerate(base_actuator_ids):
                data.ctrl[act_id] = _temp_base_control[idx]

            # 设置期望加速度
            data.qacc[:] = 0
            for idx, joint_id in enumerate(kinova_joint_ids):
                data.qacc[joint_id] = _temp_kinova_qdd_des[idx]

            # 计算逆动力学扭矩
            mujoco.mj_inverse(model, data)
            for idx, joint_id in enumerate(kinova_joint_ids):
                act_id = kinova_actuator_ids[idx]
                data.ctrl[act_id] = data.qfrc_inverse[joint_id]

            # 步进仿真
            mujoco.mj_step(model, data)

            # 获取更新后状态
            current_base_pos = data.qpos[base_qpos_adrs]
            current_base_vel = data.qvel[base_qvel_adrs]
            current_kinova_pos = wrap_to_pi(data.qpos[kinova_qpos_adrs])
            current_kinova_vel = data.qvel[kinova_qvel_adrs]

        # ===== 发布状态 =====
        now = rospy.Time.now()

        # 更新并发布Dingo状态
        _dingo_msg.header.stamp = now
        for i in range(len(_dingo_msg.position)):
            _dingo_msg.position[i] = float(current_base_pos[i])
            _dingo_msg.velocity[i] = float(current_base_vel[i])
        dingo_joint_state_pub.publish(_dingo_msg)

        # 更新并发布Kinova状态
        _kinova_msg.header.stamp = now
        for i in range(len(_kinova_msg.position)):
            _kinova_msg.position[i] = float(current_kinova_pos[i])
            _kinova_msg.velocity[i] = float(current_kinova_vel[i])
        kinova_joint_state_pub.publish(_kinova_msg)

        # 精确计时控制
        computation_time = time.perf_counter() - step_start
        sleep_duration = max(0, DT - computation_time)
        if sleep_duration > 0:
            time.sleep(sleep_duration)

    rospy.loginfo("物理仿真线程退出")

# ===== 渲染线程 =====
def rendering_thread():
    global model, data, simulation_running

    # 确保模型已加载
    time.sleep(1)  # 等待模型完全加载

    if model is None or data is None:
        rospy.logerr("渲染线程: 模型或数据未初始化")
        return

    rospy.loginfo("启动Mujoco渲染线程...")

    try:
        # 创建渲染器
        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.distance = 5.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -20

        # 渲染主循环
        while simulation_running and viewer.is_running():
            render_start = time.perf_counter()

            # 安全更新渲染
            with physics_lock:
                viewer.sync()

            # 控制渲染频率
            computation_time = time.perf_counter() - render_start
            sleep_duration = max(0, RENDER_DT - computation_time)
            if sleep_duration > 0:
                time.sleep(sleep_duration)

        viewer.close()
    except Exception as e:
        rospy.logerr(f"渲染线程异常: {str(e)}")
        rospy.logerr(traceback.format_exc())

    rospy.loginfo("渲染线程退出")

# ===== 主程序 =====
def main():
    global model, data, simulation_running
    global dingo_joint_state_pub, kinova_joint_state_pub, dynamic_obstacle1_joint_state_pub, articulate_object_joint_state_pub

    # 初始化ROS节点（必须在主线程）
    rospy.init_node('mujoco_controller', anonymous=True)
    rospy.loginfo("启动Mujoco控制器节点...")

    # 创建ROS发布者
    dingo_joint_state_pub = rospy.Publisher('/dingo/joint_states', JointState, queue_size=1)
    kinova_joint_state_pub = rospy.Publisher('/kinova_gen3/joint_states', JointState, queue_size=1)
    dynamic_obstacle1_joint_state_pub = rospy.Publisher('/dynamic_obstacle1/joint_states', JointState, queue_size=1)
    articulate_object_joint_state_pub = rospy.Publisher('/articulate_object/joint_states', JointState, queue_size=1)

    # 创建ROS订阅者
    rospy.Subscriber('/optimal_control/desired_joint_states', JointState, joint_state_callback)
    rospy.Subscriber('/constraint_active', Bool, constraint_callback)

    # 从CSV文件读取初始位置
    csv_file = rospy.get_param('~csv_file', 'tongbot_place_99theta03_retimed_0005med.csv')
    model_file = rospy.get_param('~model_file', 'experiment/tongbot_hingecabinet_scene.xml')

    rospy.loginfo(f"加载模型: {model_file}")

    # 确保使用绝对路径
    if not os.path.isabs(model_file):
        model_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), model_file)

    # 初始化Mujoco模型
    try:
        model = mujoco.MjModel.from_xml_path(model_file)
        data = mujoco.MjData(model)
        model.opt.timestep = DT
        rospy.loginfo("模型加载成功")
    except Exception as e:
        rospy.logerr(f"加载模型失败: {str(e)}")
        rospy.logerr(traceback.format_exc())
        return

    # 启动线程
    simulation_running = True

    physics_thread = threading.Thread(target=physics_simulation_thread)
    render_thread = threading.Thread(target=rendering_thread)

    physics_thread.daemon = True
    render_thread.daemon = True

    # 先启动物理线程
    physics_thread.start()

    # 等待物理线程完成初始化
    time.sleep(0.5)

    # 再启动渲染线程
    render_thread.start()

    try:
        # 主循环保持ROS节点运行
        while simulation_running and not rospy.is_shutdown():
            rospy.sleep(0.1)
    except rospy.ROSInterruptException:
        rospy.loginfo("ROS中断")
    finally:
        simulation_running = False
        physics_thread.join(timeout=1.0)
        render_thread.join(timeout=1.0)
        rospy.loginfo("节点关闭")

if __name__ == "__main__":
    main()