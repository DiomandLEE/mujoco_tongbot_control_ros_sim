#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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
import traceback
import csv

#! 会报错，无用

# 全局锁与共享变量（保留你原来设计的锁与数据结构）
data_lock = threading.Lock()
state_lock = threading.Lock()
weld_lock = threading.Lock()

desired_positions = None
desired_velocities = None
desired_accelerations = None
constraint_active = False
new_data_available = False
have_first_desired_msg = False

# 记录数组（保持原样，可选择在运行时注释掉记录以进一步减少开销）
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
actual_dynamic_obstacle1_positions = []
actual_dynamic_obstacle1_velocities = []
desired_dynamic_obstacle1_positions_list = []
desired_dynamic_obstacle1_velocities_list = []
dynamic_obstacle1_position_errors = []
actual_articulate_positions = []

# 控制变量
integral_error_base = np.zeros(3)
prev_error_base = np.zeros(3)

# 状态变量
simulation_initialized = False
model = None
data = None
viewer = None

current_base_pos = None
current_base_vel = None
current_kinova_pos = None
current_kinova_vel = None
current_dynamic_obstacle1_pos = None
current_dynamic_obstacle1_vel = None
current_articulate_pos = None
current_articulate_vel = None

# 预分配缓冲 和 JointState 复用
_temp_base_error = np.zeros(3)
_temp_kinova_pos_error = np.zeros(7)
_temp_kinova_vel_error = np.zeros(7)
_temp_base_control = np.zeros(3)
_temp_kinova_qdd_des = np.zeros(7)

_dingo_msg = None
_kinova_msg = None
_dynamic_msg = None
_articulate_msg = None

dingo_joint_state_pub = None
kinova_joint_state_pub = None
dynamic_obstacle1_joint_state_pub = None
articulate_object_joint_state_pub = None

# Mujoco/robot相关全局地址（在 main 中初始化）
base_joint_names = None
kinova_joint_names = None
base_qpos_adrs = None
base_qvel_adrs = None
kinova_qpos_adrs = None
kinova_qvel_adrs = None
base_actuator_ids = None
kinova_actuator_ids = None
dynamic_obstacle1_qpos_adrs = None
dynamic_obstacle1_qvel_adrs = None
dynamic_obstacle1_actuator_ids = None
articulate_object_qpos_adr = None

body1_id = None
body2_id = None
init_rel_pos = None
init_rel_rpy = None

# 控制参数（保持你的数值）
Kp_base = np.array([100.0, 200.0, 50.0])
Ki_base = np.array([0.1, 0.9, 0.1])
Kd_base = np.array([5.0, 5.0, 3.5])

Kp_kinova = np.array([2200.0, 1750.0, 1200.0, 1500.0, 1500.0, 800.0, 800.0])
Kd_kinova = np.array([100.0, 50.0, 50.0, 50.0, 10.0, 10.0, 10.0])

# ---------- 工具函数（保持与原来一致） ----------
def angle_diff(a, b):
    diff = a - b
    while diff > np.pi:
        diff -= 2 * np.pi
    while diff < -np.pi:
        diff += 2 * np.pi
    return diff

def wrap_to_pi(angle):
    a = np.asarray(angle)
    return (a + np.pi) % (2 * np.pi) - np.pi

def mat2euler(mat):
    return R.from_matrix(mat).as_euler('xyz', degrees=False)

def initialize_constraint_pose():
    global init_rel_pos, init_rel_rpy
    init_rel_pos = [4.06699445e-04, 2.64403734e-06, -2.48647725e-01]
    init_rel_rpy = [1.11959481e-05, -1.88994917e-04, 7.93395829e-04]
    rospy.loginfo(f"约束初始相对位置: {init_rel_pos} m")
    rospy.loginfo(f"约束初始相对欧拉角: {np.rad2deg(init_rel_rpy)} deg")

def check_constraint_violation():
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
    if pos_error > 0.03 or np.any(rpy_error > np.deg2rad(5)):
        rospy.logwarn(f"约束违背: 位置误差={pos_error:.4f}m, 姿态误差={np.rad2deg(rpy_error)}deg")
        return True
    return False

def save_results(result_dir):
    # 保持你原来的保存逻辑（简略实现，细节和字段保持）
    try:
        times_arr = np.array(times)
        actual_base_positions_arr = np.array(actual_base_positions)
        actual_base_velocities_arr = np.array(actual_base_velocities)
        desired_base_positions_arr = np.array(desired_base_positions_list)
        desired_base_velocities_arr = np.array(desired_base_velocities_list)
        actual_kinova_positions_arr = np.array(actual_kinova_positions)
        actual_kinova_velocities_arr = np.array(actual_kinova_velocities)
        desired_kinova_positions_arr = np.array(desired_kinova_positions_list)
        desired_kinova_velocities_arr = np.array(desired_kinova_velocities_list)
        actual_dynamic_obstacle1_positions_arr = np.array(actual_dynamic_obstacle1_positions)
        actual_articulate_positions_arr = np.array(actual_articulate_positions)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        result_path = os.path.join(result_dir, timestamp)
        os.makedirs(result_path, exist_ok=True)

        np.savez(
            os.path.join(result_path, "control_place_results.npz"),
            times=times_arr,
            actual_base_positions=actual_base_positions_arr,
            actual_base_velocities=actual_base_velocities_arr,
            desired_base_positions=desired_base_positions_arr,
            desired_base_velocities=desired_base_velocities_arr,
            base_position_errors=np.array(base_position_errors),
            actual_kinova_positions=actual_kinova_positions_arr,
            actual_kinova_velocities=actual_kinova_velocities_arr,
            desired_kinova_positions=desired_kinova_positions_arr,
            desired_kinova_velocities=desired_kinova_velocities_arr,
            kinova_position_errors=np.array(kinova_position_errors),
            actual_dynamic_obstacle1_positions=actual_dynamic_obstacle1_positions_arr,
            actual_articulate_positions=actual_articulate_positions_arr
        )
        rospy.loginfo(f"结果保存到: {result_path}")
    except Exception as e:
        rospy.logerr(f"保存结果失败: {e}")

# ---------- ROS 回调（保持原样但使用就地复制以降低分配） ----------
def joint_state_callback(msg):
    global desired_positions, desired_velocities, desired_accelerations, new_data_available, have_first_desired_msg
    with data_lock:
        if len(msg.position) == 12 and len(msg.velocity) == 12 and len(msg.effort) == 12:
            np.copyto(desired_positions[:3], msg.position[:3])
            np.copyto(desired_positions[3:10], msg.position[3:10])
            np.copyto(desired_positions[10:12], msg.position[10:12])
            np.copyto(desired_velocities[:3], msg.velocity[:3])
            np.copyto(desired_velocities[3:10], msg.velocity[3:10])
            np.copyto(desired_velocities[10:12], msg.velocity[10:12])
            new_data_available = True
            if not have_first_desired_msg:
                have_first_desired_msg = True
                rospy.loginfo("收到第一条期望关节状态消息（valid 12-length JointState）")

def constraint_callback(msg):
    global constraint_active
    with weld_lock:
        constraint_active = msg.data
        rospy.loginfo(f"夹爪约束状态更新: {'激活' if constraint_active else '禁用'}")

# ---------- JointState 复用初始化 ----------
def _init_publish_msgs(base_joint_names_local, kinova_joint_names_local):
    global _dingo_msg, _kinova_msg, _dynamic_msg, _articulate_msg
    _dingo_msg = JointState()
    _dingo_msg.name = list(base_joint_names_local)
    _dingo_msg.position = [0.0] * len(base_joint_names_local)
    _dingo_msg.velocity = [0.0] * len(base_joint_names_local)
    _kinova_msg = JointState()
    _kinova_msg.name = list(kinova_joint_names_local)
    _kinova_msg.position = [0.0] * len(kinova_joint_names_local)
    _kinova_msg.velocity = [0.0] * len(kinova_joint_names_local)
    _dynamic_msg = JointState()
    _dynamic_msg.name = ['dynamic_x', 'dynamic_y']
    _dynamic_msg.position = [0.0, 0.0]
    _dynamic_msg.velocity = [0.0, 0.0]
    _articulate_msg = JointState()
    _articulate_msg.name = ['articulate_joint']
    _articulate_msg.position = [0.0]
    _articulate_msg.velocity = [0.0]

def publish_joint_states(base_pos, base_vel,
                         kinova_pos, kinova_vel,
                         dynamic_pos=None, dynamic_vel=None,
                         articulate_pos=None, articulate_vel=None):
    global dingo_joint_state_pub, kinova_joint_state_pub
    global dynamic_obstacle1_joint_state_pub, articulate_object_joint_state_pub
    global _dingo_msg, _kinova_msg, _dynamic_msg, _articulate_msg
    try:
        now = rospy.Time.now()
        if dingo_joint_state_pub is not None and _dingo_msg is not None:
            _dingo_msg.header.stamp = now
            for i in range(len(_dingo_msg.position)):
                _dingo_msg.position[i] = float(base_pos[i])
                _dingo_msg.velocity[i] = float(base_vel[i])
            dingo_joint_state_pub.publish(_dingo_msg)
        if kinova_joint_state_pub is not None and _kinova_msg is not None:
            _kinova_msg.header.stamp = now
            for i in range(len(_kinova_msg.position)):
                _kinova_msg.position[i] = float(kinova_pos[i])
                _kinova_msg.velocity[i] = float(kinova_vel[i])
            kinova_joint_state_pub.publish(_kinova_msg)
        if dynamic_obstacle1_joint_state_pub is not None and _dynamic_msg is not None and dynamic_pos is not None:
            _dynamic_msg.header.stamp = now
            _dynamic_msg.position[0] = float(dynamic_pos[0])
            _dynamic_msg.position[1] = float(dynamic_pos[1])
            if dynamic_vel is not None:
                _dynamic_msg.velocity[0] = float(dynamic_vel[0])
                _dynamic_msg.velocity[1] = float(dynamic_vel[1])
            dynamic_obstacle1_joint_state_pub.publish(_dynamic_msg)
        if articulate_object_joint_state_pub is not None and _articulate_msg is not None and articulate_pos is not None:
            _articulate_msg.header.stamp = now
            _articulate_msg.position[0] = float(articulate_pos)
            _articulate_msg.velocity[0] = float(articulate_vel) if articulate_vel is not None else 0.0
            articulate_object_joint_state_pub.publish(_articulate_msg)
    except Exception as e:
        rospy.logerr(f"publish_joint_states 发布当前系统state异常: {e}")

# ---------- 仿真线程：负责控制计算、mj_step、发布状态（尽量减少阻塞与复制） ----------
def SimulationThread(dt, initial_pos, rate_logger_every=1):
    global model, data, viewer
    global current_base_pos, current_base_vel, current_kinova_pos, current_kinova_vel
    global current_dynamic_obstacle1_pos, current_dynamic_obstacle1_vel, current_articulate_pos, current_articulate_vel
    global have_first_desired_msg, desired_positions, desired_velocities
    global prev_error_base, integral_error_base
    global base_actuator_ids, kinova_actuator_ids, kinova_joint_ids
    global dynamic_obstacle1_qpos_adrs, articulate_object_qpos_adr

    # 等待viewer就绪（通常已经创建在 main 中）
    rospy.loginfo("仿真线程启动")
    # 初始显示一次并记录初始位姿
    with state_lock:
        initialize_constraint_pose()

    # 初始暂停：等待第一条期望控制到达（保留你的原有逻辑）
    while not rospy.is_shutdown():
        with data_lock:
            if have_first_desired_msg:
                rospy.loginfo("已收到第一条期望消息，结束初始暂停")
                break
        # 保持初始位置（就地赋值，避免copy）
        with state_lock:
            data.qpos[base_qpos_adrs] = initial_pos[:3]
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
            data.qvel[base_qvel_adrs] = [0, 0, 0]
            data.qvel[kinova_qvel_adrs] = [0] * 7
            data.qpos[dynamic_obstacle1_qpos_adrs] = [-5.0, -5.0]
            data.qvel[dynamic_obstacle1_qvel_adrs] = [0.0, 0.0]
            data.qpos[articulate_object_qpos_adr] = float(initial_pos[10]) if len(initial_pos) == 11 else 0.0
        time.sleep(0.002)  # 非阻塞短睡眠，避免 busy-wait

    # 主控制循环
    sim_time = 0.0
    iter_count = 0
    iter_times = []
    max_samples = 1000

    # 将一些局部引用保存以减少全局查找开销
    mj_timestep = model.opt.timestep

    while viewer.is_running() and not rospy.is_shutdown():
        step_start = time.perf_counter()

        # 更新约束激活
        with weld_lock:
            data.eq_active[0] = 1 if constraint_active else 0

        # 读取期望（用 data_lock 保护，使用就地拷贝）
        with data_lock:
            # base error (x,y)
            np.copyto(_temp_base_error[:2], desired_positions[:2] - data.qpos[base_qpos_adrs][:2])
            _temp_base_error[2] = wrap_to_pi(desired_positions[2]) - wrap_to_pi(data.qpos[base_qpos_adrs][2])
            # kinova error
            np.copyto(_temp_kinova_pos_error, desired_positions[3:10] - data.qpos[kinova_qpos_adrs])
            np.copyto(_temp_kinova_vel_error, desired_velocities[3:10] - data.qvel[kinova_qvel_adrs])

        base_error = _temp_base_error
        kinova_pos_error = _temp_kinova_pos_error
        kinova_vel_error = _temp_kinova_vel_error

        # PID 底盘
        integral_error_base += base_error * dt
        base_derivative = (base_error - prev_error_base) / dt
        np.copyto(_temp_base_control,
                 Kp_base * base_error +
                 Ki_base * integral_error_base +
                 Kd_base * base_derivative +
                 desired_velocities[:3])
        base_control = _temp_base_control
        np.copyto(prev_error_base, base_error)

        # PD Kinova
        np.copyto(_temp_kinova_qdd_des,
                 Kp_kinova * kinova_pos_error +
                 Kd_kinova * kinova_vel_error)
        kinova_qdd_des = _temp_kinova_qdd_des

        # 应用底盘控制到 data.ctrl
        for idx, act_id in enumerate(base_actuator_ids):
            data.ctrl[act_id] = base_control[idx]

        # 应用期望关节加速度到 qacc（你原来做法）
        data.qacc[:] = 0
        for idx, joint_id in enumerate(kinova_joint_ids):
            data.qacc[joint_id] = kinova_qdd_des[idx]

        # 逆动力学求力 -> 填充 actuator 控制量（保留）
        mujoco.mj_inverse(model, data)
        for idx, joint_id in enumerate(kinova_joint_ids):
            act_id = kinova_actuator_ids[idx]
            data.ctrl[act_id] = data.qfrc_inverse[joint_id]

        # 对动态障碍物使用直接位置赋值（保持与原代码一致）
        with state_lock:
            data.qpos[dynamic_obstacle1_qpos_adrs] = desired_positions[10:12] + desired_velocities[10:12] * dt

        # mj_step
        mujoco.mj_step(model, data)

        # 记录/读取当前状态（尽量使用视图，减少 copy）
        with state_lock:
            current_base_pos = data.qpos[base_qpos_adrs]
            current_base_vel = data.qvel[base_qvel_adrs]
            current_kinova_pos = wrap_to_pi(data.qpos[kinova_qpos_adrs])
            current_kinova_vel = data.qvel[kinova_qvel_adrs]
            current_dynamic_obstacle1_pos = data.qpos[dynamic_obstacle1_qpos_adrs]
            current_dynamic_obstacle1_vel = desired_velocities[10:12]
            current_articulate_pos = float(data.qpos[articulate_object_qpos_adr])

        # 发布（使用预分配 JointState，避免每次 new）
        publish_joint_states(current_base_pos, current_base_vel,
                             current_kinova_pos, current_kinova_vel,
                             current_dynamic_obstacle1_pos, current_dynamic_obstacle1_vel,
                             current_articulate_pos)

        # 约束检查（缩小锁粒度）
        with weld_lock:
            constraint_is_active = constraint_active
        if constraint_is_active:
            if check_constraint_violation():
                rospy.logerr("夹爪部分严重违背，停止仿真")
                break

        # 计时与节拍控制（尽量精准保持 dt）
        iter_elapsed = time.perf_counter() - step_start
        iter_times.append(iter_elapsed)
        if len(iter_times) > max_samples:
            iter_times.pop(0)
        iter_count += 1

        # 日志打印频率（保留原有逻辑）
        if iter_count % rate_logger_every == 0:
            avg = sum(iter_times) / len(iter_times)
            mx = max(iter_times)
            mn = min(iter_times)
            print(f"循环耗时统计（最近 {len(iter_times)} 次）：avg={avg:.6f}s last={iter_elapsed:.6f}s max={mx:.6f}s min={mn:.6f}s")

        # 睡眠直到下一个 step
        time_until_next = mj_timestep - (time.perf_counter() - step_start)
        if time_until_next > 0:
            time.sleep(time_until_next)
        # 否则不 sleep（意味着 step 跑慢了）

        sim_time += dt

    rospy.loginfo("SimulationThread 退出")

# ---------- Viewer 线程：仅负责 viewer.sync() 与轻量等待 ----------
def PhysicsViewerThread(viewer_sync_sleep=0.003):
    rospy.loginfo("Viewer 线程启动")
    while viewer.is_running() and not rospy.is_shutdown():
        with state_lock:
            # viewer.sync() 中会读取 mj 数据 做渲染，这里需要和仿真线程互斥
            viewer.sync()
        # 控制渲染频率，避免占用太多 CPU（值可调）
        time.sleep(viewer_sync_sleep)
    rospy.loginfo("Viewer 线程退出")

# ---------- main: 初始化 ROS、Mujoco、并启动两个线程 ----------
def main():
    global model, data, viewer
    global dingo_joint_state_pub, kinova_joint_state_pub, dynamic_obstacle1_joint_state_pub, articulate_object_joint_state_pub
    global desired_positions, desired_velocities, desired_accelerations
    global base_joint_names, kinova_joint_names
    global base_qpos_adrs, base_qvel_adrs, kinova_qpos_adrs, kinova_qvel_adrs
    global base_actuator_ids, kinova_actuator_ids, kinova_joint_ids
    global dynamic_obstacle1_qpos_adrs, dynamic_obstacle1_qvel_adrs
    global articulate_object_qpos_adr
    global body1_id, body2_id

    rospy.init_node('mujoco_controller', anonymous=True)
    rospy.loginfo("启动Mujoco控制器节点...")

    # ROS 发布器/订阅器
    dingo_joint_state_pub = rospy.Publisher('/dingo/joint_states', JointState, queue_size=1)
    kinova_joint_state_pub = rospy.Publisher('/kinova_gen3/joint_states', JointState, queue_size=1)
    dynamic_obstacle1_joint_state_pub = rospy.Publisher('/dynamic_obstacle1/joint_states', JointState, queue_size=1)
    articulate_object_joint_state_pub = rospy.Publisher('/articulate_object/joint_states', JointState, queue_size=1)
    rospy.Subscriber('/optimal_control/desired_joint_states', JointState, joint_state_callback)
    rospy.Subscriber('/constraint_active', Bool, constraint_callback)

    # 读取 CSV 初始位置
    csv_file = rospy.get_param('~csv_file', 'tongbot_place_99theta03_retimed_0005med.csv')
    rospy.loginfo(f"从CSV文件读取初始位置: {csv_file}")
    initial_pos = []
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        first_row = next(reader)
        initial_pos = np.array([float(val) for val in first_row])

    model_file = rospy.get_param('~model_file', 'experiment/tongbot_hingecabinet_scene.xml')
    dt = 0.005
    result_dir = rospy.get_param('~result_dir', 'mujoco_ros_sim2_results')
    os.makedirs(result_dir, exist_ok=True)

    # 加载模型
    model = mujoco.MjModel.from_xml_path(model_file)
    data = mujoco.MjData(model)
    model.opt.timestep = dt

    # 关节/执行器/地址映射（保留）
    base_joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
    base_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in base_joint_names]
    base_qpos_adrs = [model.jnt_qposadr[jid] for jid in base_joint_ids]
    base_qvel_adrs = [model.jnt_dofadr[jid] for jid in base_joint_ids]

    kinova_joint_names = [f'joint_{i}' for i in range(1, 8)]
    kinova_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinova_joint_names]
    kinova_qpos_adrs = [model.jnt_qposadr[jid] for jid in kinova_joint_ids]
    kinova_qvel_adrs = [model.jnt_dofadr[jid] for jid in kinova_joint_ids]

    dynamic_obstacle1_joint_names = ['x_translation', 'y_translation']
    dynamic_obstacle1_joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in dynamic_obstacle1_joint_names]
    dynamic_obstacle1_qpos_adrs = [model.jnt_qposadr[jid] for jid in dynamic_obstacle1_joint_ids]
    dynamic_obstacle1_qvel_adrs = [model.jnt_dofadr[jid] for jid in dynamic_obstacle1_joint_ids]

    articulate_object_joint_name = 'cabinet_bottom_right_door_joint'
    articulate_object_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, articulate_object_joint_name)
    articulate_object_qpos_adr = model.jnt_qposadr[articulate_object_joint_id]

    base_actuator_names = ["velocity_x", "velocity_y", "velocity_yaw"]
    base_actuator_ids = [model.actuator(name).id for name in base_actuator_names]

    kinova_actuator_names = [f"joint_t{i}" for i in range(1, 8)]
    kinova_actuator_ids = [model.actuator(name).id for name in kinova_actuator_names]

    dynamic_obstacle1_actuator_names = ['x_translation', 'y_translation']
    dynamic_obstacle1_actuator_ids = [model.actuator(name).id for name in dynamic_obstacle1_actuator_names]

    body1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bracelet_link")
    body2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottom_right_handle")

    # 预分配 JointState、desired arrays
    _init_publish_msgs(base_joint_names, kinova_joint_names)
    desired_positions = np.zeros(12)
    desired_velocities = np.zeros(12)
    desired_accelerations = np.zeros(12)

    # 创建 viewer（非 context manager，交给两个线程共享）
    viewer = mujoco.viewer.launch_passive(model, data)
    # 设置 camera（如果想定制）
    try:
        viewer.cam.distance = 5.0
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -20
    except Exception:
        pass

    # 把初始 qpos 写入一次并同步显示
    with state_lock:
        data.qpos[base_qpos_adrs] = initial_pos[:3]
        data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
        data.qvel[base_qvel_adrs] = [0, 0, 0]
        data.qvel[kinova_qvel_adrs] = [0] * 7
        data.qpos[dynamic_obstacle1_qpos_adrs] = [-5.0, -5.0]
        data.qvel[dynamic_obstacle1_qvel_adrs] = [0.0, 0.0]
        data.qpos[articulate_object_qpos_adr] = float(initial_pos[10]) if len(initial_pos) == 11 else 0.0
    mujoco.mj_step(model, data)
    viewer.sync()

    # 启动线程：Viewer 线程 与 Simulation 线程
    sim_thread = threading.Thread(target=SimulationThread, args=(dt, initial_pos))
    view_thread = threading.Thread(target=PhysicsViewerThread, args=(0.003,))

    sim_thread.start()
    view_thread.start()

    # 等待线程退出或 ROS 中断
    try:
        while not rospy.is_shutdown() and viewer.is_running():
            time.sleep(0.1)
    except KeyboardInterrupt:
        rospy.loginfo("KeyboardInterrupt，准备退出")
    finally:
        rospy.loginfo("等待线程退出...")
        try:
            sim_thread.join(timeout=1.0)
            view_thread.join(timeout=1.0)
        except Exception:
            pass
        rospy.loginfo("保存结果...")
        # save_results(result_dir)  # 按需开启
        rospy.loginfo("节点关闭")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        rospy.logerr(f"发生错误: {e}")
        rospy.logerr(traceback.format_exc())
