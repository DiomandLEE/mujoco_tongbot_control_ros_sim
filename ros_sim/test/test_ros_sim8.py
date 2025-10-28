#!/usr/bin/env python3

import numpy as np
import mujoco
import time
import mujoco.viewer
import rospy
import threading
import gc  # 添加垃圾回收器控制
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from scipy.spatial.transform import Rotation as R
import os
import datetime
import traceback

import csv

#! 这个是第八版的ros模拟代码，对test_ros_sim3.py的进行了把Viewr的线程分离出来，
#! 然后，注释掉update_obstacle的线程锁之后，平均耗时是在2ms，但是峰值耗时偶尔会到9ms以上，和sim9没差多少
#! 但是注释掉“耗时较长”那一段代码之后，code段错误了，说明代码还是有问题

# 全局变量（使用锁保护）
data_lock = threading.Lock()  # 用来读取和写入 期望的input
state_lock = threading.Lock()  # 用来读取和写入 当前的mujoco状态
weld_lock = threading.Lock()  # 用来读取和写入 mujoco的weld约束状态

# 停止事件，主线程用于通知子线程退出（优雅关闭）
stop_event = threading.Event()

# 共享数据
desired_positions = None
desired_velocities = None
desired_accelerations = None
constraint_active = False #! 初始时刻约束是激活的，这是由于我们测试的是place动作
new_data_available = False
have_first_desired_msg = False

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
# 上面的是机器人的部分

# 下面是障碍物和铰接体的部分
actual_dynamic_obstacle1_positions = []
actual_dynamic_obstacle1_velocities = []

desired_dynamic_obstacle1_positions_list = []
desired_dynamic_obstacle1_velocities_list = []

dynamic_obstacle1_position_errors = []

actual_articulate_positions = []


# 控制变量
integral_error_base = np.zeros(3)
prev_error_base = np.zeros(3)

# 初始化标志
simulation_initialized = False
model = None
data = None
# 当前状态全局变量（由主循环维护，其他地方可读取）
current_base_pos = None
current_base_vel = None
current_kinova_pos = None
current_kinova_vel = None
current_dynamic_obstacle1_pos = None
current_dynamic_obstacle1_vel = None
current_articulate_pos = None
current_articulate_vel = None

# ===== 性能优化：预分配数组 & 复用 JointState 消息 ======================================
# 预分配 numpy 缓冲区以避免每次循环产生新对象（使用 np.copyto 就地拷贝）
# 预分配用于循环中的临时数组，避免每次创建新 numpy 数组
_temp_base_error = np.zeros(3)
_temp_kinova_pos_error = np.zeros(7)
_temp_kinova_vel_error = np.zeros(7)
_temp_base_control = np.zeros(3)
_temp_kinova_qdd_des = np.zeros(7)

# 预分配并复用 JointState 消息（创建一次，之后就地更新 list 内容）
_dingo_msg = None
_kinova_msg = None
_dynamic_msg = None
_articulate_msg = None

# 全局发布器占位（将在 main 中初始化）
dingo_joint_state_pub = None
kinova_joint_state_pub = None
dynamic_obstacle1_joint_state_pub = None
articulate_object_joint_state_pub = None
# ================================================================================

# ---------- 新增全局缓冲（将在 main() 中初始化） ----------
# 这些变量在 main() 中赋值；先在全局声明以便其他函数引用
_qpos_buf = None
_qvel_buf = None
base_qpos_idx = None
base_qvel_idx = None
kinova_qpos_idx = None
kinova_qvel_idx = None
dynamic_qpos_idx = None
_current_base_pos = None
_current_base_vel = None
_current_kinova_pos = None
_current_kinova_vel = None
_current_dynamic_pos = None
# ------------------------------------------------------------------


def joint_state_callback(msg): #todo 传入的消息类型是jointstate,之后可以考虑改名字
    """处理期望关节状态的回调函数"""
    global desired_positions, desired_velocities, desired_accelerations, new_data_available, have_first_desired_msg

    # 使用短锁并就地拷贝到预分配缓冲区，避免创建新 numpy 数组
    with data_lock:
        if len(msg.position) == 12 and len(msg.velocity) == 12 and len(msg.effort) == 12:
            # 直接就地拷贝到全局数组，减少一次拦截开销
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


def _init_publish_msgs(base_joint_names, kinova_joint_names):
    """初始化并预分配 JointState 消消息，用于循环中复用，减少分配开销"""
    global _dingo_msg, _kinova_msg, _dynamic_msg, _articulate_msg
    # Dingo
    _dingo_msg = JointState()
    _dingo_msg.name = list(base_joint_names)
    _dingo_msg.position = [0.0] * len(base_joint_names)
    _dingo_msg.velocity = [0.0] * len(base_joint_names)
    # Kinova
    _kinova_msg = JointState()
    _kinova_msg.name = list(kinova_joint_names)
    _kinova_msg.position = [0.0] * len(kinova_joint_names)
    _kinova_msg.velocity = [0.0] * len(kinova_joint_names)
    # Dynamic obstacle
    _dynamic_msg = JointState()
    _dynamic_msg.name = ['dynamic_x', 'dynamic_y']
    _dynamic_msg.position = [0.0, 0.0]
    _dynamic_msg.velocity = [0.0, 0.0]
    # Articulate
    _articulate_msg = JointState()
    _articulate_msg.name = ['articulate_joint']
    _articulate_msg.position = [0.0]
    _articulate_msg.velocity = [0.0]


def publish_joint_states(base_pos, base_vel,
                         kinova_pos, kinova_vel,
                         dynamic_pos=None, dynamic_vel=None,
                         articulate_pos=None, articulate_vel=None):
    """
    就地更新已预分配的 JointState 消息并发布，避免每次循环创建新消息和列表分配
    """
    global dingo_joint_state_pub, kinova_joint_state_pub
    global dynamic_obstacle1_joint_state_pub, articulate_object_joint_state_pub
    global _dingo_msg, _kinova_msg, _dynamic_msg, _articulate_msg

    try:
        now = rospy.Time.now()
        # Dingo
        if dingo_joint_state_pub is not None and _dingo_msg is not None:
            _dingo_msg.header.stamp = now
            # 就地逐元素赋值，避免创建新的 list
            for i in range(len(_dingo_msg.position)):
                _dingo_msg.position[i] = float(base_pos[i])
                _dingo_msg.velocity[i] = float(base_vel[i])
            dingo_joint_state_pub.publish(_dingo_msg)

        # Kinova
        if kinova_joint_state_pub is not None and _kinova_msg is not None:
            _kinova_msg.header.stamp = now
            for i in range(len(_kinova_msg.position)):
                _kinova_msg.position[i] = float(kinova_pos[i])
                _kinova_msg.velocity[i] = float(kinova_vel[i])
            kinova_joint_state_pub.publish(_kinova_msg)

        # Dynamic obstacle (发布单独topic)
        if dynamic_obstacle1_joint_state_pub is not None and _dynamic_msg is not None and dynamic_pos is not None:
            _dynamic_msg.header.stamp = now
            _dynamic_msg.position[0] = float(dynamic_pos[0])
            _dynamic_msg.position[1] = float(dynamic_pos[1])
            if dynamic_vel is not None:
                _dynamic_msg.velocity[0] = float(dynamic_vel[0])
                _dynamic_msg.velocity[1] = float(dynamic_vel[1])
            dynamic_obstacle1_joint_state_pub.publish(_dynamic_msg)

        # Articulate object (单关节)
        if articulate_object_joint_state_pub is not None and _articulate_msg is not None and articulate_pos is not None:
            _articulate_msg.header.stamp = now
            _articulate_msg.position[0] = float(articulate_pos)
            _articulate_msg.velocity[0] = float(articulate_vel) if articulate_vel is not None else 0.0
            articulate_object_joint_state_pub.publish(_articulate_msg)

    except Exception as e:
        rospy.logerr(f"publish_joint_states 发布当前系统state异常: {e}")



def angle_diff(a, b):
    """计算角度差（处理角度环绕）"""
    diff = a - b
    while diff > np.pi:
        diff -= 2 * np.pi
    while diff < -np.pi:
        diff += 2 * np.pi
    return diff

def wrap_to_pi(angle):
    """将角度归一化到[-π, π]范围"""
    a = np.asarray(angle)
    return (a + np.pi) % (2 * np.pi) - np.pi

def mat2euler(mat):
    """将旋转矩阵转换为欧拉角"""
    return R.from_matrix(mat).as_euler('xyz', degrees=False)

def initialize_constraint_pose():
    """记录约束初始相对位姿"""
    global init_rel_pos, init_rel

    init_rel_pos = [ 4.06699445e-04, 2.64403734e-06, -2.48647725e-01] # 直接赋值, 单位是米
    init_rel_rpy = [ 1.11959481e-05, -1.88994917e-04,  7.93395829e-04] # 直接复制， 单位是弧度

    rospy.loginfo(f"约束初始相对位置: {init_rel_pos} m" )
    rospy.loginfo(f"约束初始相对欧拉角: {np.rad2deg(init_rel_rpy)}o deg ")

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

    if pos_error > 0.03 or np.any(rpy_error > np.deg2rad(5)):
        rospy.logwarn(f"约束违背: 位置误差={pos_error:.4f}m, 姿态误差={np.rad2deg(rpy_error)}deg")
        # 先设置为3cm和5度
        return True
    return False

def save_results(result_dir):
    """保存结果数据"""
    global times, actual_base_positions, actual_base_velocities, desired_base_positions_list
    global desired_base_velocities_list, base_control_signals, base_position_errors
    global actual_kinova_positions, actual_kinova_velocities, desired_kinova_positions_list
    global desired_kinova_velocities_list, kinova_position_errors, kinova_desired_acc_list, kinova_ctrl_list
    global actual_dynamic_obstacle1_positions, actual_dynamic_obstacle1_velocities, desired_dynamic_obstacle1_positions_list
    global desired_dynamic_obstacle1_velocities_list, dynamic_obstacle1_position_errors
    global actual_articulate_positions

    # 转换记录数据为numpy数组
    times_arr = np.array(times)

    # 底盘数据
    actual_base_positions_arr = np.array(actual_base_positions)
    actual_base_velocities_arr = np.array(actual_base_velocities)
    desired_base_positions_arr = np.array(desired_base_positions_list)
    desired_base_velocities_arr = np.array(desired_base_velocities_list)
    # base_control_signals_arr = np.array(base_control_signals) # 不保存控制信号
    base_position_errors_arr = np.array(base_position_errors)

    # Kinova数据
    actual_kinova_positions_arr = np.array(actual_kinova_positions)
    actual_kinova_velocities_arr = np.array(actual_kinova_velocities)
    desired_kinova_positions_arr = np.array(desired_kinova_positions_list)
    desired_kinova_velocities_arr = np.array(desired_kinova_velocities_list)
    kinova_position_errors_arr = np.array(kinova_position_errors)
    # kinova_desired_acc_arr = np.array(kinova_desired_acc_list)
    # kinova_ctrl_arr = np.array(kinova_ctrl_list) # 不保存控制信号

    # 动态障碍物数据
    actual_dynamic_obstacle1_positions_arr = np.array(actual_dynamic_obstacle1_positions)
    actual_dynamic_obstacle1_velocities_arr = np.array(actual_dynamic_obstacle1_velocities)
    desired_dynamic_obstacle1_positions_arr = np.array(desired_dynamic_obstacle1_positions_list)
    desired_dynamic_obstacle1_velocities_arr = np.array(desired_dynamic_obstacle1_velocities_list)
    dynamic_obstacle1_position_errors_arr = np.array(dynamic_obstacle1_position_errors)

    # Articulate Object数据
    actual_articulate_positions_arr = np.array(actual_articulate_positions)

    # 创建结果目录

    # 创建时间戳目录
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(result_dir, timestamp)
    os.makedirs(result_path, exist_ok=True)

    # 保存数据为NPZ文件
    np.savez(
        os.path.join(result_path, "control_place_results.npz"),
        times=times_arr,
        actual_base_positions=actual_base_positions_arr,
        actual_base_velocities=actual_base_velocities_arr,
        desired_base_positions=desired_base_positions_arr,
        desired_base_velocities=desired_base_velocities_arr,
        # base_control_signals=base_control_signals_arr,
        base_position_errors=base_position_errors_arr,
        actual_kinova_positions=actual_kinova_positions_arr,
        actual_kinova_velocities=actual_kinova_velocities_arr,
        desired_kinova_positions=desired_kinova_positions_arr,
        desired_kinova_velocities=desired_kinova_velocities_arr,
        kinova_position_errors=kinova_position_errors_arr,
        # kinova_desired_acc=kinova_desired_acc_arr,
        # kinova_ctrl=kinova_ctrl_arr
        actual_dynamic_obstacle1_positions=actual_dynamic_obstacle1_positions_arr,
        actual_dynamic_obstacle1_velocities=actual_dynamic_obstacle1_velocities_arr,
        desired_dynamic_obstacle1_positions=desired_dynamic_obstacle1_positions_arr,
        desired_dynamic_obstacle1_velocities=desired_dynamic_obstacle1_velocities_arr,
        dynamic_obstacle1_position_errors=dynamic_obstacle1_position_errors_arr,
        actual_articulate_positions=actual_articulate_positions_arr
    )

    rospy.loginfo(f"结果保存到: {result_path}")

def constraint_callback(msg):
    """处理约束激活状态的回调函数"""
    global constraint_active
    with weld_lock:
        constraint_active = msg.data
        rospy.loginfo(f"夹爪约束状态更新: {'激活' if constraint_active else '禁用'}")

def main():
    global model, data, simulation_initialized
    global base_joint_names, kinova_joint_names, base_qpos_adrs, base_qvel_adrs
    global kinova_qpos_adrs, kinova_qvel_adrs, base_actuator_ids, kinova_actuator_ids
    global dynamic_obstacle1_qpos_adrs, dynamic_obstacle1_qvel_adrs, dynamic_obstacle1_actuator_ids
    global articulate_object_qpos_adr
    global body1_id, body2_id, init_rel_pos, init_rel_rpy, dingo_joint_state_pub, kinova_joint_state_pub, dynamic_obstacle1_joint_state_pub, articulate_object_joint_state_pub
    global integral_error_base, prev_error_base
    global current_base_pos, current_base_vel, current_kinova_pos, current_kinova_vel
    global current_dynamic_obstacle1_pos, current_dynamic_obstacle1_vel, current_articulate_pos, current_articulate_vel
    global _qpos_buf, _qvel_buf, base_qpos_idx, base_qvel_idx, kinova_qpos_idx, kinova_qvel_idx, dynamic_qpos_idx
    global _current_base_pos, _current_base_vel, _current_kinova_pos, _current_kinova_vel, _current_dynamic_pos

    print(integral_error_base)

    # ROS节点初始化
    rospy.init_node('mujoco_controller', anonymous=True)
    rospy.loginfo("启动Mujoco控制器节点...")

    # 设置ROS发布器 - 发布实际关节状态
    dingo_joint_state_pub = rospy.Publisher('/dingo/joint_states', JointState, queue_size=1)
    kinova_joint_state_pub = rospy.Publisher('/kinova_gen3/joint_states', JointState, queue_size=1)
    dynamic_obstacle1_joint_state_pub = rospy.Publisher('/dynamic_obstacle1/joint_states', JointState, queue_size=1)
    articulate_object_joint_state_pub = rospy.Publisher('/articulate_object/joint_states', JointState, queue_size=1)

    # 设置ROS订阅器
    rospy.Subscriber('/optimal_control/desired_joint_states', JointState, joint_state_callback)
    rospy.Subscriber('/constraint_active', Bool, constraint_callback)

    # 从CSV文件读取初始位置
    csv_file = rospy.get_param('~csv_file', 'tongbot_place_99theta03_retimed_0005med.csv')  # 可通过参数指定CSV文件路径
    rospy.loginfo(f"从CSV文件读取初始位置: {csv_file}")
    initial_pos = []
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        first_row = next(reader)  # 读取第一行
        initial_pos = np.array([float(val) for val in first_row])  # 将第一行的值转换为浮点数并存储在initial_pos中

    # 参数设置
    model_file = rospy.get_param('~model_file', 'experiment/tongbot_hingecabinet_scene.xml')
    dt = 0.005  # 200Hz控制频率
    pause_duration = rospy.get_param('~pause_duration', 2.0)
    result_dir = rospy.get_param('~result_dir', 'mujoco_ros_sim2_results')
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
    dynamic_obstacle1_joint_names = ['x_translation', 'y_translation']
    dynamic_obstacle1_joint_ids = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in dynamic_obstacle1_joint_names]
    dynamic_obstacle1_qpos_adrs = [model.jnt_qposadr[jid] for jid in dynamic_obstacle1_joint_ids]
    dynamic_obstacle1_qvel_adrs = [model.jnt_dofadr[jid] for jid in dynamic_obstacle1_joint_ids]

    # 获取被操作的铰接式物体的关节ID（只有一个关节）
    articulate_object_joint_name = 'cabinet_bottom_right_door_joint'
    articulate_object_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, articulate_object_joint_name)
    articulate_object_qpos_adr = model.jnt_qposadr[articulate_object_joint_id]

    print(articulate_object_qpos_adr)
    print(articulate_object_joint_id)

    # 获取执行器ID
    base_actuator_names = ["velocity_x", "velocity_y", "velocity_yaw"]
    base_actuator_ids = [model.actuator(name).id for name in base_actuator_names]

    kinova_actuator_names = [f"joint_t{i}" for i in range(1, 8)]
    kinova_actuator_ids = [model.actuator(name).id for name in kinova_actuator_names]

    # 动态障碍物执行器 (速度控制)
    dynamic_obstacle1_actuator_names = ['x_translation', 'y_translation']
    dynamic_obstacle1_actuator_ids = [model.actuator(
        name).id for name in dynamic_obstacle1_actuator_names]

    # 获取约束相关body ID
    body1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bracelet_link")
    body2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottom_right_handle")

    # 初始化约束相对位姿
    init_rel_pos = None
    init_rel_rpy = None # 这里不需要初始化了，直接给定一个值,但是如果是一开始的csv文件是place动作的话，也可以按照之前的逻辑来初始化

    # 初始化预分配的 JointState 消息对象
    _init_publish_msgs(base_joint_names, kinova_joint_names)

    # 初始化 desired_positions 和 desired_velocities 数组
    global desired_positions, desired_velocities, desired_accelerations
    desired_positions = np.zeros(12)  # base(3) + kinova(7) + dynamic(2)
    desired_velocities = np.zeros(12)
    desired_accelerations = np.zeros(12)  # 保持兼容性

    # ---------- 在 model 加载并初始化 desired_* 之后：预分配全局 qpos/qvel 缓冲与索引 ----------
    _qpos_buf = np.empty(model.nq, dtype=float)   # 快速整体拷贝 qpos
    _qvel_buf = np.empty(model.nv, dtype=float)   # 快速整体拷贝 qvel

    base_qpos_idx = np.array(base_qpos_adrs, dtype=int)
    base_qvel_idx = np.array(base_qvel_adrs, dtype=int)
    kinova_qpos_idx = np.array(kinova_qpos_adrs, dtype=int)
    kinova_qvel_idx = np.array(kinova_qvel_adrs, dtype=int)
    dynamic_qpos_idx = np.array(dynamic_obstacle1_qpos_adrs, dtype=int)

    _current_base_pos = np.empty(len(base_qpos_idx), dtype=float)
    _current_base_vel = np.empty(len(base_qvel_idx), dtype=float)
    _current_kinova_pos = np.empty(len(kinova_qpos_idx), dtype=float)
    _current_kinova_vel = np.empty(len(kinova_qvel_idx), dtype=float)
    _current_dynamic_pos = np.empty(len(dynamic_qpos_idx), dtype=float)
    # -----------------------------------------------------------------

    try:
        # 尝试创建 viewer；若在无图形环境（或其他错误）中失败，则降级为 headless 模式
        viewer = None
        viewer_cm = None
        viewer_created = False
        try:
            viewer_cm = mujoco.viewer.launch_passive(model, data)
            viewer = viewer_cm.__enter__()
            viewer_created = True
        except Exception as e:
            rospy.logwarn(f"无法创建 Mujoco viewer，进入 headless 模式: {e}")
            viewer = None
            viewer_cm = None
            viewer_created = False

        if viewer_created:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20

        # 设置初始位置
        data.qpos[base_qpos_adrs] = initial_pos[:3]
        data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
        data.qvel[base_qvel_adrs] = [0, 0, 0]
        data.qvel[kinova_qvel_adrs] = [0]*7
        # 机器人相关的初始化位置完毕

        # 设置动态障碍物初始位置
        data.qpos[dynamic_obstacle1_qpos_adrs] = [-5.0, -5.0] #! 这里需要每次跑仿真之前，和OCS2的task.info中的一致，这个是必需的
        data.qvel[dynamic_obstacle1_qvel_adrs] = [0.0, 0.0]
        # 动态障碍物相关的初始化位置完毕

        # 设置被操作的铰接式物体初始位置
        data.qpos[articulate_object_qpos_adr] = float(initial_pos[10]) if len(initial_pos) == 11 else 0.0
        # data.qvel[articulate_object_qpos_adr] = 0.0 不需要

        mujoco.mj_step(model, data)
        if viewer_created:
            viewer.sync()

        # 记录约束初始位姿
        initialize_constraint_pose() # 目前在函数内之前给定一个定值

        # 初始暂停
        rospy.loginfo(f"等待第一条控制指令到来...")

        while not rospy.is_shutdown():
            with data_lock:
                if have_first_desired_msg:
                    rospy.loginfo("已收到第一条期望消息，结束初始暂停")
                    break
            data.qpos[base_qpos_adrs] = initial_pos[:3]
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10]
            data.qvel[base_qvel_adrs] = [0, 0, 0]
            data.qvel[kinova_qvel_adrs] = [0]*7
            # 机器人相关的初始化位置完毕

            # 设置动态障碍物初始位置
            data.qpos[dynamic_obstacle1_qpos_adrs] = [-5.0, -5.0] #! 这里需要每次跑仿真之前，和OCS2的task.info中的一致
            data.qvel[dynamic_obstacle1_qvel_adrs] = [0.0, 0.0]
            # 动态障碍物相关的初始化位置完毕

            # 设置被操作的铰接式物体初始位置
            data.qpos[articulate_object_qpos_adr] = float(initial_pos[10]) if len(initial_pos) == 11 else 0.0
            # data.qvel[articulate_object_qpos_adr] = 0.0 不需要

            with state_lock:
                current_base_pos = data.qpos[base_qpos_adrs].copy()
                current_base_vel = data.qvel[base_qvel_adrs].copy()
                current_kinova_pos = wrap_to_pi(data.qpos[kinova_qpos_adrs].copy())
                current_kinova_vel = data.qvel[kinova_qvel_adrs].copy()
            #read这里保留，但是对于动态障碍物的状态，qvel需要之后获取
                #? 这里还是决定先采用对humanoid采用直接赋值pos和vel的控制方式。
                current_dynamic_obstacle1_pos = data.qpos[dynamic_obstacle1_qpos_adrs].copy() if 'dynamic_obstacle1_qpos_adrs' in globals() else None #! 这里必须是当前的mujoco中真实的位置
                #但是速度并不在这里获取
                current_dynamic_obstacle1_vel = [0.8, 0.6] if 'dynamic_obstacle1_qpos_adrs' in globals() else None #! 这里保持和OCS2 task.info中一致
                current_articulate_pos = float(data.qpos[articulate_object_qpos_adr]) if 'articulate_object_qpos_adr' in globals() else None
                # 若需要铰接体速度，可读取 data.qvel 对应地址；此处保持 0 或使用 dynamic 值
                current_articulate_vel = float(data.qvel[articulate_object_qpos_adr]) if 'articulate_object_qpos_adr' in globals() else 0.0

            #所以这里应该有发布当前的状态
            publish_joint_states(current_base_pos, current_base_vel,
                                    current_kinova_pos, current_kinova_vel,
                                    current_dynamic_obstacle1_pos, current_dynamic_obstacle1_vel,
                                    current_articulate_pos, current_articulate_vel)
            #! MPC只需要订阅pos，vel并不需要，但是反正不耗时，所以就都发布了

            mujoco.mj_step(model, data)
            if viewer_created:
                viewer.sync()
            rospy.sleep(dt)

        # 主控制循环
        rospy.loginfo("开始轨迹跟踪...")
        sim_time = 0.0
        rate = rospy.Rate(1/dt)  # 200Hz

        # ===== 性能优化说明 =====
        # 1. 预分配并复用 JointState 消息对象 (_dingo_msg, _kinova_msg 等)
        # 2. 预分配临时计算数组 (_temp_base_error, _temp_kinova_pos_error 等)
        # 3. 减少不必要的 .copy() 调用，直接使用 numpy 视图
        # 4. 缩小锁粒度，避免长时间持有锁
        # 5. 使用 np.copyto 就地拷贝，避免创建新数组
        # 预期效果：从 ~6ms 降低到 ~4.0-5.5ms (约 10-35% 性能提升)
        # ========================

        # 循环耗时统计 ==========      耗时代码计算         ============
        iter_count = 0
        iter_times = []  # 保持最近若干次的耗时用于平均
        max_samples = 1000
        log_every = 1  # 每 log_every 次打印一次统计信息，log_every 控制打印频率（可改为 1 以每次打印）。

        # 启动仿真线程
        sim_thread = threading.Thread(target=simulation_thread, args=(
            model, data, viewer, dt, rate, base_actuator_ids, kinova_actuator_ids, kinova_joint_ids,
            dynamic_obstacle1_qpos_adrs, base_qpos_adrs, base_qvel_adrs, kinova_qpos_adrs, kinova_qvel_adrs,
            articulate_object_qpos_adr, Kp_base, Ki_base, Kd_base, Kp_kinova, Kd_kinova,
            base_joint_names, kinova_joint_names, result_dir
        ))
        # 不将子线程设置为 daemon，主线程将负责 join，避免主线程退出导致进程提前结束
        sim_thread.daemon = False
        sim_thread.start()

        # 启动渲染线程
        render_thread = threading.Thread(target=rendering_thread, args=(model, data, viewer, viewer_cm))
        render_thread.daemon = False
        render_thread.start()

        # 主线程负责等候子线程结束：轮询 stop_event/ROS 退出
        try:
            rospy.loginfo("主线程进入等待，按 Ctrl-C 可中断")
            while not stop_event.is_set() and not rospy.is_shutdown():
                time.sleep(0.1)
        except KeyboardInterrupt:
            rospy.loginfo("接收到键盘中断，通知子线程退出")
            stop_event.set()

        # 确保通知退出并触发 ROS 关机
        stop_event.set()
        try:
            rospy.signal_shutdown('Shutdown requested by main')
        except Exception:
            pass

        rospy.loginfo("等待子线程退出...")
        sim_thread.join(timeout=5.0)
        render_thread.join(timeout=5.0)

        # 确保退出时正确释放 viewer 上下文（若已创建）
        try:
            if viewer_cm is not None and viewer_created:
                try:
                    viewer_cm.__exit__(None, None, None)
                except Exception as e:
                    rospy.logwarn(f"viewer_cm.__exit__ 出错: {e}")
        except NameError:
            pass

        rospy.loginfo("子线程已退出或超时，主线程继续关闭")

    except rospy.ROSInterruptException:
        rospy.loginfo("ROS中断")
    except Exception as e:
        rospy.logerr(f"发生错误: {str(e)}")
        rospy.logerr(traceback.format_exc())  # 打印完整 traceback 到 ROS 日志
    finally:
        rospy.loginfo("保存结果...")
        # save_results(result_dir) # 暂时注释掉保存结果，避免长时间等待
        rospy.loginfo("节点关闭")

def simulation_thread(model, data, viewer, dt, rate, base_actuator_ids, kinova_actuator_ids, kinova_joint_ids,
                      dynamic_obstacle1_qpos_adrs, base_qpos_adrs, base_qvel_adrs, kinova_qpos_adrs, kinova_qvel_adrs,
                      articulate_object_qpos_adr, Kp_base, Ki_base, Kd_base, Kp_kinova, Kd_kinova,
                      base_joint_names, kinova_joint_names, result_dir):
    """仿真线程：负责高频控制循环（使用 stop_event 作为退出信号）"""
    global desired_positions, desired_velocities, new_data_available, have_first_desired_msg
    global constraint_active, current_base_pos, current_base_vel, current_kinova_pos, current_kinova_vel
    global current_dynamic_obstacle1_pos, current_dynamic_obstacle1_vel, current_articulate_pos, current_articulate_vel
    global integral_error_base, prev_error_base
    global iter_count, iter_times, max_samples, log_every
    global _qpos_buf, _qvel_buf, base_qpos_idx, base_qvel_idx, kinova_qpos_idx, kinova_qvel_idx, dynamic_qpos_idx
    global _current_base_pos, _current_base_vel, _current_kinova_pos, _current_kinova_vel, _current_dynamic_pos

    # 暂时禁用垃圾回收，减少GC导致的峰值延迟
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
        rospy.loginfo("仿真线程暂时禁用垃圾回收器，减少延迟峰值")

    sim_time = 0.0
    iter_count = 0
    iter_times = []
    max_samples = 1000
    log_every = 300  # 每300次迭代打印一次性能统计
    report_threshold = 0.008  # 若单次迭代超过8ms，则打印分段耗时用于定位瓶颈

    try:
        while not stop_event.is_set() and not rospy.is_shutdown():
            iter_start = time.time()
            # 分段计时，用于定位长耗时的阶段（仅在超阈值时打印）
            phase_times = {}
            phase_start = time.time()

            # 更新约束状态
            with weld_lock:
                data.eq_active[0] = 1 if constraint_active else 0
            phase_times['weld_lock'] = time.time() - phase_start
            phase_start = time.time()

            # 获取期望状态与计算误差
            with data_lock:
                # if new_data_available:
                np.copyto(_temp_base_error[:2], desired_positions[:2] - current_base_pos[:2])
                _temp_base_error[2] = wrap_to_pi(desired_positions[2]) - wrap_to_pi(current_base_pos[2])
                np.copyto(_temp_kinova_pos_error, desired_positions[3:10] - current_kinova_pos)
                np.copyto(_temp_kinova_vel_error, desired_velocities[3:10] - current_kinova_vel)
                # new_data_available = False
            phase_times['data_lock'] = time.time() - phase_start
            phase_start = time.time()

            # 计算误差
            base_error = _temp_base_error
            kinova_pos_error = _temp_kinova_pos_error
            kinova_vel_error = _temp_kinova_vel_error

            # PID控制 - 底盘
            integral_error_base += base_error * dt
            base_derivative = (base_error - prev_error_base) / dt
            np.copyto(_temp_base_control,
                    Kp_base * base_error +
                    Ki_base * integral_error_base +
                    Kd_base * base_derivative +
                    desired_velocities[:3])
            base_control = _temp_base_control
            np.copyto(prev_error_base, base_error)

            # PD控制 - Kinova
            np.copyto(_temp_kinova_qdd_des,
                    Kp_kinova * kinova_pos_error +
                    Kd_kinova * kinova_vel_error)
            kinova_qdd_des = _temp_kinova_qdd_des
            phase_times['control_calc'] = time.time() - phase_start
            phase_start = time.time()

            # 设置控制信号
            for idx, act_id in enumerate(base_actuator_ids):
                data.ctrl[act_id] = base_control[idx]

            data.qacc[:] = 0
            for idx, joint_id in enumerate(kinova_joint_ids):
                data.qacc[joint_id] = kinova_qdd_des[idx]
            phase_times['set_ctrl'] = time.time() - phase_start

            # mj_inverse 较耗时，单独计时
            phase_start = time.time()
            mujoco.mj_inverse(model, data)
            phase_times['mj_inverse'] = time.time() - phase_start
            phase_start = time.time()

            for idx, joint_id in enumerate(kinova_joint_ids):
                act_id = kinova_actuator_ids[idx]
                data.ctrl[act_id] = data.qfrc_inverse[joint_id]

            # ---------- 高效：一次性拷贝 + 向量化切片（替换原来耗时较多的读取段） ----------
            phase_start = time.time()

            # 1) 在短锁内做一次完整 qpos / qvel 的拷贝（C 层 memcpy，非常快）
            with state_lock:
                # 这里把 MuJoCo 的 data.qpos / data.qvel 一次性拷到本地缓冲
                np.copyto(_qpos_buf, data.qpos)
                np.copyto(_qvel_buf, data.qvel)
            phase_times['copy_raw'] = time.time() - phase_start
            phase_start = time.time()

            # 2) 在锁外使用 np.take / 切片把各部件拿出来（C 层实现，快速）
            #    out 参数就地写入预分配缓冲区，避免临时数组分配
            np.take(_qpos_buf, base_qpos_idx, out=_current_base_pos)
            np.take(_qvel_buf, base_qvel_idx, out=_current_base_vel)
            np.take(_qpos_buf, kinova_qpos_idx, out=_current_kinova_pos)
            np.take(_qvel_buf, kinova_qvel_idx, out=_current_kinova_vel)
            np.take(_qpos_buf, dynamic_qpos_idx, out=_current_dynamic_pos)

            # 3) 向量化处理角度（避免 Python 循环）
            #    注意：直接就地修改 _current_kinova_pos
            _current_kinova_pos[:] = ((_current_kinova_pos + np.pi) % (2*np.pi)) - np.pi

            phase_times['post_slice'] = time.time() - phase_start
            phase_start = time.time()

            # 4) 将处理后的缓冲区拷贝为全局 current_*（保证其他线程读取时安全）
            #    这里进行一次小的临界区，保证 current_* 的一致性（整个拷贝很快）
            with state_lock:
                current_base_pos = _current_base_pos.copy()
                current_base_vel = _current_base_vel.copy()
                current_kinova_pos = _current_kinova_pos.copy()
                current_kinova_vel = _current_kinova_vel.copy()
                current_dynamic_obstacle1_pos = _current_dynamic_pos.copy()
                # 把 dynamic 的期望速度保持原逻辑（也做 copy 以保证线程安全）
                current_dynamic_obstacle1_vel = desired_velocities[10:12].copy()
                # articulate 关节位置也从已拷贝的 _qpos_buf 中读取，避免再次访问 data
                current_articulate_pos = float(_qpos_buf[articulate_object_qpos_adr])

            phase_times['update_state'] = time.time() - phase_start
            phase_start = time.time()
            # -------------------------------------------------------------------------

            # # 更新动态障碍物位置（保留你的旧想法，若需要可打开）
            # with state_lock:
            #     data.qpos[dynamic_obstacle1_qpos_adrs] = desired_positions[10:12] + desired_velocities[10:12] * dt
            # phase_times['update_obstacle'] = time.time() - phase_start

            # mj_step 是另一个耗时操作，单独计时
            phase_start = time.time()
            mujoco.mj_step(model, data)
            phase_times['mj_step'] = time.time() - phase_start
            phase_start = time.time()

            # 发布状态（使用上面更新后的 current_*）
            publish_joint_states(current_base_pos, current_base_vel,
                                current_kinova_pos, current_kinova_vel,
                                current_dynamic_obstacle1_pos, current_dynamic_obstacle1_vel,
                                current_articulate_pos)
            phase_times['publish'] = time.time() - phase_start
            phase_start = time.time()

            # 检查约束违背
            constraint_is_active = False
            with weld_lock:
                constraint_is_active = constraint_active

            if constraint_is_active:
                constraint_violated = check_constraint_violation()
                if constraint_violated:
                    rospy.logerr("夹爪部分严重违背，停止仿真")
                    stop_event.set()
                    break
            phase_times['check_constraint'] = time.time() - phase_start

            # 耗时统计
            iter_elapsed = time.time() - iter_start
            iter_times.append(iter_elapsed)
            if len(iter_times) > max_samples:
                iter_times.pop(0)
            iter_count += 1

            if iter_count % log_every == 0:
                avg = sum(iter_times) / len(iter_times)
                mx = max(iter_times)
                mn = min(iter_times)
                print(f"仿真线程耗时统计（最近 {len(iter_times)} 次）：avg={avg:.6f}s last={iter_elapsed:.6f}s max={mx:.6f}s min={mn:.6f}s")

            # 若本次循环超过阈值，打印分段耗时用于定位问题
            if iter_elapsed > report_threshold:
                print(f">>> 耗时较长的迭代: {iter_elapsed*1000:.3f}ms, 分段耗时(ms): " +
                      ", ".join([f"{k}: {v*1000:.3f}" for k, v in phase_times.items()]))

            # 使用 rate 控制周期
            try:
                rate.sleep()
            except rospy.ROSInterruptException:
                break

    finally:
        # 在退出前恢复垃圾回收并手动收集一次
        if gc_was_enabled:
            try:
                gc.collect()  # 手动触发一次回收
                gc.enable()   # 恢复自动回收
                rospy.loginfo("仿真线程恢复垃圾回收器")
            except Exception as e:
                rospy.logwarn(f"恢复垃圾回收失败: {e}")

def rendering_thread(model, data, viewer, viewer_cm):
    """渲染线程：负责低频渲染（响应 stop_event）"""
    # 若未创建 viewer（headless 模式），直接退出
    if viewer is None:
        rospy.loginfo("未创建 viewer，渲染线程退出（headless 模式）")
        return

    render_rate = rospy.Rate(20)  # 降低到20Hz，减少锁争用

    try:
        # 使用 getattr 安全调用 is_running（以防不同 viewer 实现）
        is_running_fn = getattr(viewer, 'is_running', None)
        while not stop_event.is_set() and not rospy.is_shutdown() and (is_running_fn() if is_running_fn is not None else True):
            try:
                # 必须持有锁才能安全访问MuJoCo数据进行渲染
                # 尝试最小化持锁时间
                pre_sync = time.time()
                with state_lock:
                    viewer.sync()
                sync_time = time.time() - pre_sync

                # 若渲染耗时超过3ms，记录一下（可能是锁争用导致）
                if sync_time > 0.003:
                    rospy.logdebug(f"渲染sync耗时较长: {sync_time*1000:.3f}ms")
            except Exception as e:
                rospy.logwarn(f"渲染线程 sync 出错: {e}")
                break

            try:
                render_rate.sleep()
            except rospy.ROSInterruptException:
                break
    except Exception as e:
        rospy.logwarn(f"渲染线程发生未捕获异常: {e} \n{traceback.format_exc()}")
    finally:
        rospy.loginfo("渲染线程退出")
        # 注意：不要在渲染线程中调用 viewer_cm.__exit__，由主线程统一释放资源。

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        # 若 ROS 未初始化时使用 print 也能看到错误
        try:
            rospy.logerr(f"主程序异常退出: {e}")
            rospy.logerr(traceback.format_exc())
        except Exception:
            print("主程序异常退出:", e)
            import traceback as _tb
            print(_tb.format_exc())
        raise
