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
import traceback

import csv

#! 这个是第十版的ros模拟代码，对test_ros_sim3.py的进行了把Viewr的线程分离出来，
#! 然后，本来想着让AI结合unitree的代码来完善一下，但是结果一直运行报错
'''
许多参数记得修改：如果是pick，记得修改constraint_active的初始值为False，以及csv_file的名称，以及npz的名称control_results
                是place，记得修改constraint_active的初始值为True，以及csv_file的名称，以及npz的名称control_place_results
在运行sim2的时候发现，循环的耗时平均值在5.2ms，最大值是8ms，所以想着按照修改publish函数，避免每次都实例化msg类，以及避免一些copy来加速
但是发现并没有提升多少。想着kuavo和四足狗的仿真肯定是写好了，所以网上搜索了一下
https://github.com/unitreerobotics/unitree_mujoco/blob/main/simulate_python/unitree_mujoco.py
这个就是只有接收mujoco的处理，把mujooc的step和Viewr放在两个线程中了，SDK bridge中处理了input和发布状态

此外，kuavo的mujoco和玉树的一样，也都使用了mujoco的C++/C版本
/home/diamondlee/kuavo-ros-control_1030/kuavo-ros-control/src/mujoco
https://github.com/unitreerobotics/unitree_mujoco/blob/main/simulate

'''

# 全局变量（使用锁保护）
data_lock = threading.Lock()  # 用来读取和写入 期望的input
state_lock = threading.Lock()  # 用来读取和写入 当前的mujoco状态
weld_lock = threading.Lock()  # 用来读取和写入 mujoco的weld约束状态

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


def joint_state_callback(msg): #todo 传入的消息类型是jointstate,之后可以考虑改名字
    """处理期望关节状态的回调函数"""
    global desired_positions, desired_velocities, desired_accelerations, new_data_available, have_first_desired_msg

    # 使用短锁并就地拷贝到预分配缓冲区，避免创建新 numpy 数组
    with data_lock:
        if len(msg.position) == 12 and len(msg.velocity) == 12 and len(msg.effort) == 12:
            # 直接就地拷贝到全局数组，减少一次拷贝开销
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
    global init_rel_pos, init_rel_rpy

    init_rel_pos = [ 4.06699445e-04, 2.64403734e-06, -2.48647725e-01] # 直接赋值, 单位是米
    init_rel_rpy = [ 1.11959481e-05, -1.88994917e-04,  7.93395829e-04] # 直接复制， 单位是弧度

    rospy.loginfo(f"约束初始相对位置: {init_rel_pos} m" )
    rospy.loginfo(f"约束初始相对欧拉角: {np.rad2deg(init_rel_rpy)}o deg ")
#read这里之所以是记录初始位姿是因为在tongbot_joint2.py中，是直接从place的初始时刻开始的，所以这里需要记录初始位姿
#read所以要改成一个定值，就是一开始给定好的值，然后直接赋值给init_rel_pos和init_rel_rpy，这个值可以从从joint2中打印出来。
# Initial relative position: [ 4.06699445e-04  2.64403734e-06 -2.48647725e-01]
# Initial relative RPY: [ 1.11959481e-05 -1.88994917e-04  7.93395829e-04]

def check_constraint_violation():
    """检查约束是否违背"""
    global model, data, body1_id, body2_id, init_rel_pos, init_rel_rpy

    if init_rel_pos is None or init_rel_rpy is None:
        return False

    # 读取 mujoco 数据需要短锁保护，避免与 mj_step/渲染并发访问导致段错误
    with state_lock:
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

#read这里的代码目前看起来也没有什么问题，rel_pos计算的是在body1坐标系下的相对位置，是用来检测夹爪是否保持夹持状态的

def save_results(result_dir):
    """保存结果数据"""
    global times, actual_base_positions, actual_base_velocities, desired_base_positions_list
    global desired_base_velocities_list, base_control_signals, base_position_errors
    global actual_kinova_positions, actual_kinova_velocities, desired_kinova_positions_list
    global desired_kinova_velocities_list, kinova_position_errors, kinova_desired_acc_list, kinova_ctrl_list
    global actual_dynamic_obstacle1_positions, actual_dynamic_obstacle1_velocities
    global desired_dynamic_obstacle1_positions_list, desired_dynamic_obstacle1_velocities_list
    global dynamic_obstacle1_position_errors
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

def _make_snapshot_buffers():
    """创建双缓冲快照并返回元组：(buffers, index_lock, latest_index, write_index, snapshot_event)
    buffers 为两个 dict，内部使用预分配 numpy 数组以便就地拷贝。"""
    buffers = [dict(), dict()]
    # 预分配数组结构（根据本脚本使用的量）
    buffers[0]['base_pos'] = np.zeros(3)
    buffers[0]['base_vel'] = np.zeros(3)
    buffers[0]['kinova_pos'] = np.zeros(7)
    buffers[0]['kinova_vel'] = np.zeros(7)
    buffers[0]['dynamic_pos'] = np.zeros(2)
    buffers[0]['dynamic_vel'] = np.zeros(2)
    buffers[0]['articulate_pos'] = 0.0

    buffers[1]['base_pos'] = np.zeros(3)
    buffers[1]['base_vel'] = np.zeros(3)
    buffers[1]['kinova_pos'] = np.zeros(7)
    buffers[1]['kinova_vel'] = np.zeros(7)
    buffers[1]['dynamic_pos'] = np.zeros(2)
    buffers[1]['dynamic_vel'] = np.zeros(2)
    buffers[1]['articulate_pos'] = 0.0

    index_lock = threading.Lock()
    latest_index = [0]
    write_index = [1]
    snapshot_event = threading.Event()
    return buffers, index_lock, latest_index, write_index, snapshot_event


class SimulationThread(threading.Thread):
    """仿真线程：负责物理步进、控制计算并将最小量状态写入快照缓冲（短锁、np.copyto）。"""
    def __init__(self, model, data, dt, stop_event, buffers, index_lock, latest_index_ref, write_index_ref, snapshot_event):
        super().__init__(daemon=True)
        self.model = model
        self.data = data
        self.dt = dt
        self.stop_event = stop_event
        self.buffers = buffers
        self.index_lock = index_lock
        self.latest_index_ref = latest_index_ref
        self.write_index_ref = write_index_ref
        self.snapshot_event = snapshot_event

    def run(self):
        global base_actuator_ids, kinova_actuator_ids
        global kinova_joint_ids, kinova_qpos_adrs, kinova_qvel_adrs
        global base_qpos_adrs, base_qvel_adrs, dynamic_obstacle1_qpos_adrs, dynamic_obstacle1_qvel_adrs, articulate_object_qpos_adr
        global desired_positions, desired_velocities
        global integral_error_base, prev_error_base
        global Kp_base, Ki_base, Kd_base, Kp_kinova, Kd_kinova

        rate = rospy.Rate(1.0 / self.dt)
        # write_index_ref 是单元素列表，取其第一个元素作为当前写入索引
        write_idx = self.write_index_ref[0]
        while not rospy.is_shutdown() and not self.stop_event.is_set():
            t_start = time.time()
            # update weld flag quickly
            with weld_lock:
                self.data.eq_active[0] = 1 if constraint_active else 0

            # 获取期望（短锁）
            with data_lock:
                # 直接读取视图到局部变量（避免复制大数组）
                desired_pos_local = desired_positions.copy()
                desired_vel_local = desired_velocities.copy()

            # 计算控制（与原逻辑保持一致，但不读取/写共享 current_* 变量）
            # base/kinova 控制
            # 处理底盘误差
            base_error = np.zeros(3)
            base_error[:2] = desired_pos_local[:2] - self.data.qpos[base_qpos_adrs][:2]
            base_error[2] = wrap_to_pi(desired_pos_local[2]) - wrap_to_pi(self.data.qpos[base_qpos_adrs][2])
            integral_error_base[:] = integral_error_base + base_error * self.dt
            base_derivative = (base_error - prev_error_base) / self.dt
            base_control = Kp_base * base_error + Ki_base * integral_error_base + Kd_base * base_derivative + desired_vel_local[:3]
            prev_error_base[:] = base_error
            for idx, act_id in enumerate(base_actuator_ids):
                self.data.ctrl[act_id] = base_control[idx]

            # kinova
            kinova_pos = wrap_to_pi(self.data.qpos[kinova_qpos_adrs])
            kinova_vel = self.data.qvel[kinova_qvel_adrs]
            kinova_pos_error = desired_pos_local[3:10] - kinova_pos
            kinova_vel_error = desired_vel_local[3:10] - kinova_vel
            kinova_qdd_des = Kp_kinova * kinova_pos_error + Kd_kinova * kinova_vel_error
            self.data.qacc[:] = 0
            for idx, joint_id in enumerate(kinova_joint_ids):
                self.data.qacc[joint_id] = kinova_qdd_des[idx]
            mujoco.mj_inverse(self.model, self.data)
            for idx, joint_id in enumerate(kinova_joint_ids):
                act_id = kinova_actuator_ids[idx]
                self.data.ctrl[act_id] = self.data.qfrc_inverse[joint_id]

            # 动态障碍物直接写入 qpos（短锁）
            with state_lock:
                self.data.qpos[dynamic_obstacle1_qpos_adrs] = desired_pos_local[10:12] + desired_vel_local[10:12] * self.dt

            # 步进仿真
            mujoco.mj_step(self.model, self.data)

            # 写入快照（短锁 + np.copyto）
            with state_lock:
                write_buf = self.buffers[write_idx]
                np.copyto(write_buf['base_pos'], self.data.qpos[base_qpos_adrs])
                np.copyto(write_buf['base_vel'], self.data.qvel[base_qvel_adrs])
                np.copyto(write_buf['kinova_pos'], wrap_to_pi(self.data.qpos[kinova_qpos_adrs]))
                np.copyto(write_buf['kinova_vel'], self.data.qvel[kinova_qvel_adrs])
                np.copyto(write_buf['dynamic_pos'], self.data.qpos[dynamic_obstacle1_qpos_adrs])
                # dynamic_vel 这里使用期望速度（OCS2 保持一致）
                np.copyto(write_buf['dynamic_vel'], desired_vel_local[10:12])
                write_buf['articulate_pos'] = float(self.data.qpos[articulate_object_qpos_adr])

            # 交换索引（短锁）——使用可变单元素列表进行跨线程更新
            with self.index_lock:
                # 将写入缓冲设置为最新
                self.latest_index_ref[0] = write_idx
                # 切换 write_idx
                write_idx = 1 - write_idx
                self.write_index_ref[0] = write_idx
            # 通知发布线程有新数据
            self.snapshot_event.set()

            # 保持固定步长
            elapsed = time.time() - t_start
            sleep_time = max(0.0, self.dt - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
        rospy.loginfo("SimulationThread 已退出")


class PublisherThread(threading.Thread):
    """发布线程：以指定频率读取双缓冲快照并发布，尽量在锁外完成耗时操作。"""
    def __init__(self, stop_event, buffers, index_lock, latest_index_ref, snapshot_event, publish_hz=200):
        super().__init__(daemon=True)
        self.stop_event = stop_event
        self.buffers = buffers
        self.index_lock = index_lock
        self.latest_index_ref = latest_index_ref
        self.snapshot_event = snapshot_event
        self.publish_hz = publish_hz

    def run(self):
        rate = rospy.Rate(self.publish_hz)
        local_copy = {
            'base_pos': np.zeros(3), 'base_vel': np.zeros(3),
            'kinova_pos': np.zeros(7), 'kinova_vel': np.zeros(7),
            'dynamic_pos': np.zeros(2), 'dynamic_vel': np.zeros(2),
            'articulate_pos': 0.0
        }
        while not rospy.is_shutdown() and not self.stop_event.is_set():
            # 等待事件或到达周期
            self.snapshot_event.wait(timeout=1.0 / max(1, self.publish_hz))
            # 读取最新索引（短锁）
            with self.index_lock:
                latest = self.latest_index_ref[0]
                # 复制指向的缓冲句柄（结构体内部为 numpy，可就地 copyto）
                buf = self.buffers[latest]
                np.copyto(local_copy['base_pos'], buf['base_pos'])
                np.copyto(local_copy['base_vel'], buf['base_vel'])
                np.copyto(local_copy['kinova_pos'], buf['kinova_pos'])
                np.copyto(local_copy['kinova_vel'], buf['kinova_vel'])
                np.copyto(local_copy['dynamic_pos'], buf['dynamic_pos'])
                np.copyto(local_copy['dynamic_vel'], buf['dynamic_vel'])
                local_copy['articulate_pos'] = buf['articulate_pos']
            # 清除事件（允许下一次 set）
            self.snapshot_event.clear()

            # 在锁外进行发布（耗时操作）
            try:
                publish_joint_states(
                    local_copy['base_pos'], local_copy['base_vel'],
                    local_copy['kinova_pos'], local_copy['kinova_vel'],
                    local_copy['dynamic_pos'], local_copy['dynamic_vel'],
                    local_copy['articulate_pos'], None
                )
            except Exception as e:
                rospy.logerr(f"发布线程异常: {e}")

            rate.sleep()
        rospy.loginfo("PublisherThread 已退出")


class RenderThread(threading.Thread):
    """渲染线程：独立调用 viewer.sync()，降低主线程负担。"""
    def __init__(self, viewer, stop_event, render_hz=60):
        super().__init__(daemon=True)
        self.viewer = viewer
        self.stop_event = stop_event
        self.render_hz = render_hz

    def run(self):
        rate = rospy.Rate(self.render_hz)
        try:
            while not rospy.is_shutdown() and not self.stop_event.is_set() and self.viewer.is_running():
                try:
                    # sync 可能会读取 data，和仿真线程的 mj_step 并发会导致段错误，短锁保护
                    with state_lock:
                        self.viewer.sync()
                except Exception:
                    # viewer 可能在关闭时抛异常，忽略
                    pass
                rate.sleep()
        finally:
            rospy.loginfo("RenderThread 已退出")


def main():
    global model, data, simulation_initialized
    global base_joint_names, kinova_joint_names, base_qpos_adrs, base_qvel_adrs
    global base_joint_ids, kinova_joint_ids
    global kinova_qpos_adrs, kinova_qvel_adrs, base_actuator_ids, kinova_actuator_ids
    global dynamic_obstacle1_qpos_adrs, dynamic_obstacle1_qvel_adrs, dynamic_obstacle1_actuator_ids, dynamic_obstacle1_joint_ids
    global articulate_object_qpos_adr, articulate_object_joint_id
    global body1_id, body2_id, init_rel_pos, init_rel_rpy, dingo_joint_state_pub, kinova_joint_state_pub, dynamic_obstacle1_joint_state_pub, articulate_object_joint_state_pub
    global integral_error_base, prev_error_base

    rospy.init_node('mujoco_controller', anonymous=True)
    rospy.loginfo("启动Mujoco控制器节点（多线程版）...")

    # 发布器/订阅器同之前
    dingo_joint_state_pub = rospy.Publisher('/dingo/joint_states', JointState, queue_size=1)
    kinova_joint_state_pub = rospy.Publisher('/kinova_gen3/joint_states', JointState, queue_size=1)
    dynamic_obstacle1_joint_state_pub = rospy.Publisher('/dynamic_obstacle1/joint_states', JointState, queue_size=1)
    articulate_object_joint_state_pub = rospy.Publisher('/articulate_object/joint_states', JointState, queue_size=1)

    rospy.Subscriber('/optimal_control/desired_joint_states', JointState, joint_state_callback)
    rospy.Subscriber('/constraint_active', Bool, constraint_callback)

    # 参数和模型加载与原来一致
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

    # PID 参数复用
    global Kp_base, Ki_base, Kd_base, Kp_kinova, Kd_kinova
    Kp_base = np.array([100.0, 200.0, 50.0])
    Ki_base = np.array([0.1, 0.9, 0.1])
    Kd_base = np.array([5.0, 5.0, 3.5])
    Kp_kinova = np.array([2200.0, 1750.0, 1200.0, 1500.0, 1500.0, 800.0, 800.0])
    Kd_kinova = np.array([100.0, 50.0, 50.0, 50.0, 10.0, 10.0, 10.0])

    model = mujoco.MjModel.from_xml_path(model_file)
    data = mujoco.MjData(model)
    model.opt.timestep = dt

    # 获取 ids 同原逻辑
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

    init_rel_pos = None
    init_rel_rpy = None

    # 初始化预分配消息与 desired arrays
    _init_publish_msgs(base_joint_names, kinova_joint_names)
    global desired_positions, desired_velocities, desired_accelerations
    desired_positions = np.zeros(12)
    desired_velocities = np.zeros(12)
    desired_accelerations = np.zeros(12)

    # 创建双缓冲快照
    buffers, index_lock, latest_index, write_index, snapshot_event = _make_snapshot_buffers()
    # latest_index 和 write_index 以整数变量形式通过闭包传递/修改

    stop_event = threading.Event()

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
            data.qpos[dynamic_obstacle1_qpos_adrs] = [-5.0, -5.0]
            data.qvel[dynamic_obstacle1_qvel_adrs] = [0.0, 0.0]
            data.qpos[articulate_object_qpos_adr] = float(initial_pos[10]) if len(initial_pos) == 11 else 0.0

            mujoco.mj_step(model, data)

            initialize_constraint_pose()

            # 启动子线程：仿真、发布、渲染
            sim_thread = SimulationThread(model, data, dt, stop_event, buffers, index_lock, latest_index, write_index, snapshot_event)
            pub_thread = PublisherThread(stop_event, buffers, index_lock, latest_index, snapshot_event, publish_hz=int(1.0/dt))
            render_thread = RenderThread(viewer, stop_event, render_hz=60)

            sim_thread.start()
            pub_thread.start()
            render_thread.start()

            rospy.loginfo("多线程仿真已启动，等待中断（Ctrl-C）...")

            # 主线程仅用于监控、响应 shutdown、优雅退出
            while viewer.is_running() and not rospy.is_shutdown():
                # 检查约束状态，若严重违背可触发停止（尽量避免长时间持 weld_lock）
                with weld_lock:
                    constraint_is_active = constraint_active
                if constraint_is_active:
                    # 快速检查违背以决定是否停止
                    if check_constraint_violation():
                        rospy.logerr("约束违背，停止仿真")
                        break
                time.sleep(0.1)

            # 触发停止并 join
            stop_event.set()
            sim_thread.join(timeout=1.0)
            pub_thread.join(timeout=1.0)
            render_thread.join(timeout=1.0)

    except Exception as e:
        rospy.logerr(f"发生错误: {e}\n{traceback.format_exc()}")
    finally:
        rospy.loginfo("保存结果...（略）")
        rospy.loginfo("节点关闭")


if __name__ == "__main__":
    main()