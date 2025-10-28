#!/usr/bin/env python3

import numpy as np
import mujoco
import time
import mujoco.viewer
import rospy
import threading
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import Bool
from scipy.spatial.transform import Rotation as R
import os
import datetime
import traceback

import csv

#! 这个是第十一版的ros模拟代码，因为之前经过这么多版本的测试，终于发现是viewer.sync()这个函数导致的延时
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

注意，经过上网查找：https://mujoco.readthedocs.io/en/3.3.5/python.html，在右下角有版本的选择
发现在3.3.5版本中，viewer.sync()函数有一个参数state_only，默认为False
如果设置为True，则只同步状态而不渲染图像，这样可以显著减少每次调用的时间开销：
终端的命令：
# 创建名为 mujoco39 的虚拟环境
mkvirtualenv mujoco39 -p $(which python3.9)
# 激活虚拟环境
workon mujoco39
pip install mujoco==3.3.5
pip show mujoco # 查看安装的 mujoco 版本
sudo apt install -y libgl1-mesa-glx libglfw3 libosmesa6-dev libgl1-mesa-dev libxrandr2
# 安装 PyYAML
pip install pyyaml
pip install scipy
# 安装 rospkg
pip install rospkg

原文说的是 viewer.sync(state_only=False) 这个函数的作用：

正常情况（state_only=False）
    sync 会把你的 物理模型 (mjModel) 和 物理数据 (mjData) 的所有改动，同步到可视化界面 (GUI)。
    这样，任何你在代码里对模型或数据的修改（比如几何体颜色 geom_rgba、关节参数），都能在可视化窗口里显示出来。
    但代价是：同步过程比较慢，因为需要把所有数据都拷贝一遍。

加速模式（state_only=True）

    sync 只同步 状态量 (mjSTATE_INTEGRATION)，也就是和物理仿真相关的基本变量，比如关节位置、速度等。
    然后它会调用 mj_forward 来更新动力学。
    这样速度快很多，但不会更新额外的东西。
    举例：如果你在代码里改了 geom_rgba（几何体颜色），用 state_only=True 就看不到更新，只有位置/姿态会变。
'''

# 全局变量（使用锁保护）
data_lock = threading.Lock()  # 用来读取和写入 期望的input
state_lock = threading.Lock()  # 用来读取和写入 当前的mujoco状态
weld_lock = threading.Lock()  # 用来读取和写入 mujoco的weld约束状态

# 共享数据
desired_positions = None
desired_velocities = None
desired_accelerations = None
constraint_active = True #! 初始时刻约束是激活的，这是由于我们测试的是place动作
new_data_available = False
have_first_desired_msg = False

# 记录数据
times = []
actual_base_positions = []
actual_base_velocities = []
desired_base_positions_list = []
desired_base_velocities_list = []
mpc_base_position_list = []
mpc_base_velocity_list = []

base_control_signals = []

base_position_errors = []

actual_kinova_positions = []
actual_kinova_velocities = []

desired_kinova_positions_list = []
desired_kinova_velocities_list = []

mpc_kinova_position_list = []
mpc_kinova_velocity_list = []

kinova_position_errors = []

kinova_desired_acc_list = []
kinova_ctrl_list = []
# 上面的是机器人的部分

# 下面是障碍物和铰接体的部分
actual_dynamic_obstacle1_positions = []
actual_dynamic_obstacle1_velocities = []

desired_dynamic_obstacle1_positions_list = []
desired_dynamic_obstacle1_velocities_list = []

mpc_dynamic_obstacle1_position_list = []
mpc_dynamic_obstacle1_velocity_list = []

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
_mujoco_observation_msg = None

# 全局发布器占位（将在 main 中初始化）
dingo_joint_state_pub = None
kinova_joint_state_pub = None
dynamic_obstacle1_joint_state_pub = None
articulate_object_joint_state_pub = None
mujoco_observation_joint_state_pub = None
# ================================================================================


def joint_state_callback(msg): #todo 传入的消息类型是jointstate,之后可以考虑改名字
    """处理期望关节状态的回调函数"""
    global desired_positions, desired_velocities, desired_accelerations, new_data_available, have_first_desired_msg

    # 使用短锁并就地拷贝到预分配缓冲区，避免创建新 numpy 数组
    with data_lock:
        if len(msg.position) == 13 and len(msg.velocity) == 13 :
            # 直接就地拷贝到全局数组，减少一次拷贝开销
            np.copyto(desired_positions[:3], msg.position[:3])
            np.copyto(desired_positions[3:10], msg.position[3:10])
            np.copyto(desired_positions[10:12], msg.position[11:13])
            np.copyto(desired_velocities[:3], msg.velocity[:3])
            np.copyto(desired_velocities[3:10], msg.velocity[3:10])
            np.copyto(desired_velocities[10:12], msg.velocity[11:13])
            #! 因为在qp中添加了静态障碍物，所以这类维度变为13

            # new_data_available = True
            if not have_first_desired_msg:
                have_first_desired_msg = True
                rospy.loginfo("收到第一条期望关节状态消息（valid 13-length JointState）")

def mpc_oc_callback(msg): # 接收mpc的最优控制信号
    """处理MPC最优控制结果的回调函数"""
    global mpc_optimal_positions, mpc_optimal_velocities

    with data_lock:
        if len(msg.data) == 26:  # 假设包含 base(3), kinova(7), dynamic(2) 的位置和速度，共 26 个元素
            np.copyto(mpc_optimal_positions[:3], msg.data[0:3])          # base positions
            np.copyto(mpc_optimal_positions[3:10], msg.data[3:10])      # kinova positions
            np.copyto(mpc_optimal_positions[10:12], msg.data[11:13])    # dynamic obstacle positions

            np.copyto(mpc_optimal_velocities[:3], msg.data[13:16])      # base velocities
            np.copyto(mpc_optimal_velocities[3:10], msg.data[16:23])    # kinova velocities
            np.copyto(mpc_optimal_velocities[10:12], msg.data[24:26])   # dynamic obstacle velocities

            # rospy.loginfo("收到MPC最优控制结果（valid 26-length Float64MultiArray）")
        else:
            rospy.logwarn(f"收到无效的MPC最优控制结果长度: {len(msg.data)}，期望 26")



def _init_publish_msgs(base_joint_names, kinova_joint_names):
    """初始化并预分配 JointState 消消息，用于循环中复用，减少分配开销"""
    global _dingo_msg, _kinova_msg, _dynamic_msg, _articulate_msg, _mujoco_observation_msg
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
    # Mujoco observation
    _mujoco_observation_msg = JointState()
    # 这里是上面所有name的合集
    _mujoco_observation_msg.name = list(base_joint_names) + list(kinova_joint_names) + ['articulate_joint', 'dynamic_x', 'dynamic_y']
    _mujoco_observation_msg.position = [0.0] * len(_mujoco_observation_msg.name)
    _mujoco_observation_msg.velocity = [0.0] * len(_mujoco_observation_msg.name)


def publish_joint_states(base_pos, base_vel,
                         kinova_pos, kinova_vel,
                         dynamic_pos=None, dynamic_vel=None,
                         articulate_pos=None, articulate_vel=None):
    """
    就地更新已预分配的 JointState 消息并发布，避免每次循环创建新消息和列表分配
    """
    global dingo_joint_state_pub, kinova_joint_state_pub
    global dynamic_obstacle1_joint_state_pub, articulate_object_joint_state_pub
    global mujoco_observation_joint_state_pub
    global _dingo_msg, _kinova_msg, _dynamic_msg, _articulate_msg
    global _mujoco_observation_msg

    try:
        now = rospy.Time.now()
        # # Dingo
        # if dingo_joint_state_pub is not None and _dingo_msg is not None:
        #     _dingo_msg.header.stamp = now
        #     # 就地逐元素赋值，避免创建新的 list
        #     for i in range(len(_dingo_msg.position)):
        #         _dingo_msg.position[i] = float(base_pos[i])
        #         _dingo_msg.velocity[i] = float(base_vel[i])
        #     dingo_joint_state_pub.publish(_dingo_msg)

        # # Kinova
        # if kinova_joint_state_pub is not None and _kinova_msg is not None:
        #     _kinova_msg.header.stamp = now
        #     for i in range(len(_kinova_msg.position)):
        #         _kinova_msg.position[i] = float(kinova_pos[i])
        #         _kinova_msg.velocity[i] = float(kinova_vel[i])
        #     kinova_joint_state_pub.publish(_kinova_msg)
        #read 这里主要是在仿真中可以一起发布，为了耗时更少，就不单独发送base和kinova了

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

        # Mujoco observation (发布单独topic), 用于仿真环境中的观测
        if mujoco_observation_joint_state_pub is not None and _mujoco_observation_msg is not None:
            _mujoco_observation_msg.header.stamp = now
            # 直接拼接所有关节的状态
            _mujoco_observation_msg.position = (
                list(base_pos) +
                list(kinova_pos) +
                [float(articulate_pos) if articulate_pos is not None else 0.0] +
                (list(dynamic_pos) if dynamic_pos is not None else [-9.0, -9.0])
            )
            _mujoco_observation_msg.velocity = (
                list(base_vel) +
                list(kinova_vel) +
                [float(articulate_vel) if articulate_vel is not None else 0.0] +
                (list(dynamic_vel) if dynamic_vel is not None else [0.0, 0.0])
            )
            mujoco_observation_joint_state_pub.publish(_mujoco_observation_msg)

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
    """
    记录约束初始相对位姿
    这个是机械臂link和铰接式物体的相对位姿
    用来在place操作的过程中，判断是否发生了位姿变化，来检测夹爪偏离夹持姿态过大，是否松开
    """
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
    global mpc_base_position_list, mpc_base_velocity_list
    global mpc_kinova_position_list, mpc_kinova_velocity_list
    global mpc_dynamic_obstacle1_position_list, mpc_dynamic_obstacle1_velocity_list

    # 转换记录数据为numpy数组
    times_arr = np.array(times)

    # 底盘数据
    actual_base_positions_arr = np.array(actual_base_positions)
    actual_base_velocities_arr = np.array(actual_base_velocities)
    desired_base_positions_arr = np.array(desired_base_positions_list)
    desired_base_velocities_arr = np.array(desired_base_velocities_list)
    mpc_base_positions_arr = np.array(mpc_base_position_list)
    mpc_base_velocities_arr = np.array(mpc_base_velocity_list)
    # base_control_signals_arr = np.array(base_control_signals) # 不保存控制信号
    base_position_errors_arr = np.array(base_position_errors)

    # Kinova数据
    actual_kinova_positions_arr = np.array(actual_kinova_positions)
    actual_kinova_velocities_arr = np.array(actual_kinova_velocities)
    desired_kinova_positions_arr = np.array(desired_kinova_positions_list)
    desired_kinova_velocities_arr = np.array(desired_kinova_velocities_list)
    mpc_kinova_positions_arr = np.array(mpc_kinova_position_list)
    mpc_kinova_velocities_arr = np.array(mpc_kinova_velocity_list)
    kinova_position_errors_arr = np.array(kinova_position_errors)
    # kinova_desired_acc_arr = np.array(kinova_desired_acc_list)
    # kinova_ctrl_arr = np.array(kinova_ctrl_list) # 不保存控制信号

    # 动态障碍物数据
    actual_dynamic_obstacle1_positions_arr = np.array(actual_dynamic_obstacle1_positions)
    actual_dynamic_obstacle1_velocities_arr = np.array(actual_dynamic_obstacle1_velocities)
    desired_dynamic_obstacle1_positions_arr = np.array(desired_dynamic_obstacle1_positions_list)
    desired_dynamic_obstacle1_velocities_arr = np.array(desired_dynamic_obstacle1_velocities_list)
    mpc_dynamic_obstacle1_positions_arr = np.array(mpc_dynamic_obstacle1_position_list)
    mpc_dynamic_obstacle1_velocities_arr = np.array(mpc_dynamic_obstacle1_velocity_list)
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
        mpc_base_positions=mpc_base_positions_arr,
        mpc_base_velocities=mpc_base_velocities_arr,
        # base_control_signals=base_control_signals_arr,
        base_position_errors=base_position_errors_arr,
        actual_kinova_positions=actual_kinova_positions_arr,
        actual_kinova_velocities=actual_kinova_velocities_arr,
        desired_kinova_positions=desired_kinova_positions_arr,
        desired_kinova_velocities=desired_kinova_velocities_arr,
        mpc_kinova_positions=mpc_kinova_positions_arr,
        mpc_kinova_velocities=mpc_kinova_velocities_arr,
        kinova_position_errors=kinova_position_errors_arr,
        # kinova_desired_acc=kinova_desired_acc_arr,
        # kinova_ctrl=kinova_ctrl_arr
        actual_dynamic_obstacle1_positions=actual_dynamic_obstacle1_positions_arr,
        actual_dynamic_obstacle1_velocities=actual_dynamic_obstacle1_velocities_arr,
        desired_dynamic_obstacle1_positions=desired_dynamic_obstacle1_positions_arr,
        desired_dynamic_obstacle1_velocities=desired_dynamic_obstacle1_velocities_arr,
        mpc_dynamic_obstacle1_positions=mpc_dynamic_obstacle1_positions_arr,
        mpc_dynamic_obstacle1_velocities=mpc_dynamic_obstacle1_velocities_arr,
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
    global mujoco_observation_joint_state_pub
    global integral_error_base, prev_error_base
    global current_base_pos, current_base_vel, current_kinova_pos, current_kinova_vel
    global current_dynamic_obstacle1_pos, current_dynamic_obstacle1_vel, current_articulate_pos, current_articulate_vel

    print(integral_error_base)

    # ROS节点初始化
    rospy.init_node('mujoco_controller', anonymous=True)
    rospy.loginfo("启动Mujoco控制器节点...")

    # 设置ROS发布器 - 发布实际关节状态
    dingo_joint_state_pub = rospy.Publisher('/dingo/joint_states', JointState, queue_size=1)
    kinova_joint_state_pub = rospy.Publisher('/kinova_gen3/joint_states', JointState, queue_size=1)
    dynamic_obstacle1_joint_state_pub = rospy.Publisher('/dynamic_obstacle1/joint_states', JointState, queue_size=1)
    articulate_object_joint_state_pub = rospy.Publisher('/articulate_object/joint_states', JointState, queue_size=1)
    mujoco_observation_joint_state_pub = rospy.Publisher('/mujoco_observation/joint_states', JointState, queue_size=1)

    # 设置ROS订阅器
    rospy.Subscriber('/optimal_control/qp_filter_command', JointState, joint_state_callback)
    rospy.Subscriber('/mujoco_weld_constraint_active', Bool, constraint_callback)
    # 新添加的用来同时订阅Optimal Control的结果
    rospy.Subscriber('/mpc_optimal_control', Float64MultiArray, mpc_oc_callback)

    # 从CSV文件读取初始位置
    csv_file = rospy.get_param('~csv_file', 'tongbot_place_99theta03_retimed_0005med.csv')  # 可通过参数指定CSV文件路径
    rospy.loginfo(f"从CSV文件读取初始位置: {csv_file}")
    initial_pos = []
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        first_row = next(reader)  # 读取第一行
        initial_pos = np.array([float(val) for val in first_row])  # 将第一行的值转换为浮点数并存储在initial_pos中
    #read 这个必须是VKC的初始文件，不是带有计算FK的结果文件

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
    articulate_object_joint_name = 'cabinet_bottom_right_door_joint' #这个是我在mujoco xml中定义的铰接体关节名字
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
    desired_positions = np.zeros(12)  # base(3) + kinova(7) + dynamic(2) 这里不算铰接体
    desired_velocities = np.zeros(12)
    desired_accelerations = np.zeros(12)  # 保持兼容性

    #! 初始化全局的MPC产生的最优控制的结果
    global mpc_optimal_positions, mpc_optimal_velocities
    mpc_optimal_positions = np.zeros(12)  # base(3) + kinova(7) + dynamic(2)
    mpc_optimal_velocities = np.zeros(12) # base(3) + kinova(7) + dynamic(2)

    try:
        # model.vis.map_shadow = 0  # 关闭阴影贴图
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 5.0
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -20

            flags = viewer.opt.flags
            for name in ("mjVIS_SHADOW", "mjVIS_FOG", "mjVIS_SKYBOX"):
                enum_val = getattr(mujoco.mjtVisFlag, name, None)
                if enum_val is not None:
                    flags[enum_val] = False

            if hasattr(model, "vis"):
                # 可能不存在的属性用 getattr 容错
                try:
                    model.vis.quality.shadowsize = 0
                except Exception:
                    pass
                try:
                    model.vis.map.shadowclip = 0
                    model.vis.map.shadowscale = 0
                except Exception:
                    pass

            # 2) 通过 viewer.opt.flags 关闭可用的可视化标志
            try:
                flags = viewer.opt.flags
                for name in ("mjVIS_SHADOW", "mjVIS_FOG", "mjVIS_SKYBOX", "mjVIS_WIREFRAME"):
                    enum_val = getattr(mujoco.mjtVisFlag, name, None)
                    if enum_val is not None:
                        flags[enum_val] = False
            except Exception:
                pass


            # 设置初始位置
            data.qpos[base_qpos_adrs] = initial_pos[:3]
            data.qpos[kinova_qpos_adrs] = initial_pos[3:10] # 这里是从csv_file中读取的初始位置
            data.qvel[base_qvel_adrs] = [0, 0, 0]
            data.qvel[kinova_qvel_adrs] = [0]*7
            # 机器人相关的初始化位置完毕

            # 设置动态障碍物初始位置
            data.qpos[dynamic_obstacle1_qpos_adrs] = [-5.0, -5.0] #fix 这里需要每次跑仿真之前，和OCS2的task.info中的一致，这个是必需的
            data.qvel[dynamic_obstacle1_qvel_adrs] = [0.0, 0.0]
            # 动态障碍物相关的初始化位置完毕

            # 设置被操作的铰接式物体初始位置
            data.qpos[articulate_object_qpos_adr] = float(initial_pos[10]) if len(initial_pos) == 11 else 0.0
            # data.qvel[articulate_object_qvel_adr] = 0.0 不需要

            mujoco.mj_step(model, data)
            viewer.sync(state_only=True)  #! 这里必须要有，否则会很慢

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
                data.qpos[dynamic_obstacle1_qpos_adrs] = [-0.2, -0.2] #! 这里需要每次跑仿真之前，和OCS2的task.info中的一致
                data.qvel[dynamic_obstacle1_qvel_adrs] = [0.0, 0.0]
                # 动态障碍物相关的初始化位置完毕

                # 设置被操作的铰接式物体初始位置
                data.qpos[articulate_object_qpos_adr] = float(initial_pos[10]) if len(initial_pos) == 11 else 0.0
                # data.qvel[articulate_object_qvel_adr] = 0.0 不需要

                with state_lock:
                    # base_pos = data.qpos[base_qpos_adrs].copy()
                    # base_vel = data.qvel[base_qvel_adrs].copy()
                    # kinova_pos = data.qpos[kinova_qpos_adrs].copy()
                    # kinova_vel = data.qvel[kinova_qvel_adrs].copy()
                    # dynamic_pos = data.qpos[dynamic_obstacle1_qpos_adrs].copy() if 'dynamic_obstacle1_qpos_adrs' in globals() else None
                    # dynamic_vel = [0.8, 0.6] if 'dynamic_obstacle1_qpos_adrs' in globals() else None #! 这里保持和OCS2 task.info中一致
                    # articulate_pos = float(data.qpos[articulate_object_qpos_adr]) if 'articulate_object_qpos_adr' in globals() else None
                    # # 若需要铰接体速度，可读取 data.qvel 对应地址；此处保持 0 或使用 dynamic 值
                    # articulate_vel = float(data.qvel[articulate_object_qpos_adr]) if 'articulate_object_qpos_adr' in globals() else 0.0

                    current_base_pos = data.qpos[base_qpos_adrs].copy()
                    current_base_vel = data.qvel[base_qvel_adrs].copy()
                    current_kinova_pos = wrap_to_pi(data.qpos[kinova_qpos_adrs].copy())
                    current_kinova_vel = data.qvel[kinova_qvel_adrs].copy()
                #read这里保留，但是对于动态障碍物的状态，qvel需要之后获取
                    #? 这里还是决定先采用对humanoid采用直接赋值pos和vel的控制方式。
                    current_dynamic_obstacle1_pos = data.qpos[dynamic_obstacle1_qpos_adrs].copy() if 'dynamic_obstacle1_qpos_adrs' in globals() else None #! 这里必须是当前的mujoco中真实的位置
                    # todo但是速度并不在这里获取
                    current_dynamic_obstacle1_vel = [0.0, 0.0] if 'dynamic_obstacle1_qpos_adrs' in globals() else None #! 这里保持和OCS2 task.info中一致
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
                viewer.sync(state_only=True)
                rospy.sleep(dt)

            # 主控制循环
            rospy.loginfo("开始轨迹跟踪...")
            # 收到第一条MPC/QP的命令之后，开始正式的控制循环
            sim_time = 0.0
            rate = rospy.Rate(1/dt)  # 200Hz

            # 循环耗时统计 ==========      耗时代码计算         ============
            iter_count = 0
            iter_times = []  # 保持最近若干次的耗时用于平均
            max_samples = 1000
            log_every = 1  # 每 log_every 次打印一次统计信息，log_every 控制打印频率（可改为 1 以每次打印）。

            # 分段耗时统计
            phase_times = {
                "控制器计算": [],
                "状态发布": [],
                "约束检查": [],
                "数据保存": []
            } # 字典数据类型，键值对，键是字符串，值是列表，用于存储每个阶段的耗时
            phase_names = list(phase_times.keys())

            while viewer.is_running() and not rospy.is_shutdown():
                # 记录本次迭代开始时间
                iter_start = time.time()

                # 更新约束状态
                with weld_lock:
                    data.eq_active[0] = 1 if constraint_active else 0
                #todo，为了模拟夹爪打开和关闭，当active的时候，就要修改gripper上的每一个joint的qpos，此前需要在rviz试一下gripper开启/闭合时的joint值

                # 获取期望状态（避免 .copy()，直接使用切片）
                with data_lock:
                    # 使用就地切片赋值，避免创建新数组
                    np.copyto(_temp_base_error[:2], desired_positions[:2] - current_base_pos[:2])
                    _temp_base_error[2] = wrap_to_pi(desired_positions[2]) - wrap_to_pi(current_base_pos[2])

                    np.copyto(_temp_kinova_pos_error, desired_positions[3:10] - current_kinova_pos)
                    np.copyto(_temp_kinova_vel_error, desired_velocities[3:10] - current_kinova_vel)

                # 计算误差（处理角度环绕）
                base_error = _temp_base_error  # 复用预分配数组

                kinova_pos_error = _temp_kinova_pos_error  # 复用预分配数组
                kinova_vel_error = _temp_kinova_vel_error  # 复用预分配数组

                for i in range(7):
                    kinova_pos_error[i] = desired_positions[3+i] - current_kinova_pos[i]  # 这里默认了kinova的关节值都是在-pi到pi之间的

                # PID控制 - 底盘
                integral_error_base += base_error * dt
                base_derivative = (base_error - prev_error_base) / dt
                np.copyto(_temp_base_control,
                         Kp_base * base_error +
                         Ki_base * integral_error_base +
                         Kd_base * base_derivative +
                         desired_velocities[:3])
                base_control = _temp_base_control  # 复用预分配数组
                # 就是把直接等于改成了np.copyto + = ，下面那个也是一样的，避免创建新数组
                np.copyto(prev_error_base, base_error)

                # PD控制 - Kinova
                np.copyto(_temp_kinova_qdd_des,
                         Kp_kinova * kinova_pos_error +
                         Kd_kinova * kinova_vel_error)
                kinova_qdd_des = _temp_kinova_qdd_des  # 复用预分配数组

                # 设置base-dingo控制信号，简单的前馈PID控制
                for idx, act_id in enumerate(base_actuator_ids):
                    data.ctrl[act_id] = base_control[idx]

                # 设置kinova期望加速度，计算逆动力学扭矩，根据当前的q_dot和期望的q_ddot，计算力矩，公式为：tau = M(q)*q_ddot + C(q, q_dot) + G(q)
                data.qacc[:] = 0
                for idx, joint_id in enumerate(kinova_joint_ids):
                    data.qacc[joint_id] = kinova_qdd_des[idx]

                # 计算逆动力学扭矩
                mujoco.mj_inverse(model, data)
                phase_times["控制器计算"].append(time.time() - iter_start)
                start = time.time()
                # 在注释掉这个动力学计算和Viewer渲染之后，循环的频率提高
                # 去掉之后，循环耗时统计（最近 23 次）：avg=0.000937s last=0.000840s max=0.001512s min=0.000840s
                #! 这个发现逆动力学的计算其实也就1~2ms的耗时，但是Viewr渲染占用了大约6ms的时间，更新mujoco的版本之后，缩短了渲染时间

                for idx, joint_id in enumerate(kinova_joint_ids):
                    # enumerate(kinova_joint_ids) 会返回一个迭代器，每次循环得到 (索引, 元素) 这样的元组。
                    act_id = kinova_actuator_ids[idx]
                    data.ctrl[act_id] = data.qfrc_inverse[joint_id]

                with state_lock:
                    data.qpos[dynamic_obstacle1_qpos_adrs] = desired_positions[10:12] + desired_velocities[10:12] * dt
                #read 这个就是使用直接赋值位置的方式，来代替mj_step，因为速度控制是不准确的，但是和下面的被注释掉的那行是起到同一个目的，但是数据可能会有一丁点差异

                # with state_lock:
                #     data.qpos[dynamic_obstacle1_qpos_adrs] = desired_positions[10:12]

                #read 这里是记录数据的部分，暂时注释掉，减少循环时间，start
                # 记录数据
                times.append(sim_time)
                actual_base_positions.append(current_base_pos.copy())
                actual_base_velocities.append(current_base_vel.copy())

                desired_base_positions_list.append(desired_positions[:3].copy())
                desired_base_velocities_list.append(desired_velocities[:3].copy())
                mpc_base_position_list.append(mpc_optimal_positions[:3].copy())
                mpc_base_velocity_list.append(mpc_optimal_velocities[:3].copy())

                # base_control_signals.append(base_control.copy())

                base_position_errors.append(base_error.copy())

                actual_kinova_positions.append(current_kinova_pos.copy())
                actual_kinova_velocities.append(current_kinova_vel.copy())

                desired_kinova_positions_list.append(desired_positions[3:10].copy())
                desired_kinova_velocities_list.append(desired_velocities[3:10].copy())
                mpc_kinova_position_list.append(mpc_optimal_positions[3:10].copy())
                mpc_kinova_velocity_list.append(mpc_optimal_velocities[3:10].copy())

                kinova_position_errors.append(kinova_pos_error.copy())
                # kinova_desired_acc_list.append(kinova_qdd_des.copy())
                # kinova_ctrl_list.append(
                #     [data.ctrl[act_id] for act_id in kinova_actuator_ids])
                actual_dynamic_obstacle1_positions.append(current_dynamic_obstacle1_pos.copy())
                actual_dynamic_obstacle1_velocities.append(current_dynamic_obstacle1_vel.copy())
                desired_dynamic_obstacle1_positions_list.append(desired_positions[10:12].copy())
                desired_dynamic_obstacle1_velocities_list.append(desired_velocities[10:12].copy())
                mpc_dynamic_obstacle1_position_list.append(mpc_optimal_positions[10:12].copy())
                mpc_dynamic_obstacle1_velocity_list.append(mpc_optimal_velocities[10:12].copy())
                dynamic_obstacle1_position_errors.append((desired_positions[10:12] - current_dynamic_obstacle1_pos).copy())
                actual_articulate_positions.append(current_articulate_pos)
                sim_time += dt
                phase_times["数据保存"].append(time.time() - start)
                start = time.time()
                #read 这里是记录数据的部分，暂时注释掉，减少循环时间，end，记得同时解开/开启下面保存结果save_results的注

                # 步进仿真
                mujoco.mj_step(model, data)
                viewer.sync(state_only=True)
                #! 在注释掉这个渲染之后，循环的频率提高
                #! 循环耗时统计（最近 1000 次）：avg=0.001657s last=0.001863s max=0.004047s min=0.001353s

                #? 在使用了mjstep函数之后，各个数据就发生了变化，就可以获取最新的状态了
                # 获取当前状态（减少不必要的 .copy()）
                with state_lock:
                    current_base_pos = data.qpos[base_qpos_adrs]  # 移除 .copy()，直接使用视图
                    current_base_vel = data.qvel[base_qvel_adrs]  # 移除 .copy()
                    current_kinova_pos = wrap_to_pi(data.qpos[kinova_qpos_adrs])  # 移除内部 .copy()
                    current_kinova_vel = data.qvel[kinova_qvel_adrs]  # 移除 .copy()
                    #? 这里还是决定先采用对humanoid采用直接赋值pos和vel的控制方式。
                    current_dynamic_obstacle1_pos = data.qpos[dynamic_obstacle1_qpos_adrs]  # 移除 .copy()
                    # current_dynamic_obstacle1_pos = data.qpos[dynamic_obstacle1_qpos_adrs].copy() + desired_dynamic_obstacle1_vel * dt
                    current_dynamic_obstacle1_vel = desired_velocities[10:12]  # 移除 .copy()，直接使用视图
                    current_articulate_pos = float(data.qpos[articulate_object_qpos_adr])


                #发布当前的状态（使用预分配消息，避免每次创建新对象）
                publish_joint_states(current_base_pos, current_base_vel,
                                        current_kinova_pos, current_kinova_vel,
                                        current_dynamic_obstacle1_pos, current_dynamic_obstacle1_vel,
                                        current_articulate_pos)
                phase_times["状态发布"].append(time.time() - start)
                start = time.time()


                # 检查约束违背（缩小锁粒度）
                constraint_is_active = False
                with weld_lock:
                    constraint_is_active = constraint_active

                if constraint_is_active:
                    constraint_violated = check_constraint_violation()
                    phase_times["约束检查"].append(time.time() - start)
                    # 如果约束严重违背，停止仿真
                    if constraint_violated:
                        rospy.logerr("夹爪部分严重违背，停止仿真")
                        # break
                    #todo 这里的逻辑目前是这样设置的，停止仿真，但是之后可能需要更改只是ros输出error，仿真继续

                # 计算并记录本次迭代耗时 =========================  耗时计算 =========================================
                iter_elapsed = time.time() - iter_start
                iter_times.append(iter_elapsed)
                if len(iter_times) > max_samples:
                    iter_times.pop(0)
                iter_count += 1
                # print(f"循环耗时last={iter_elapsed:.6f}s")

                # 打印每个阶段最近一次耗时（单位 ms）
                try:
                    last_parts_ms = {name: (phase_times[name][-1]*1000 if len(phase_times.get(name, []))>0 else 0.0) for name in phase_names}
                    parts_str = " | ".join([f"{name}: {last_parts_ms[name]:.3f}ms" for name in phase_names])
                    # print(f"分段耗时（最近一次）: {parts_str} | total: {iter_elapsed*1000:.3f}ms")
                except Exception:
                    pass

                if len(iter_times) > max_samples:
                    iter_times.pop(0)

                # 周期性打印统计信息
                if iter_count % log_every == 0:
                    avg = sum(iter_times) / len(iter_times)
                    mx = max(iter_times)
                    mn = min(iter_times)
                    # print(f"循环耗时统计（最近 {len(iter_times)} 次）：avg={avg:.6f}s last={iter_elapsed:.6f}s max={mx:.6f}s min={mn:.6f}s")


                rate.sleep()

    except rospy.ROSInterruptException:
        rospy.loginfo("ROS中断")
    except Exception as e:
        rospy.logerr(f"发生错误: {str(e)}")
        rospy.logerr(traceback.format_exc())  # 打印完整 traceback 到 ROS 日志
    finally:
        rospy.loginfo("保存结果...")
        # save_results(result_dir) # 暂时注释掉保存结果，避免长时间等待
        rospy.loginfo("节点关闭")

if __name__ == "__main__":
    main()