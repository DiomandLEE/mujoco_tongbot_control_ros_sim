#!/usr/bin/env python
import rospy
import numpy as np
import mujoco
import tf
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry

class MujocoSimNode:
    def __init__(self):
        # 初始化ROS节点
        rospy.init_node('mujoco_simulator', anonymous=True)

        # 获取参数
        model_path = rospy.get_param('~model_path', 'scence.xml')
        sim_rate = rospy.get_param('~sim_rate', 100.0)  # Hz
        self.dt = 1.0 / sim_rate

        # 加载Mujoco模型
        try:
            self.model = mujoco.MjModel.from_xml_path(model_path)
            self.data = mujoco.MjData(self.model)
            rospy.loginfo(f"Successfully loaded Mujoco model from {model_path}")
        except Exception as e:
            rospy.logerr(f"Failed to load Mujoco model: {e}")
            rospy.signal_shutdown("Model loading failed")
            return

        # 设置仿真步长
        self.model.opt.timestep = self.dt

        # 获取关节ID
        self.joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
        self.joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.joint_names
        ]
        self.qpos_adrs = [self.model.jnt_qposadr[jid] for jid in self.joint_ids]
        self.qvel_adrs = [self.model.jnt_dofadr[jid] for jid in self.joint_ids]

        # 创建发布器
        self.joint_state_pub = rospy.Publisher('/joint_states', JointState, queue_size=10)
        self.odom_pub = rospy.Publisher('/odom', Odometry, queue_size=10)

        # 创建订阅器
        rospy.Subscriber('/control_cmd', Twist, self.control_cmd_callback)

        # 控制变量
        self.control_cmd = np.zeros(3)  # [vx, vy, vyaw]
        self.last_control_time = rospy.Time.now()

        # 初始化仿真
        self.reset_simulation()

        # 创建定时器
        rospy.Timer(rospy.Duration(self.dt), self.sim_loop)

        rospy.loginfo("Mujoco simulator node initialized")

    def reset_simulation(self):
        """重置仿真到初始状态"""
        mujoco.mj_resetData(self.model, self.data)
        rospy.loginfo("Simulation reset")

    def control_cmd_callback(self, msg):
        """处理控制命令回调"""
        # 保存控制命令
        self.control_cmd = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        self.last_control_time = rospy.Time.now()

    def apply_control(self):
        """应用控制命令到仿真"""
        # 获取当前状态
        current_pos = self.data.qpos[self.qpos_adrs].copy()
        current_vel = self.data.qvel[self.qvel_adrs].copy()

        # 简单的PD控制器
        Kp = np.array([10.0, 10.0, 5.0])
        Kd = np.array([1.0, 1.0, 0.5])

        # 计算误差
        error = self.control_cmd - current_vel

        # 计算控制力
        control = Kp * error + Kd * self.control_cmd

        # 设置控制信号
        self.data.ctrl[14] = control[0]  # claw_free_1 (x)
        self.data.ctrl[15] = control[1]  # claw_free_2 (y)
        self.data.ctrl[16] = control[2]  # claw_free_3 (yaw)

    def publish_joint_states(self):
        """发布关节状态"""
        # 创建JointState消息
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = self.joint_names

        # 获取位置和速度
        positions = self.data.qpos[self.qpos_adrs].copy()
        velocities = self.data.qvel[self.qvel_adrs].copy()

        # 添加到消息
        msg.position = positions.tolist()
        msg.velocity = velocities.tolist()

        # 发布
        self.joint_state_pub.publish(msg)

    def publish_odometry(self):
        """发布里程计信息"""
        # 创建Odometry消息
        msg = Odometry()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "odom"
        msg.child_frame_id = "base_link"

        # 获取位置和方向
        x, y, yaw = self.data.qpos[self.qpos_adrs].copy()

        # 设置位置
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.position.z = 0.0

        # 设置方向 (四元数)
        quat = tf.transformations.quaternion_from_euler(0, 0, yaw)
        msg.pose.pose.orientation.x = quat[0]
        msg.pose.pose.orientation.y = quat[1]
        msg.pose.pose.orientation.z = quat[2]
        msg.pose.pose.orientation.w = quat[3]

        # 设置速度
        vx, vy, vyaw = self.data.qvel[self.qvel_adrs].copy()
        msg.twist.twist.linear.x = vx
        msg.twist.twist.linear.y = vy
        msg.twist.twist.angular.z = vyaw

        # 发布
        self.odom_pub.publish(msg)

    def sim_loop(self, event):
        """仿真主循环"""
        # 应用控制
        self.apply_control()

        # 步进仿真
        mujoco.mj_step(self.model, self.data)

        # 发布状态
        self.publish_joint_states()
        self.publish_odometry()

if __name__ == '__main__':
    try:
        node = MujocoSimNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
