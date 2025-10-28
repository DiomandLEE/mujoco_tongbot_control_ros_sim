import numpy as np
import matplotlib.pyplot as plt
import mujoco
import time
import mujoco.viewer
import rospy
from geometry_msgs.msg import PoseStamped, Twist
from tf.transformations import euler_from_quaternion

#? 这个代码是写了一个ROS节点，但是只是订阅了期望的pose和Velocity，没有发布什么消息。这里的发布是指发布dingo的状态消息

# 角度差计算函数（处理角度环绕）
def angle_diff(a, b):
    diff = a - b
    while diff > np.pi:
        diff -= 2 * np.pi
    while diff < -np.pi:
        diff += 2 * np.pi
    return diff

class DingoController:
    def __init__(self):
        # ROS初始化
        rospy.init_node('dingo_mujoco_controller', anonymous=True)
        self.desired_pos = np.zeros(3)  # [x, y, yaw]
        self.desired_vel = np.zeros(3)  # [vx, vy, vyaw]
        self.sub_pose = rospy.Subscriber("dingo_desired_pose", PoseStamped, self.pose_callback)
        self.sub_vel = rospy.Subscriber("dingo_desired_vel", Twist, self.vel_callback)

        # 参数设置
        self.dt = 0.01  # 控制周期 (10ms)
        # self.Kp = np.array([10.0, 10.0, 10.0])  # PID比例增益 (x, y, yaw)
        # self.Ki = np.array([0.1, 0.1, 0.1])    # 积分增益
        # self.Kd = np.array([5.0, 5.0, 5.0])     # 微分增益
        self.Kp = np.array([0, 0, 0])  # PID比例增益 (x, y, yaw)
        self.Ki = np.array([0, 0, 0])    # 积分增益
        self.Kd = np.array([0, 0, 0])     # 微分增益

        # 加载模型
        self.model = mujoco.MjModel.from_xml_path('scence.xml')
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = self.dt

        # 获取关节ID
        joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
        joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        self.qpos_adrs = [self.model.jnt_qposadr[jid] for jid in joint_ids]
        self.qvel_adrs = [self.model.jnt_dofadr[jid] for jid in joint_ids]

        # 初始化记录器
        self.times = []
        self.actual_positions = []
        self.desired_positions = []
        self.desired_velocities = []
        self.position_errors = []
        self.control_signals = []

        # 初始化状态
        self.integral_error = np.zeros(3)
        self.prev_error = np.zeros(3)
        self.prev_time = time.time()
        self.start_time = time.time()
        self.has_data = False  # 标记是否收到过数据

    def pose_callback(self, msg):
        # 提取位置和yaw角（从四元数）
        q = msg.pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        self.desired_pos = np.array([msg.pose.position.x, msg.pose.position.y, yaw])
        self.has_data = True

    def vel_callback(self, msg):
        # 更新速度命令 [vx, vy, vyaw]
        self.desired_vel = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        self.has_data = True

    def run(self):
        try:
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                viewer.cam.distance = 5.0
                viewer.cam.azimuth = 180
                viewer.cam.elevation = -20

                print("Waiting for commands on 'dingo_desired_pose' and 'dingo_desired_vel' topics...")
                print("Press Ctrl+C to exit and plot results")

                # 初始位置设为当前模型位置
                current_pos = self.data.qpos[self.qpos_adrs]

                while viewer.is_running() and not rospy.is_shutdown():
                    # 等待直到收到数据
                    if not self.has_data:
                        time.sleep(0.01)
                        continue

                    # 获取当前状态
                    current_pos = self.data.qpos[self.qpos_adrs]
                    current_vel = self.data.qvel[self.qvel_adrs]

                    # 计算误差（处理角度环绕）
                    error = self.desired_pos - current_pos
                    error[2] = angle_diff(self.desired_pos[2], current_pos[2])

                    # PID控制（带前馈）
                    self.integral_error += error * self.dt
                    derivative = (error - self.prev_error) / self.dt
                    control = self.Kp * error + self.Ki * self.integral_error + self.Kd * derivative + self.desired_vel
                    self.prev_error = error.copy()

                    # 设置控制信号
                    self.data.ctrl[14] = control[0]  # x
                    self.data.ctrl[15] = control[1]  # y
                    self.data.ctrl[16] = control[2]  # yaw

                    # 记录数据
                    t = time.time() - self.start_time
                    self.times.append(t)
                    self.actual_positions.append(current_pos.copy())
                    self.desired_positions.append(self.desired_pos.copy())
                    self.desired_velocities.append(self.desired_vel.copy())
                    self.position_errors.append(error.copy())
                    self.control_signals.append(control.copy())

                    # 步进仿真
                    mujoco.mj_step(self.model, self.data)
                    viewer.sync()

                    # 控制循环频率
                    elapsed = time.time() - self.prev_time
                    sleep_time = max(0, self.dt - elapsed)
                    time.sleep(sleep_time)
                    self.prev_time = time.time()

        except KeyboardInterrupt:
            print("Simulation interrupted by user")

        finally:
            self.plot_results()

    def plot_results(self):
        if not self.times:
            print("No data collected")
            return

        # 转换数据
        times = np.array(self.times)
        actual_positions = np.array(self.actual_positions)
        desired_positions = np.array(self.desired_positions)
        desired_velocities = np.array(self.desired_velocities)
        position_errors = np.array(self.position_errors)
        control_signals = np.array(self.control_signals)

        # 单位转换因子
        m_to_cm = 100  # 米转厘米
        rad_to_deg = 180 / np.pi  # 弧度转角度

        # 创建图表
        fig, axs = plt.subplots(3, 3, figsize=(15, 12))
        labels = ['X', 'Y', 'Yaw']
        pos_units = ['cm', 'cm', 'deg']
        vel_units = ['cm/s', 'cm/s', 'deg/s']
        error_units = ['cm', 'cm', 'deg']

        for i in range(3):
            # 位置跟踪
            axs[0, i].plot(times, desired_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'r-', label='Desired')
            axs[0, i].plot(times, actual_positions[:, i] * (m_to_cm if i < 2 else rad_to_deg),
                          'b-', label='Actual')
            axs[0, i].set_title(f'{labels[i]} Position Tracking')
            axs[0, i].set_xlabel('Time (s)')
            axs[0, i].set_ylabel(f'{labels[i]} ({pos_units[i]})')
            axs[0, i].legend()
            axs[0, i].grid(True)

            # 位置误差
            error = position_errors[:, i] * (m_to_cm if i < 2 else rad_to_deg)
            axs[1, i].plot(times, error, 'g-')
            axs[1, i].set_title(f'{labels[i]} Position Error')
            axs[1, i].set_xlabel('Time (s)')
            axs[1, i].set_ylabel(f'Error ({error_units[i]})')
            axs[1, i].grid(True)

            # 控制信号
            axs[2, i].plot(times, control_signals[:, i], 'm-')
            axs[2, i].set_title(f'{labels[i]} Control Signal')
            axs[2, i].set_xlabel('Time (s)')
            axs[2, i].set_ylabel('Control Output')
            axs[2, i].grid(True)

        plt.tight_layout()
        plt.savefig('ros_control_results.png')
        plt.show()

if __name__ == "__main__":
    controller = DingoController()
    controller.run()