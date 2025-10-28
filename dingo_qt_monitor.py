'''
    实时监控Dingo机器人轨迹跟,并实时画出plot的PyQt5应用程序，但是有点问题，行不通
'''

import sys
import numpy as np
import mujoco
import time
import csv
import threading
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QPushButton
from PyQt5.QtCore import QTimer, pyqtSignal, QObject
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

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
                x = float(row[0])
                y = float(row[1])
                yaw = float(row[2])
                positions.append([x, y, yaw])
    return np.array(positions)

# 计算期望速度（使用中心差分）
def compute_velocities(positions, dt):
    n = len(positions)
    velocities = np.zeros((n, 3))

    if n > 1:
        # 第一个点（前向差分）
        velocities[0] = (positions[1] - positions[0]) / dt
        # 中间点（中心差分）
        for i in range(1, n-1):
            velocities[i] = (positions[i+1] - positions[i-1]) / (2 * dt)
        # 最后一个点（后向差分）
        velocities[-1] = (positions[-1] - positions[-2]) / dt
    return velocities

class MujocoSimulation(QObject):
    # 定义信号，用于发送数据
    update_signal = pyqtSignal(float, list, list, list)  # time, actual_pos, desired_pos, error
    finished_signal = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        # 参数设置
        self.dt = 0.01  # 控制周期 (10ms)
        self.pause_duration = 2.0  # 初始暂停时间 (秒)
        self.Kp = np.array([10.0, 10.0, 10.0])  # PID比例增益 (x, y, yaw)
        self.Ki = np.array([0.1, 0.1, 0.1])    # 积分增益
        self.Kd = np.array([5.0, 5.0, 5.0])     # 微分增益

        # 加载模型
        self.model = mujoco.MjModel.from_xml_path('scence.xml')
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = self.dt

        # 获取关节ID
        joint_names = ['claw_free_1', 'claw_free_2', 'claw_free_3']
        joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        self.qpos_adrs = [self.model.jnt_qposadr[jid] for jid in joint_ids]
        self.qvel_adrs = [self.model.jnt_dofadr[jid] for jid in joint_ids]

        # 读取轨迹文件
        self.trajectory = read_trajectory_csv('test.csv')
        if len(self.trajectory) == 0:
            print("Error: Trajectory file is empty!")
            return

        # 计算期望速度
        self.desired_velocities = compute_velocities(self.trajectory, self.dt)

        # 初始化误差积分
        self.integral_error = np.zeros(3)
        self.prev_error = np.zeros(3)
        self.sim_time = 0.0
        self.traj_index = 0
        self.running = True

    def run_simulation(self):
        try:
            # 第一阶段：移动到初始位置并暂停
            initial_pos = self.trajectory[0]
            self.data.qpos[self.qpos_adrs] = initial_pos
            self.data.qvel[self.qvel_adrs] = [0, 0, 0]
            mujoco.mj_step(self.model, self.data)

            print(f"Moving to initial position and pausing for {self.pause_duration} seconds...")
            start_time = time.time()
            while time.time() - start_time < self.pause_duration and self.running:
                mujoco.mj_step(self.model, self.data)
                time.sleep(self.dt)
                # 发送初始数据
                current_pos = self.data.qpos[self.qpos_adrs].copy()
                self.update_signal.emit(self.sim_time, current_pos.tolist(), initial_pos.tolist(), [0, 0, 0])
                self.sim_time += self.dt

            # 第二阶段：轨迹跟踪
            print("Starting trajectory tracking...")
            self.sim_time = 0.0
            self.traj_index = 0
            while self.running and self.traj_index < len(self.trajectory):
                # 获取当前状态
                current_pos = self.data.qpos[self.qpos_adrs].copy()
                current_vel = self.data.qvel[self.qvel_adrs].copy()

                # 获取期望状态
                desired_pos = self.trajectory[self.traj_index]
                desired_vel = self.desired_velocities[self.traj_index]

                # 计算误差（处理角度环绕）
                error = desired_pos - current_pos
                error[2] = angle_diff(desired_pos[2], current_pos[2])

                # PID控制（带前馈）
                self.integral_error += error * self.dt
                derivative = (error - self.prev_error) / self.dt
                control = self.Kp * error + self.Ki * self.integral_error + self.Kd * derivative + desired_vel
                self.prev_error = error.copy()

                # 设置控制信号
                self.data.ctrl[14] = control[0]  # claw_free_1 (x)
                self.data.ctrl[15] = control[1]  # claw_free_2 (y)
                self.data.ctrl[16] = control[2]  # claw_free_3 (yaw)

                # 发送数据给界面
                self.update_signal.emit(self.sim_time, current_pos.tolist(), desired_pos.tolist(), error.tolist())

                # 步进仿真
                mujoco.mj_step(self.model, self.data)

                # 更新时间
                self.sim_time += self.dt
                self.traj_index += 1

                # 控制循环频率
                time.sleep(self.dt)

            # 第三阶段：轨迹结束后保持运行
            print("Trajectory completed.")
            while self.running:
                # 保持最后位置
                self.data.ctrl[14:17] = 0
                mujoco.mj_step(self.model, self.data)
                # 发送数据（使用最后的数据）
                current_pos = self.data.qpos[self.qpos_adrs].copy()
                # 期望位置为最后一个点
                desired_pos = self.trajectory[-1]
                error = desired_pos - current_pos
                error[2] = angle_diff(desired_pos[2], current_pos[2])
                self.update_signal.emit(self.sim_time, current_pos.tolist(), desired_pos.tolist(), error.tolist())
                self.sim_time += self.dt
                time.sleep(self.dt)

        except Exception as e:
            print(f"Simulation error: {e}")
        finally:
            self.running = False
            self.finished_signal.emit()

    def stop_simulation(self):
        self.running = False

class RealTimePlotWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Dingo Trajectory Tracking Monitor")
        self.setGeometry(100, 100, 1200, 800)

        # 创建仿真对象
        self.simulation = MujocoSimulation()

        # 初始化绘图
        self.figure = Figure(figsize=(12, 8))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)

        # 创建3x2的子图：位置跟踪和位置误差
        self.ax_pos = self.figure.add_subplot(321)
        self.ax_pos_err = self.figure.add_subplot(322)
        self.ax_vel = self.figure.add_subplot(323)
        self.ax_vel_err = self.figure.add_subplot(324)
        self.ax_control = self.figure.add_subplot(325)
        self.axs = [self.ax_pos, self.ax_pos_err, self.ax_vel, self.ax_vel_err, self.ax_control]

        # 初始化线条
        self.lines_pos = [self.ax_pos.plot([], [], 'r-', label='Desired')[0],
                          self.ax_pos.plot([], [], 'b-', label='Actual')[0]]
        self.lines_pos_err = [self.ax_pos_err.plot([], [], 'g-')[0]]
        self.lines_vel = [self.ax_vel.plot([], [], 'r-', label='Desired')[0],
                          self.ax_vel.plot([], [], 'b-', label='Actual')[0]]
        self.lines_vel_err = [self.ax_vel_err.plot([], [], 'g-')[0]]
        self.lines_control = [self.ax_control.plot([], [], 'm-')[0]]

        # 设置标签
        self.ax_pos.set_title('Position Tracking')
        self.ax_pos.set_xlabel('Time (s)')
        self.ax_pos.set_ylabel('Position')
        self.ax_pos.legend()
        self.ax_pos.grid(True)

        self.ax_pos_err.set_title('Position Error')
        self.ax_pos_err.set_xlabel('Time (s)')
        self.ax_pos_err.set_ylabel('Error')
        self.ax_pos_err.grid(True)

        self.ax_vel.set_title('Velocity Tracking')
        self.ax_vel.set_xlabel('Time (s)')
        self.ax_vel.set_ylabel('Velocity')
        self.ax_vel.legend()
        self.ax_vel.grid(True)

        self.ax_vel_err.set_title('Velocity Error')
        self.ax_vel_err.set_xlabel('Time (s)')
        self.ax_vel_err.set_ylabel('Error')
        self.ax_vel_err.grid(True)

        self.ax_control.set_title('Control Signal')
        self.ax_control.set_xlabel('Time (s)')
        self.ax_control.set_ylabel('Control')
        self.ax_control.grid(True)

        # 初始化数据
        self.times = []
        self.actual_positions = []
        self.desired_positions = []
        self.position_errors = []
        self.actual_velocities = []
        self.desired_velocities = []
        self.velocity_errors = []
        self.control_signals = []

        # 单位转换因子
        self.m_to_cm = 100  # 米转厘米
        self.rad_to_deg = 180 / np.pi  # 弧度转角度

        # 设置布局
        layout = QVBoxLayout()
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        # 添加控制按钮
        self.start_button = QPushButton("Start Simulation")
        self.start_button.clicked.connect(self.start_simulation)
        layout.addWidget(self.start_button)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        # 连接信号
        self.simulation.update_signal.connect(self.update_data)
        self.simulation.finished_signal.connect(self.on_simulation_finished)

    def start_simulation(self):
        self.start_button.setEnabled(False)
        # 重置数据
        self.times = []
        self.actual_positions = []
        self.desired_positions = []
        self.position_errors = []
        self.actual_velocities = []
        self.desired_velocities = []
        self.velocity_errors = []
        self.control_signals = []

        # 启动仿真线程
        self.thread = threading.Thread(target=self.simulation.run_simulation)
        self.thread.daemon = True
        self.simulation.running = True
        self.thread.start()

    def update_data(self, t, actual_pos, desired_pos, error):
        # 记录数据
        self.times.append(t)
        self.actual_positions.append(actual_pos)
        self.desired_positions.append(desired_pos)
        self.position_errors.append(error)

        # 计算速度（简单差分）
        if len(self.times) > 1:
            dt = self.times[-1] - self.times[-2]
            if dt > 0:
                actual_vel = [
                    (self.actual_positions[-1][0] - self.actual_positions[-2][0]) / dt,
                    (self.actual_positions[-1][1] - self.actual_positions[-2][1]) / dt,
                    (self.actual_positions[-1][2] - self.actual_positions[-2][2]) / dt
                ]
                desired_vel = [
                    (self.desired_positions[-1][0] - self.desired_positions[-2][0]) / dt,
                    (self.desired_positions[-1][1] - self.desired_positions[-2][1]) / dt,
                    (self.desired_positions[-1][2] - self.desired_positions[-2][2]) / dt
                ]
                vel_error = [d - a for d, a in zip(desired_vel, actual_vel)]

                self.actual_velocities.append(actual_vel)
                self.desired_velocities.append(desired_vel)
                self.velocity_errors.append(vel_error)

        # 更新绘图
        self.update_plot()

    def update_plot(self):
        if not self.times:
            return

        # 更新位置跟踪图
        x_des = [p[0] * self.m_to_cm for p in self.desired_positions]
        y_des = [p[1] * self.m_to_cm for p in self.desired_positions]
        yaw_des = [p[2] * self.rad_to_deg for p in self.desired_positions]

        x_act = [p[0] * self.m_to_cm for p in self.actual_positions]
        y_act = [p[1] * self.m_to_cm for p in self.actual_positions]
        yaw_act = [p[2] * self.rad_to_deg for p in self.actual_positions]

        self.lines_pos[0].set_data(self.times, x_des)
        self.lines_pos[1].set_data(self.times, x_act)
        self.ax_pos.relim()
        self.ax_pos.autoscale_view()

        # 更新位置误差图
        x_err = [e[0] * self.m_to_cm for e in self.position_errors]
        y_err = [e[1] * self.m_to_cm for e in self.position_errors]
        yaw_err = [e[2] * self.rad_to_deg for e in self.position_errors]

        self.lines_pos_err[0].set_data(self.times, x_err)
        self.ax_pos_err.relim()
        self.ax_pos_err.autoscale_view()

        # 更新速度跟踪图（如果有速度数据）
        if len(self.actual_velocities) > 0:
            vx_des = [v[0] * self.m_to_cm for v in self.desired_velocities]
            vy_des = [v[1] * self.m_to_cm for v in self.desired_velocities]
            vyaw_des = [v[2] * self.rad_to_deg for v in self.desired_velocities]

            vx_act = [v[0] * self.m_to_cm for v in self.actual_velocities]
            vy_act = [v[1] * self.m_to_cm for v in self.actual_velocities]
            vyaw_act = [v[2] * self.rad_to_deg for v in self.actual_velocities]

            self.lines_vel[0].set_data(self.times[:len(vx_des)], vx_des)
            self.lines_vel[1].set_data(self.times[:len(vx_act)], vx_act)
            self.ax_vel.relim()
            self.ax_vel.autoscale_view()

            # 更新速度误差图
            vx_err = [e[0] * self.m_to_cm for e in self.velocity_errors]
            vy_err = [e[1] * self.m_to_cm for e in self.velocity_errors]
            vyaw_err = [e[2] * self.rad_to_deg for e in self.velocity_errors]

            self.lines_vel_err[0].set_data(self.times[:len(vx_err)], vx_err)
            self.ax_vel_err.relim()
            self.ax_vel_err.autoscale_view()

        # 重绘画布
        self.canvas.draw()

    def on_simulation_finished(self):
        self.start_button.setEnabled(True)

    def closeEvent(self, event):
        self.simulation.stop_simulation()
        if hasattr(self, 'thread') and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RealTimePlotWindow()
    window.show()
    sys.exit(app.exec_())