import mujoco.viewer
import numpy as np
import mujoco
import glfw
import time
import csv
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

#? 这个是一开始的写成了一个类，然后还不是使用mujoco的自带可视化的接口，而是按照deepseek的回答的什么glfw渲染进行可视化
#? 此文件应该是一个不可用的中间文件

class MobileManipulatorSim:
    def __init__(self, model_path, trajectory_csv):
        # 初始化MuJoCo模型
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        mujoco.viewer

        # 轨迹数据
        self.trajectory = self.load_trajectory(trajectory_csv)
        self.traj_index = 0
        self.dt = 0.01  # 控制频率

        # PID参数
        self.kp = np.array([2000.0, 2000.0, 1000.0])  # x, y, yaw
        self.ki = np.array([50.0, 50.0, 20.0])
        self.kd = np.array([500.0, 500.0, 200.0])
        self.integral_error = np.zeros(3)
        self.prev_error = np.zeros(3)

        # 数据记录
        self.time_data = []
        self.actual_positions = []
        self.desired_positions = []
        self.actual_velocities = []
        self.desired_velocities = []

        # 关节索引映射
        self.joint_map = {
            'claw_free_1': 0,  # x轴平移
            'claw_free_2': 1,  # y轴平移
            'claw_free_3': 3   # z轴旋转 (yaw)
        }

        # 执行器索引映射
        self.actuator_map = {
            'claw_free_1': 14,
            'claw_free_2': 15,
            'claw_free_3': 16
        }

        # 可视化相关变量
        self.viewer = None
        self.scn = mujoco.MjvScene(self.model, maxgeom=1000)
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()

        # 初始化机器人到起始位置
        self.initialize_robot()

    def load_trajectory(self, csv_path):
        """加载CSV轨迹文件"""
        trajectory = []
        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 3:
                    trajectory.append([float(row[0]), float(row[1]), float(row[2])])
        return np.array(trajectory)

    def initialize_robot(self):
        """将机器人初始化到轨迹起点"""
        start_pos = self.trajectory[0]

        # 设置位置 (qpos索引: 0=x, 1=y, 3=yaw)
        self.data.qpos[0] = start_pos[0]  # x
        self.data.qpos[1] = start_pos[1]  # y
        self.data.qpos[3] = start_pos[2]  # yaw

        # 重置速度
        self.data.qvel[:] = 0.0

        # 重置控制器状态
        self.integral_error[:] = 0.0
        self.prev_error[:] = 0.0

        # 向前仿真一步应用位置
        mujoco.mj_step(self.model, self.data)

    def compute_control(self, desired_pos, desired_vel):
        """计算PID控制信号"""
        # 当前状态
        actual_pos = np.array([
            self.data.qpos[0],
            self.data.qpos[1],
            self.data.qpos[3]
        ])

        # 计算误差
        error = desired_pos - actual_pos
        self.integral_error += error * self.dt

        # 角度误差归一化 (-pi 到 pi)
        error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi

        # 计算导数
        error_deriv = (error - self.prev_error) / self.dt

        # PID控制
        control_signal = (
            self.kp * error +
            self.ki * self.integral_error +
            self.kd * error_deriv
        )

        # 更新前次误差
        self.prev_error = error

        return control_signal, actual_pos

    def init_visualization(self):
        """初始化可视化窗口"""
        if not glfw.init():
            return False

        # 创建可调整大小的窗口
        self.viewer = glfw.create_window(1200, 900, "Mobile Manipulator Simulation", None, None)
        if not self.viewer:
            glfw.terminate()
            return False

        glfw.make_context_current(self.viewer)
        glfw.swap_interval(1)  # 启用垂直同步

        # 设置相机视角
        mujoco.mjv_defaultCamera(self.cam)
        mujoco.mjv_defaultOption(self.opt)
        mujoco.mjv_defaultPerturb(self.pert)

        # 设置鼠标回调
        glfw.set_cursor_pos_callback(self.viewer, self.mouse_move)
        glfw.set_mouse_button_callback(self.viewer, self.mouse_button)
        glfw.set_scroll_callback(self.viewer, self.mouse_scroll)
        glfw.set_window_size_callback(self.viewer, self.window_resize)

        # 初始化视口
        self.window_resize(self.viewer, 1200, 900)

        return True

    def mouse_move(self, window, xpos, ypos):
        """鼠标移动回调"""
        if not hasattr(self, 'last_x'):
            self.last_x = xpos
            self.last_y = ypos

        dx = xpos - self.last_x
        dy = ypos - self.last_y
        self.last_x = xpos
        self.last_y = ypos

        # 只在鼠标按下时处理
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT):
            mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                                dx/100, dy/100, self.scn, self.cam)
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT):
            mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_MOVE_V,
                                dx/100, dy/100, self.scn, self.cam)

    def mouse_button(self, window, button, act, mods):
        """鼠标按钮回调"""
        self.last_x, self.last_y = glfw.get_cursor_pos(window)

    def mouse_scroll(self, window, xoffset, yoffset):
        """鼠标滚轮回调"""
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                            0, 0.05*yoffset, self.scn, self.cam)

    def window_resize(self, window, width, height):
        """窗口大小调整回调"""
        self.viewport = mujoco.MjrRect(0, 0, width, height)

    def render(self):
        """渲染场景"""
        if not self.viewer:
            return

        # 更新场景
        mujoco.mjv_updateScene(self.model, self.data, self.opt, self.pert,
                             self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        # 渲染
        mujoco.mjr_render(self.viewport, self.scn, con)

        # 交换缓冲区
        glfw.swap_buffers(self.viewer)

        # 处理事件
        glfw.poll_events()

    def run_simulation(self):
        """运行主仿真循环"""
        # 初始化可视化
        if not self.init_visualization():
            print("Failed to initialize visualization")
            return

        # 初始暂停2秒
        start_time = time.time()
        while time.time() - start_time < 2.0:
            self.render()

        # 主仿真循环
        start_time = time.time()
        last_control_time = start_time

        try:
            while not glfw.window_should_close(self.viewer):
                current_time = time.time()
                elapsed = current_time - last_control_time

                # 按固定时间步长执行控制
                if elapsed >= self.dt:
                    # 获取当前期望状态
                    if self.traj_index < len(self.trajectory) - 1:
                        desired_pos = self.trajectory[self.traj_index]
                        next_desired_pos = self.trajectory[self.traj_index + 1]

                        # 计算期望速度
                        desired_vel = (next_desired_pos - desired_pos) / self.dt
                        desired_vel[2] = (desired_vel[2] + np.pi) % (2 * np.pi) - np.pi  # 角度归一化

                        # 计算控制信号
                        control_signal, actual_pos = self.compute_control(desired_pos, desired_vel)

                        # 应用控制信号
                        self.data.ctrl[self.actuator_map['claw_free_1']] = control_signal[0]  # x
                        self.data.ctrl[self.actuator_map['claw_free_2']] = control_signal[1]  # y
                        self.data.ctrl[self.actuator_map['claw_free_3']] = control_signal[2]  # yaw

                        # 记录数据
                        self.time_data.append(current_time - start_time)
                        self.actual_positions.append(actual_pos.copy())
                        self.desired_positions.append(desired_pos.copy())
                        self.actual_velocities.append(self.data.qvel[[0, 1, 3]].copy())
                        self.desired_velocities.append(desired_vel.copy())

                        self.traj_index += 1
                    else:
                        # 轨迹结束，停止机器人
                        self.data.ctrl[self.actuator_map['claw_free_1']] = 0
                        self.data.ctrl[self.actuator_map['claw_free_2']] = 0
                        self.data.ctrl[self.actuator_map['claw_free_3']] = 0

                    last_control_time = current_time

                # 执行仿真步骤
                mujoco.mj_step(self.model, self.data)

                # 渲染场景
                self.render()

                # 检查用户中断
                if glfw.get_key(self.viewer, glfw.KEY_ESCAPE) == glfw.PRESS:
                    break

        except KeyboardInterrupt:
            print("Simulation interrupted by user")

        finally:
            # 清理资源
            glfw.terminate()
            self.plot_separate_dimensions()

    def plot_separate_dimensions(self):
        """为每个维度单独绘制位置和速度跟踪结果"""
        if not self.time_data:
            print("No data to plot")
            return

        # 转换为numpy数组以便处理
        time_array = np.array(self.time_data)
        actual_pos = np.array(self.actual_positions)
        desired_pos = np.array(self.desired_positions)
        actual_vel = np.array(self.actual_velocities)
        desired_vel = np.array(self.desired_velocities)

        # 创建图表 - 每个维度单独的子图
        plt.figure(figsize=(15, 12))

        # X方向
        plt.subplot(3, 2, 1)
        plt.plot(time_array, actual_pos[:, 0], 'r-', label='Actual')
        plt.plot(time_array, desired_pos[:, 0], 'b--', label='Desired')
        plt.ylabel('X Position (m)')
        plt.title('X Position Tracking')
        plt.legend()
        plt.grid(True)

        plt.subplot(3, 2, 2)
        plt.plot(time_array, actual_vel[:, 0], 'r-', label='Actual')
        plt.plot(time_array, desired_vel[:, 0], 'b--', label='Desired')
        plt.ylabel('X Velocity (m/s)')
        plt.title('X Velocity Tracking')
        plt.legend()
        plt.grid(True)

        # Y方向
        plt.subplot(3, 2, 3)
        plt.plot(time_array, actual_pos[:, 1], 'r-', label='Actual')
        plt.plot(time_array, desired_pos[:, 1], 'b--', label='Desired')
        plt.ylabel('Y Position (m)')
        plt.title('Y Position Tracking')
        plt.legend()
        plt.grid(True)

        plt.subplot(3, 2, 4)
        plt.plot(time_array, actual_vel[:, 1], 'r-', label='Actual')
        plt.plot(time_array, desired_vel[:, 1], 'b--', label='Desired')
        plt.ylabel('Y Velocity (m/s)')
        plt.title('Y Velocity Tracking')
        plt.legend()
        plt.grid(True)

        # Yaw方向
        plt.subplot(3, 2, 5)
        plt.plot(time_array, np.degrees(actual_pos[:, 2]), 'r-', label='Actual')
        plt.plot(time_array, np.degrees(desired_pos[:, 2]), 'b--', label='Desired')
        plt.xlabel('Time (s)')
        plt.ylabel('Yaw Angle (deg)')
        plt.title('Yaw Angle Tracking')
        plt.legend()
        plt.grid(True)

        plt.subplot(3, 2, 6)
        plt.plot(time_array, np.degrees(actual_vel[:, 2]), 'r-', label='Actual')
        plt.plot(time_array, np.degrees(desired_vel[:, 2]), 'b--', label='Desired')
        plt.xlabel('Time (s)')
        plt.ylabel('Yaw Rate (deg/s)')
        plt.title('Yaw Rate Tracking')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('tracking_results.png')
        plt.show()

if __name__ == "__main__":
    # 配置文件路径
    model_path = "scence.xml"  # 替换为您的模型文件路径
    trajectory_csv = "test_quick.csv"  # 替换为您的轨迹文件路径

    # 创建并运行仿真
    sim = MobileManipulatorSim(model_path, trajectory_csv)
    sim.run_simulation()