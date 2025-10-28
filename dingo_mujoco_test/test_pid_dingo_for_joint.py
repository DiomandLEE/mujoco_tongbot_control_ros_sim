import numpy as np
import mujoco
import glfw
import time
import csv
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

#? 这个和joint1文件一样，都是没能正确地使用Mujoco自带的可视化接口，导致的一些问题。不可用

class MobileManipulatorSim:
    def __init__(self, model_path, trajectory_csv):
        # 初始化MuJoCo模型
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.viewer = None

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

    def run_simulation(self):
        """运行主仿真循环"""
        # 创建可视化窗口
        if not glfw.init():
            return
        self.viewer = glfw.create_window(1200, 900, "Mobile Manipulator Simulation", None, None)
        if not self.viewer:
            glfw.terminate()
            return

        glfw.make_context_current(self.viewer)
        # mujoco.mjv_defaultCamera()
        # mujoco.mjv_defaultPerturb()

        # 初始化可视化场景
        scn = mujoco.MjvScene(self.model, maxgeom=1000)
        cam = mujoco.MjvCamera()
        opt = mujoco.MjvOption()
        pert = mujoco.MjvPerturb()
        mujoco.mjv_defaultCamera(cam)
        mujoco.mjv_defaultOption(opt)
        mujoco.mjv_defaultPerturb(pert)

        # 初始暂停2秒
        start_time = time.time()
        while time.time() - start_time < 2.0:
            # 渲染场景
            viewport = mujoco.MjrRect(0, 0, 0, 0)
            viewport.width, viewport.height = glfw.get_framebuffer_size(self.viewer)
            mujoco.mjv_updateScene(self.model, self.data, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
            con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
            mujoco.mjr_render(viewport, scn, con)
            glfw.swap_buffers(self.viewer)
            glfw.poll_events()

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
                viewport = mujoco.MjrRect(0, 0, 0, 0)
                viewport.width, viewport.height = glfw.get_framebuffer_size(self.viewer)
                mujoco.mjv_updateScene(self.model, self.data, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
                con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
                mujoco.mjr_render(viewport, scn, con)

                glfw.swap_buffers(self.viewer)
                glfw.poll_events()

                # 检查用户中断
                if glfw.get_key(self.viewer, glfw.KEY_ESCAPE) == glfw.PRESS:
                    break

        except KeyboardInterrupt:
            print("Simulation interrupted by user")

        finally:
            # 清理资源
            glfw.terminate()
            self.plot_results()

    def plot_results(self):
        """绘制结果图表"""
        if not self.time_data:
            print("No data to plot")
            return

        # 转换为numpy数组以便处理
        time_array = np.array(self.time_data)
        actual_pos = np.array(self.actual_positions)
        desired_pos = np.array(self.desired_positions)
        actual_vel = np.array(self.actual_velocities)
        desired_vel = np.array(self.desired_velocities)

        # 创建图表
        plt.figure(figsize=(15, 10))

        # 位置比较
        plt.subplot(3, 1, 1)
        plt.plot(time_array, actual_pos[:, 0], 'r-', label='Actual X')
        plt.plot(time_array, desired_pos[:, 0], 'r--', label='Desired X')
        plt.plot(time_array, actual_pos[:, 1], 'g-', label='Actual Y')
        plt.plot(time_array, desired_pos[:, 1], 'g--', label='Desired Y')
        plt.plot(time_array, actual_pos[:, 2], 'b-', label='Actual Yaw')
        plt.plot(time_array, desired_pos[:, 2], 'b--', label='Desired Yaw')
        plt.ylabel('Position')
        plt.title('Position Tracking')
        plt.legend()
        plt.grid(True)

        # 速度比较
        plt.subplot(3, 1, 2)
        plt.plot(time_array, actual_vel[:, 0], 'r-', label='Actual Vx')
        plt.plot(time_array, desired_vel[:, 0], 'r--', label='Desired Vx')
        plt.plot(time_array, actual_vel[:, 1], 'g-', label='Actual Vy')
        plt.plot(time_array, desired_vel[:, 1], 'g--', label='Desired Vy')
        plt.plot(time_array, actual_vel[:, 2], 'b-', label='Actual Vyaw')
        plt.plot(time_array, desired_vel[:, 2], 'b--', label='Desired Vyaw')
        plt.ylabel('Velocity')
        plt.title('Velocity Tracking')
        plt.legend()
        plt.grid(True)

        # 轨迹比较
        plt.subplot(3, 1, 3)
        plt.plot(actual_pos[:, 0], actual_pos[:, 1], 'b-', label='Actual Path')
        plt.plot(desired_pos[:, 0], desired_pos[:, 1], 'r--', label='Desired Path')

        # 添加方向箭头
        arrow_interval = len(time_array) // 10
        for i in range(0, len(time_array), arrow_interval):
            dx = 0.1 * np.cos(actual_pos[i, 2])
            dy = 0.1 * np.sin(actual_pos[i, 2])
            plt.arrow(actual_pos[i, 0], actual_pos[i, 1], dx, dy,
                      head_width=0.05, head_length=0.1, fc='blue', ec='blue')

            dx = 0.1 * np.cos(desired_pos[i, 2])
            dy = 0.1 * np.sin(desired_pos[i, 2])
            plt.arrow(desired_pos[i, 0], desired_pos[i, 1], dx, dy,
                      head_width=0.05, head_length=0.1, fc='red', ec='red')

        plt.xlabel('X Position')
        plt.ylabel('Y Position')
        plt.title('Trajectory Comparison')
        plt.axis('equal')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('trajectory_tracking_results.png')
        plt.show()

if __name__ == "__main__":
    # 配置文件路径
    model_path = "scence.xml"  # 替换为您的模型文件路径
    trajectory_csv = "test.csv"  # 替换为您的轨迹文件路径

    # 创建并运行仿真
    sim = MobileManipulatorSim(model_path, trajectory_csv)
    sim.run_simulation()