# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.spatial.transform import Rotation as R
# import mujoco
# import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import mujoco
import mujoco.viewer
import csv
import time

#? 这个代码当时想要通过直接控制轮子力来实现麦克纳姆轮小车的全向控制。但是效果很差
#? 这里使用的是scence.xml文件，但是这里面的tongbot文件，已经不是当时调试这个代码时的tongbot文件了

# 车辆参数配置
WHEEL_RADIUS = 0.064       # 轮子半径 (需与XML一致)
LX = 0.57                 # 前后轮轴距 (需与XML中轮位置匹配)
LY = 0.4208               # 左右轮距 (需与XML中轮位置匹配)
CONTROL_DT = 0.01         # 控制周期 (需与仿真步长一致)

# 控制器参数
VELOCITY_GAIN = 300.0      # 速度到力的增益系数
MAX_TORQUE = 200.0        # 最大扭矩 (需与XML中执行器范围匹配)

# def load_trajectory(filename):
#     """加载轨迹CSV文件，返回时间戳和位姿"""
#     with open(filename, 'r') as f:
#         reader = csv.reader(f)
#         headers = next(reader)
#         data = np.array([list(map(float, row)) for row in reader])

#     time = data[:, 0]
#     x = data[:, 1]
#     y = data[:, 2]
#     yaw = data[:, 3]
#     return time, x, y, yaw
def load_trajectory(filename):
    """
    加载期望轨迹 CSV：
        - 每行三列：x, y, yaw
        - 无表头、无时间列
    返回：
        - time: np.ndarray, shape (n,), [0, dt, 2dt, ...]
        - x, y, yaw: np.ndarray, shape (n,)
    """
    # 读三列数据
    data = np.loadtxt(filename, delimiter=',')
    x = data[:, 0]
    y = data[:, 1]
    yaw = data[:, 2]

    # 生成时间向量：0, CONTROL_DT, 2*CONTROL_DT, ...
    n = len(x)
    time = np.arange(n) * CONTROL_DT

    return time, x, y, yaw


def calculate_velocities(time, x, y, yaw):
    """计算期望速度（改进的安全差分法）"""
    n = len(time)
    vx = np.zeros(n)
    vy = np.zeros(n)
    omega = np.zeros(n)

    # 内部点使用中心差分
    for i in range(1, n-1):
        dt = time[i+1] - time[i-1]
        vx[i] = (x[i+1] - x[i-1]) / dt
        vy[i] = (y[i+1] - y[i-1]) / dt
        omega[i] = (yaw[i+1] - yaw[i-1]) / dt

    # 边界点使用前向/后向差分
    if n > 1:
        # 第一个点
        dt = time[1] - time[0]
        vx[0] = (x[1] - x[0]) / dt
        vy[0] = (y[1] - y[0]) / dt
        omega[0] = (yaw[1] - yaw[0]) / dt

        # 最后一个点
        dt = time[-1] - time[-2]
        vx[-1] = (x[-1] - x[-2]) / dt
        vy[-1] = (y[-1] - y[-2]) / dt
        omega[-1] = (yaw[-1] - yaw[-2]) / dt

    return vx, vy, omega

def inverse_kinematics(vx, vy, omega):
    """改进的运动学逆解算（考虑轮子布局）"""
    # 运动学系数矩阵 (根据麦克纳姆轮布局)
    mat = np.array([
        [1, -1, -(LX + LY)/2],  # 左前轮
        [1, 1, (LX + LY)/2],     # 右前轮
        [1, 1, -(LX + LY)/2],    # 左后轮
        [1, -1, (LX + LY)/2]     # 右后轮
    ])

    # 计算轮速
    wheel_speeds = (mat @ np.array([vx, vy, omega])) / WHEEL_RADIUS
    return wheel_speeds

class WheelForceController:
    """改进的轮力控制器（非PID方法）"""
    def __init__(self, velocity_gain, max_torque):
        self.velocity_gain = velocity_gain
        self.max_torque = max_torque
        self.last_wheel_speeds = np.zeros(4)

    def compute_forces(self, desired_speeds, current_speeds, dt):
        """计算轮力（基于速度误差的力控制）"""
        # 速度误差
        speed_error = desired_speeds - current_speeds

        # # 计算基本力
        forces = self.velocity_gain * speed_error

        # # 加入动态阻尼项
        # speed_derivative = (current_speeds - self.last_wheel_speeds) / dt
        # forces -= 0.5 * speed_derivative  # 阻尼系数

        # # 限幅
        # forces = np.clip(forces, -self.max_torque, self.max_torque)
        forces = desired_speeds

        self.last_wheel_speeds = current_speeds.copy()
        return forces

def run_simulation(xml_path, traj_file):
    # 加载模型
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # 加载轨迹
    time_stamps, x_des, y_des, yaw_des = load_trajectory(traj_file)
    vx_des, vy_des, omega_des = calculate_velocities(time_stamps, x_des, y_des, yaw_des)

    # ====== 设置初始位姿 ======
    free_joint_name = 'D_J_B'  # 替换为你的free joint名称
    free_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, free_joint_name)
    qpos_addr = model.jnt_qposadr[free_joint_id]

    xy_noise_std = 0.01
    yaw_noise_std = 0.01
    x0 = x_des[0] + np.random.normal(0, xy_noise_std)
    y0 = y_des[0] + np.random.normal(0, xy_noise_std)
    yaw0 = yaw_des[0] + np.random.normal(0, yaw_noise_std)
    z0 = 0.05  # 适当调整

    quat = R.from_euler('z', yaw0).as_quat()
    data.qpos[qpos_addr + 0] = x0
    data.qpos[qpos_addr + 1] = y0
    data.qpos[qpos_addr + 2] = z0
    data.qpos[qpos_addr + 3] = quat[3]
    data.qpos[qpos_addr + 4] = quat[0]
    data.qpos[qpos_addr + 5] = quat[1]
    data.qpos[qpos_addr + 6] = quat[2]

    print("=====================================================================")

    # 初始化控制器
    controller = WheelForceController(VELOCITY_GAIN, MAX_TORQUE)

    # 数据记录
    history = {
        'time': [],
        'x_des': [], 'y_des': [], 'yaw_des': [],
        'x_real': [], 'y_real': [], 'yaw_real': [],
        'vx_des': [], 'vy_des': [], 'omega_des': [],
        'vx_real': [], 'vy_real': [], 'omega_real': [],
        'wheel_forces': []
    }

    #     # 数据记录
    # history = {
    #     'time': [], 'x_des': [], 'y_des': [], 'yaw_des': [],
    #     'x_real': [], 'y_real': [], 'yaw_real': [],
    #     'vx_des': [], 'vy_des': [], 'omega_des': [],
    #     'vx_real': [], 'vy_real': [], 'omega_real': []
    # }

    # 创建可视化窗口
    with mujoco.viewer.launch_passive(model, data) as viewer:
        for i in range(len(time_stamps)):
            # 获取期望状态
            idx = min(i, len(time_stamps)-1)

            # 计算期望轮速
            w_des = inverse_kinematics(vx_des[idx], vy_des[idx], omega_des[idx])

            # 获取实际轮速（假设传感器索引5-8）
            w_real = data.sensordata[5:9] if model.nsensordata >= 9 else np.zeros(4)

            # 计算控制力
            torque = controller.compute_forces(w_des, w_real, CONTROL_DT)
            data.ctrl[:4] = torque

            # 获取真实状态
            pos = data.qpos[qpos_addr:qpos_addr+3]
            vel = data.qvel[model.jnt_dofadr[free_joint_id]:model.jnt_dofadr[free_joint_id]+3]
            quat = data.qpos[qpos_addr+3:qpos_addr+7]
            # yaw = 2 * np.arctan2(quat[2], quat[3])  # 四元数转yaw
            r = R.from_quat([quat[1], quat[2], quat[3], quat[0]])
            yaw = r.as_euler('zyx')[0]
            yaw = np.clip(yaw, -1.57, 1.57)

            # 记录数据
            history['time'].append(i * CONTROL_DT)
            history['x_des'].append(x_des[idx])
            history['y_des'].append(y_des[idx])
            history['yaw_des'].append(yaw_des[idx])
            history['x_real'].append(pos[0])
            history['y_real'].append(pos[1])
            history['yaw_real'].append(yaw)
            history['vx_des'].append(vx_des[idx])
            history['vy_des'].append(vy_des[idx])
            history['omega_des'].append(omega_des[idx])
            history['vx_real'].append(vel[0])
            history['vy_real'].append(vel[1])
            history['omega_real'].append(vel[2])
            history['wheel_forces'].append(torque.copy())

            # 步进仿真
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(CONTROL_DT * 0.5)  # 降速以便观察

    # # 仿真循环
    # current_step = 0
    # sim_time = 0.0

    # # 仿真循环前，先步进一次
    # mujoco.mj_step(model, data)

    # while current_step < len(time_stamps):
    #     # 获取当前期望状态
    #     idx = min(current_step, len(time_stamps)-1)

    #     # 计算期望轮速
    #     desired_wheel_speeds = inverse_kinematics(
    #         vx_des[idx], vy_des[idx], omega_des[idx]
    #     )

    #     # 获取实际轮速 (从传感器)
    #     actual_wheel_speeds = data.sensordata[5:9]  # 需确认传感器索引

    #     # 计算轮力
    #     wheel_forces = controller.compute_forces(
    #         desired_wheel_speeds, actual_wheel_speeds, CONTROL_DT
    #     )

    #     # 应用控制力
    #     data.ctrl[:4] = wheel_forces

    #     # 获取真实状态
    #     base_pos = data.sensor('base_pos').data
    #     base_quat = data.sensor('base_quat').data
    #     base_linvel = data.sensor('base_linvel').data
    #     base_angvel = data.sensor('base_angvel').data

    #     # 转换四元数为偏航角
    #     yaw_real = R.from_quat([base_quat[1], base_quat[2], base_quat[3], base_quat[0]]).as_euler('zyx')[0]

    #     # 记录数据
    #     history['time'].append(sim_time)
    #     history['x_des'].append(x_des[idx])
    #     history['y_des'].append(y_des[idx])
    #     history['yaw_des'].append(yaw_des[idx])
    #     history['x_real'].append(base_pos[0])
    #     history['y_real'].append(base_pos[1])
    #     history['yaw_real'].append(yaw_real)
    #     history['vx_des'].append(vx_des[idx])
    #     history['vy_des'].append(vy_des[idx])
    #     history['omega_des'].append(omega_des[idx])
    #     history['vx_real'].append(base_linvel[0])
    #     history['vy_real'].append(base_linvel[1])
    #     history['omega_real'].append(base_angvel[2])
    #     history['wheel_forces'].append(wheel_forces.copy())

    #     # 步进仿真
    #     mujoco.mj_step(model, data)
    #     sim_time += CONTROL_DT
    #     current_step += 1

    return history

def plot_results(history):
    """可视化结果"""
    plt.figure(figsize=(15, 10))

    # 位置跟踪
    plt.subplot(3, 1, 1)
    plt.plot(history['time'], history['x_des'], 'r-', label='Desired')
    plt.plot(history['time'], history['x_real'], 'b--', label='Actual')
    plt.ylabel('X Position (m)')
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(history['time'], history['y_des'], 'r-')
    plt.plot(history['time'], history['y_real'], 'b--')
    plt.ylabel('Y Position (m)')

    plt.subplot(3, 1, 3)
    plt.plot(history['time'], history['yaw_des'], 'r-')
    plt.plot(history['time'], history['yaw_real'], 'b--')
    plt.ylabel('Yaw Angle (rad)')
    plt.xlabel('Time (s)')

    # 速度跟踪
    plt.figure(figsize=(15, 10))
    plt.subplot(3, 1, 1)
    plt.plot(history['time'], history['vx_des'], 'r-')
    plt.plot(history['time'], history['vx_real'], 'b--')
    plt.ylabel('Vx (m/s)')

    plt.subplot(3, 1, 2)
    plt.plot(history['time'], history['vy_des'], 'r-')
    plt.plot(history['time'], history['vy_real'], 'b--')
    plt.ylabel('Vy (m/s)')

    plt.subplot(3, 1, 3)
    plt.plot(history['time'], history['omega_des'], 'r-')
    plt.plot(history['time'], history['omega_real'], 'b--')
    plt.ylabel('Yaw Rate (rad/s)')
    plt.xlabel('Time (s)')

    # 轨迹对比
    plt.figure()
    plt.plot(history['x_des'], history['y_des'], 'r-', label='Desired Path')
    plt.plot(history['x_real'], history['y_real'], 'b--', label='Actual Path')
    plt.axis('equal')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.legend()
    plt.title('Trajectory Tracking Performance')

    # 控制力输出
    plt.figure(figsize=(12, 8))
    wheel_forces = np.array(history['wheel_forces'])
    labels = ['FL', 'FR', 'RL', 'RR']
    for i in range(4):
        plt.subplot(2, 2, i+1)
        plt.plot(history['time'], wheel_forces[:, i])
        plt.ylabel(f'{labels[i]} Force (N)')
        plt.xlabel('Time (s)')

    plt.tight_layout()
    plt.show()

# 主程序
if __name__ == "__main__":
    xml_path = "scence.xml"  # 替换为实际路径
    traj_file = "test.csv"  # 替换为实际路径

    # 运行仿真
    history = run_simulation(xml_path, traj_file)

    # 可视化结果
    plot_results(history)

    # 可选：保存结果到CSV
    with open('simulation_results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['time', 'x_des', 'y_des', 'yaw_des',
                        'x_real', 'y_real', 'yaw_real',
                        'vx_des', 'vy_des', 'omega_des',
                        'vx_real', 'vy_real', 'omega_real'])
        for i in range(len(history['time'])):
            writer.writerow([
                history['time'][i],
                history['x_des'][i], history['y_des'][i], history['yaw_des'][i],
                history['x_real'][i], history['y_real'][i], history['yaw_real'][i],
                history['vx_des'][i], history['vy_des'][i], history['omega_des'][i],
                history['vx_real'][i], history['vy_real'][i], history['omega_real'][i]
            ])