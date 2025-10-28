#!/usr/bin/env python3
'''
这个代码是在OCS2+QP-filter之前，使用moveit重新时间参数化为0.005s的轨迹，作为期望input，然后发布到/optimal_control/qp_filter_command话题上

测试test_ros_sim2.py,最终是用来测试ros_sim_final.py的效果
这个在发布Float64MultiArray消息的时候，是在代替OCS2模块发布的最优控制的指令。
'''
import rospy
import numpy as np
import csv
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import os

def read_csv_file(csv_file):
    positions = []
    with open(csv_file, 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            try:
                vals = [float(val) for val in row]
                if len(vals) >= 10:
                    positions.append(vals)
            except ValueError:
                continue
    return positions

def calc_vel_acc(positions, dt):
    n = len(positions)
    velocities = []
    accelerations = []
    for i in range(n):
        if i == 0:
            v = [(positions[1][j] - positions[0][j]) / dt for j in range(len(positions[0]))]
        elif i == n-1:
            v = [(positions[-1][j] - positions[-2][j]) / dt for j in range(len(positions[0]))]
        else:
            v = [(positions[i+1][j] - positions[i-1][j]) / (2*dt) for j in range(len(positions[0]))]
        velocities.append(v)
    for i in range(n):
        if i == 0:
            a = [(velocities[1][j] - velocities[0][j]) / dt for j in range(len(velocities[0]))]
        elif i == n-1:
            a = [(velocities[-1][j] - velocities[-2][j]) / dt for j in range(len(velocities[0]))]
        else:
            a = [(velocities[i+1][j] - velocities[i-1][j]) / (2*dt) for j in range(len(velocities[0]))]
        accelerations.append(a)
    return velocities, accelerations

def main():
    rospy.init_node('trajectory_publisher', anonymous=True)
    csv_file = rospy.get_param('~csv_file', 'tongbot_place_99theta03_retimed_0005med.csv')
    publish_rate = rospy.get_param('~publish_rate', 200.0)
    loop = rospy.get_param('~loop', False)
    if not os.path.isabs(csv_file):
        package_path = os.path.dirname(os.path.abspath(__file__))
        csv_file = os.path.join(package_path, csv_file)
    rospy.loginfo(f"读取轨迹文件: {csv_file}")
    positions = read_csv_file(csv_file)
    if not positions:
        rospy.logerr(f"CSV文件不包含有效数据: {csv_file}")
        return

    # 障碍物初始位置与速度（用于 CSV 不包含障碍物时合成）
    initial_obstacle_pos = [-0.2, -0.2]
    obstacle_vel = [0.0, 0.1]

    dt = 1.0 / publish_rate
    velocities, accelerations = calc_vel_acc(positions, dt)
    # pub = rospy.Publisher('/optimal_control/desired_joint_states', JointState, queue_size=1) # 最早的发布，版本
    pub_qp = rospy.Publisher('/optimal_control/qp_filter_command', JointState, queue_size=1) # 用来代替qp-filter节点，测试mujoco节点的功能是否正确
    pub_oc = rospy.Publisher('/mpc_optimal_control', Float64MultiArray, queue_size=1) # 用来代替ocs2节点，测试qp-filter节点的功能是否正确
    rate = rospy.Rate(publish_rate)
    idx = 0
    # idx = 1839 # 这是测试碰撞更厉害的一个config
    # idx = len(positions)-2  # 测试单帧的时候使用的，和L95一起使用，不用的时候一起注释掉
    n = len(positions)
    rospy.loginfo(f"轨迹数据准备完毕，共 {n} 个点")
    while not rospy.is_shutdown():
        if idx < n:
            msg = JointState()
            msg.header.stamp = rospy.Time.now()
            msg.name = ['base_x', 'base_y', 'base_yaw',
                        'joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6', 'joint_7',
                        'articulated_joint1',
                        'obstacle_x', 'obstacle_y']
            pos = list(positions[idx][:10])
            vel = list(velocities[idx][:10])
            acc = list(accelerations[idx][:10])
            # new add start
            articulated_joint1_pos = 0.0  # 固定不动
            articulated_joint1_vel = 0.0
            pos.append(articulated_joint1_pos)
            vel.append(articulated_joint1_vel)
            acc.append(0.0)
            # new add end
            # obs_pos = initial_obstacle_pos # 测试单帧的时候使用。
            obs_pos = [initial_obstacle_pos[i] + obstacle_vel[i] * (idx * dt) for i in range(2)]
            obs_vel = list(obstacle_vel)
            obs_acc = [0.0, 0.0]
            msg.position = pos + obs_pos
            msg.velocity = vel + obs_vel
            # msg.velocity = [0.0] * 10 + obs_vel  # 用来测试速度对误差的影响
            msg.effort = acc + obs_acc
            # pub_qp.publish(msg)

            # 创建Float64MultiArray消息
            msg_oc = Float64MultiArray()
            pos_data = pos + obs_pos
            vel_data = vel + obs_vel
            msg_oc.data = pos_data + vel_data
            pub_oc.publish(msg_oc)

            rospy.logdebug(f"发布轨迹点 {idx+1}/{n}")
            idx += 1
            # idx += 0  # 测试单帧的时候使用的，和L95一起使用，不用的时候一起注释掉
            if idx >= n and loop:
                rospy.loginfo("轨迹播放完成，重新开始")
                idx = 0
        else:
            rospy.loginfo("轨迹播放完成")
            if not loop:
                break
        rate.sleep()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass