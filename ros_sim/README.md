# 这个文件夹是为了测试最后的mujoco仿真。作为一个仿真真机的桥梁，既接收控制指令，又发送移动机械臂的状态
ros_sim_final.py是最终的仿真程序。

1. 接受控制器的/optimal_control/qp_filter_command', JointState类型的数据，作为控制指令

2. 接受MPC模块的'/mpc_optimal_control', Float64MultiArray类型的数据，作为desired的状态

3. L498:csv_file = rospy.get_param('~csv_file', 'tongbot_place_99theta03_retimed_0005med.csv')用来加载csv文件，指定移动机械臂的初始位置

4. L870:存在约束检查，检查weld约束是否违反过多，来模拟检查夹爪是否夹住了被操作物体

5. L919:是否保存仿真数据，如果保存，则保存到npz文件中，文件夹位于mujoco_ros_sim2_results

test文件夹内是中间测试程序，文件内的开头注释有详细说明，说明这个文件是用来测试什么功能的，以及结果。