from mujoco_py import load_model_from_path, MjSim

# 1) 加载
model = load_model_from_path("/home/diamondlee/MuJoCo_ws/test_git_ur5_ridgeback/mujoco-ur5-model/scence.xml")
sim   = MjSim(model)

# 2) 列出所有 body 名称和 ID
print("All bodies:")
for idx, name in enumerate(model.body_names):
    print(f"  {idx}: {name}")

# 3) 找到你要查询的 body 的 ID
body_name = "left_front_wheel_link"
body_id   = model.body_name2id(body_name)
print(f"\nQuerying body '{body_name}' has id = {body_id}")

# 4) 推进仿真或前向
sim.step()      # 或者 sim.forward() 如果你只想更新 kinematics

# 5) 读取并打印坐标
pos  = sim.data.body_xpos[body_id]
quat = sim.data.body_xquat[body_id]
print(f"Position of '{body_name}' = {pos}")
print(f"Quaternion of '{body_name}' = {quat}")

#! 执行指令：
# LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/home/diamondlee/.mujoco/mujoco210/bin:/usr/lib/nvidia python print_body_pos.py
# 这个代码是用来打印某个body的位姿的