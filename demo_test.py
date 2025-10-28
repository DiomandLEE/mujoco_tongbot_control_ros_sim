import os
import mujoco
import mujoco.viewer
import time

# 获取 XML 文件所在目录
# xml_path = "/home/diamondlee/MuJoCo_ws/test_git_ur5_ridgeback/mujoco-ur5-model/experiment/tongbot_hingecabinet_scene.xml"
# xml_path = "/home/diamondlee/MuJoCo_ws/test_git_ur5_ridgeback/mujoco-ur5-model/gen3.xml"
# xml_path ="/home/diamondlee/MuJoCo_ws/test_git_ur5_ridgeback/mujoco-ur5-model/tongbot/tongbot7.xml"
xml_path = "/home/diamondlee/MuJoCo_ws/test_git_ur5_ridgeback/mujoco-ur5-model/gen3.xml"
model_dir = os.path.dirname(xml_path)

# 切换工作目录到模型目录，确保相对路径正确解析
os.chdir(model_dir)

# 加载模型并创建仿真
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

# 启动 Viewer
with mujoco.viewer.launch_passive(model, data) as v:
    while v.is_running():
        # mujoco.mj_step(model, data)
        time_start = time.time()

        # with v.lock():
        #     # 将全部 geom 设为透明（或按 name/索引筛选）
        #     model.geom_rgba[:, 3] = 0.0   # 整体透明 —— 小心：会隐藏所有 geom
        v.sync(state_only=True)
        time_end = time.time()
        print("Time taken for one step:", (time_end - time_start) * 1000, "ms")
