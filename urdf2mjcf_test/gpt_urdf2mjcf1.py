import mujoco
# 加载 URDF 模型（顶层元素应为 <robot>）
model = mujoco.MjModel.from_xml_path("closet.urdf")
# 将解析并编译后的模型保存为 MJCF XML
mujoco.mj_saveLastXML("hingecabinet.xml", model)

# ValueError: Error: Error opening file 'base_link.STL': No such file or directory
# 不可行