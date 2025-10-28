#!/usr/bin/env python3
import xml.etree.ElementTree as ET
from urdf_parser_py.urdf import URDF, Mesh, Box, Sphere

'''
# 方法就是在urdf添加<complier>标签
# <mujoco>
#   <compiler
#     meshdir="../meshes/"
#     balanceinertia="true"
#     discardvisual="false" />
# </mujoco>
# ​​属性详解​​：
# ​​meshdir​​指定网格文件（STL/OBJ）的根目录路径，路径需​​相对于生成的MJCF文件位置​​。例如，../meshes/表示MJCF文件的上一级目录中的meshes文件夹。MuJoCo会自动递归搜索子目录。
# ​​balanceinertia="true"​​自动校正刚体的惯性参数（如惯性张量），确保物理合理性。避免因URDF中惯性定义不准确导致的模型抖动或飘浮问题。
# ​​discardvisual="false"​​保留视觉几何体（用于渲染的复杂网格）。若设为true，MuJoCo会将视觉网格简化为基本几何体（如立方体、球体），严重影响可视化效果。

# compile my_robot.urdf my_robot.xml 终端命令
'''

# 1. 读取 URDF
robot = URDF.from_xml_file("closet.urdf")

# 2. 构造 MJCF 根节点
mjcf = ET.Element("mujoco", attrib={
    "model": robot.name,
    "gravity": "0 0 -9.81",
})

# 3. worldbody 下挂所有 link
world = ET.SubElement(mjcf, "worldbody")
for link in robot.links:
    body = ET.SubElement(world, "body", attrib={"name": link.name})
    # 惯量
    if link.inertial:
        inertia = link.inertial.inertia
        diaginertia = f"{inertia.ixx} {inertia.iyy} {inertia.izz}"
        inert = ET.SubElement(body, "inertial", attrib={
            "pos":    " ".join(map(str, link.inertial.origin.xyz)),
            "mass":   str(link.inertial.mass),
            "diaginertia": diaginertia
        })
    # visual & collision → geom
    for col in (link.visuals or []) + (link.collisions or []):
        if isinstance(col.geometry, Mesh):
            geom_type = "mesh"
            mesh_file = col.geometry.filename or ""
            size = ""  # MuJoCo mesh不需要size
        elif isinstance(col.geometry, Box):
            geom_type = "box"
            mesh_file = ""
            size = " ".join(map(str, col.geometry.size))
        elif isinstance(col.geometry, Sphere):
            geom_type = "sphere"
            mesh_file = ""
            size = str(col.geometry.radius)
        else:
            geom_type = "unknown"
            mesh_file = ""
            size = ""
        geom_attrib = {
            "type": geom_type,
            "pos":  " ".join(map(str, col.origin.xyz)),
            "quat": " ".join(map(str, col.origin.rpy)),
        }
        if geom_type == "mesh":
            geom_attrib["mesh"] = mesh_file
        if geom_type == "box":
            geom_attrib["size"] = size
        if geom_type == "sphere":
            geom_attrib["size"] = size
        ET.SubElement(body, "geom", attrib=geom_attrib)

# 4. joints
for joint in robot.joints:
    parent = mjcf.find(f".//body[@name='{joint.parent}']")
    child = parent.find(f".//body[@name='{joint.child}']")
    # 在 parent.body 下再嵌套一层 body(child)，并把 joint 定义写在外层
    j = ET.SubElement(parent, "joint", attrib={
        "name":  joint.name,
        "type":  {"revolute": "hinge", "continuous": "hinge", "fixed": "free"}[joint.type],
        "body1": joint.parent,
        "body2": joint.child,
        "pos":   " ".join(map(str, joint.origin.xyz)),
        "axis":  " ".join(map(str, joint.axis or [0, 0, 1])),
        # 你还可以补充 range="-1.57 1.57"、damping="1"、stiffness="0" 等
    })
    # 将 child body 移动到 parent 里
    if child is not None:
        parent.remove(child)
        j.append(child)

# 5. 写文件
tree = ET.ElementTree(mjcf)
tree.write("hingecabinet.xml", encoding="utf-8", xml_declaration=True)


#! 无效
#! 和另外一个文件一样，是将urdf转换为mjcf的代码，但是都没啥用。

