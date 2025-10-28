# 测试从urdf转换到mjcf的代码
最后发现这两个文件都不行

还得是在urdf文件中添加使用：

'''bash
 <mujoco>
   <compiler
     meshdir="../meshes/"
     balanceinertia="true"
     discardvisual="false" />
 </mujoco>
 ​​属性详解​​：
 ​​meshdir​​指定网格文件（STL/OBJ）的根目录路径，路径需​​相对于生成的MJCF文件位置​​。例如，../meshes/表示MJCF文件的上一级目录中的meshes文件夹。MuJoCo会自动递归搜索子目录。
 ​​balanceinertia="true"​​自动校正刚体的惯性参数（如惯性张量），确保物理合理性。避免因URDF中惯性定义不准确导致的模型抖动或飘浮问题。
 ​​discardvisual="false"​​保留视觉几何体（用于渲染的复杂网格）。若设为true，MuJoCo会将视觉网格简化为基本几何体（如立方体、球体），严重影响可视化效果。

 compile my_robot.urdf my_robot.xml 终端命令
'''