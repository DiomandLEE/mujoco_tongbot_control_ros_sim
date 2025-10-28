# 用来测试tongbot模型在mujoco中的仿真效果

1. joint&joint1使用的是位置或者速度控制来控制tongbot的kinova机械臂，得到结果就是控制的跟踪精度很差

2. 单独尝试使用kinova gen3进行离空仿真，计算是mujoco内部自己的，发现可以很好的跟踪。

3. 于是尝试在接到tongbot上进行使用，但是却一直效果不好，最后发现是pd参数给小了，得2000.储存结果在pid_test_results文件夹中。

joint2的保存图像的代码在L610~L613.

测试的结果文件在pid_test_results文件夹中。

每一个的简单说明都在文件的开头。