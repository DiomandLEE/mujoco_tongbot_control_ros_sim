end_effector_task = FrameTask(
        "end_effector_link", #todo 需要更改这个的是名称，最好设置为yaml中的参数
        position_cost=1e2,  # [cost] / [m]
        orientation_cost=1e2,  # [cost] / [rad]
        lm_damping=1.0, # 这里的阻尼需要设置小一些，毕竟是主要任务
    )

top_position_frame_task = FrameTask(
        "closet_top_right_door_link",
        lm_damping=5.0,
        position_cost=5e2,  # [cost] / [m]
        orientation_cost=0.0,  # [cost] / [rad]
    )

    # debug
    '''
        之前出现了一个很奇怪的现象，就是增大cost的时候，反而会出现cost根本不起作用的情况，这个使用在求解器中把Dampling设置为0.0，打印的时候发现二次项矩阵H是非正定的，所以提高了lm_damping就好了。
    '''

    down_position_frame_task = FrameTask(
        "closet_bottom_right_door_link",
        lm_damping=5.0,
        position_cost=5e2,  # [cost] / [m]
        orientation_cost=0.0,  # [cost] / [rad]
    )

articulated_object_position_barrier = PositionBarrier(
        "closet_bottom_right_handle",
        indices=[0, 1],  # x, y
        p_min=np.array([0.90395, 0.10939]), # [m]
        p_max=np.array([1.5035, 0.67733]), # [m]   # 在开关的时候都给0.01m的活动空间
        gain=np.array([1e2, 1e2]), # 柜子任务中，z方向可以给一定活动空间
        safe_displacement_gain=0.0,
    )
    # 但是这个只需要限制x和y就可以了，同样给5mm的活动空间

    #! 添加自碰撞CBF
    place_collision_barrier = SelfCollisionBarrierPyB(
        n_collision_pairs=len(tongbot_scene.collision_model.collisionPairs),
        gain=200.0,  # [1/s]
        safe_displacement_gain=0.0,
        d_min=0.08,  # [m]
    )
默认的求解参数，有全零初解，damping为1e-12，障碍物位置是-0.6，-0.6.
发现将position task的权重从8e1降到5e1，误差也会比较低。

本次使用的current_q作为Configuration. 运行的是_ros3.py

使用：
  qp_filter_cmd_msg.position = np.asarray(update_q).tolist()
  qp_filter_cmd_msg.velocity = np.asarray(velocity).tolist()
因为是current_q，所以每次计算都是需要实际执行的速度，所以这里保持这个。

可以看到这里使用这个结果是不抖的，虽然没有和期望的关节位置一样，但是比起上一个，是比较稳地完成了开门任务。
