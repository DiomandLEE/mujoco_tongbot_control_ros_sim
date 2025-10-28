mpc_desired_position_track_task = PositionTrackTask(
        dynamic_nv=dynamic_obstacle_nv,
        articulated_nq=articulated_object_nq,
        cost=5e1,  # [cost] / [rad] #! 这里必须带小数点，不然就会被识别为整数，导致后续计算中出现类型不匹配的问题
    )#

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

至此都是用的mpc_q作为Configuration.

但是，之前的是使用：
  qp_filter_cmd_msg.position = np.asarray(update_q).tolist()
  qp_filter_cmd_msg.velocity = np.asarray(velocity).tolist()
由于输入的Configuration是mpc_q，所以这里的velocity可能会比较小，然而在前面测试过，虽然是前馈PID但是依旧是依赖速度的，所以这里会对误差产生影响。

这个数据结果使用的是：
        qp_filter_cmd_msg.position = np.asarray(update_q).tolist()
        qp_filter_cmd_msg.velocity = np.asarray(mpc_qdot).tolist()
        直接使用的是mpc_qdot，没有和qp的结果相加。
        好像用这个的话，误差会更小一些，可能是因为这个结果和原始的控制指令是一样的原因，但是无论怎样，误差比之前的小
