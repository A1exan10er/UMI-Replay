#!/usr/bin/env python3
"""
Pink库轨迹跟踪演示
使用Pink进行差分逆运动学，跟踪给定的轨迹并在MeshCat中可视化
"""

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer
import time
import pink
from pink.tasks import FrameTask, PostureTask
from pink import solve_ik

def load_trajectory(trajectory_file):
    """
    加载轨迹文件
    格式: timestamp x y z qx qy qz qw
    """
    data = np.loadtxt(trajectory_file)
    print(f"加载轨迹数据: {data.shape[0]} 个点")
    
    # 提取时间戳和位姿
    timestamps = data[:, 0]
    positions = data[:, 1:4]  # x, y, z
    quaternions = data[:, 4:8]  # qx, qy, qz, qw
    
    # 标准化四元数
    quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    
    return timestamps, positions, quaternions

def quaternion_to_rotation_matrix(quat):
    """
    将四元数转换为旋转矩阵
    quat: [qx, qy, qz, qw]
    """
    qx, qy, qz, qw = quat
    
    R = np.array([
        [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
        [2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
        [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)]
    ])
    
    return R

def create_transform_matrix(position, quaternion):
    """
    创建4x4齐次变换矩阵
    """
    T = np.eye(4)
    T[:3, :3] = quaternion_to_rotation_matrix(quaternion)
    T[:3, 3] = position
    return T

def main():
    print("=" * 60)
    print("Pink库轨迹跟踪演示")
    print("=" * 60)
    
    # 1. 加载URDF模型
    urdf_file = "/home/ubuntu/Documents/fastumi-valid/robot.urdf"
    print(f"\n1. 加载URDF: {urdf_file}")
    
    # 使用Pinocchio加载URDF
    model = pin.buildModelFromUrdf(urdf_file)
    data = model.createData()
    
    print(f"   模型名称: {model.name}")
    print(f"   关节数量: {model.nq}")
    print(f"   自由度: {model.nv}")
    print(f"   连杆数量: {len(model.names)}")
    
    # 打印所有frame名称
    print("\n   可用的Frame:")
    for i, frame in enumerate(model.frames):
        print(f"      {i}: {frame.name} (parent: {model.names[frame.parent]})")
    
    # 2. 设置MeshCat可视化器
    print("\n2. 初始化MeshCat可视化器")
    viz = MeshcatVisualizer(model, collision_model=None, visual_model=None)
    
    try:
        viz.initViewer(open=True)
    except ImportError as err:
        print(f"   错误: {err}")
        print("   尝试手动加载...")
        viz.initViewer(loadModel=True)
    
    viz.loadViewerModel()
    print(f"   MeshCat URL: {viz.viewer.url()}")
    print(f"   请在浏览器中打开上述URL查看可视化")
    
    # 3. 创建Pink配置
    print("\n3. 初始化Pink配置")
    q0 = pin.neutral(model)  # 初始配置
    configuration = pink.Configuration(model, data, q0)
    
    # 显示当前配置
    viz.display(configuration.q)
    time.sleep(1)
    
    # 4. 定义任务
    print("\n4. 定义IK任务")
    
    # 使用link1作为末端执行器（对于简单机器人）
    end_effector_frame = "link1"
    
    tasks = {
        "end_effector": FrameTask(
            end_effector_frame,
            position_cost=1.0,      # 位置代价
            orientation_cost=0.1,   # 方向代价（简单机器人可能只有有限的方向控制）
        ),
        "posture": PostureTask(
            cost=1e-3,  # 姿态正则化
        ),
    }
    
    # 设置姿态任务的目标为初始配置
    tasks["posture"].set_target(q0)
    
    # 设置初始末端执行器目标
    initial_transform = configuration.get_transform_frame_to_world(end_effector_frame)
    tasks["end_effector"].set_target(initial_transform)
    
    print(f"   末端执行器frame: {end_effector_frame}")
    print(f"   初始位置: {initial_transform.translation}")
    
    # 5. 加载轨迹
    print("\n5. 加载轨迹数据")
    trajectory_file = "/home/ubuntu/Documents/fastumi-valid/merged_trajectory.txt"
    timestamps, positions, quaternions = load_trajectory(trajectory_file)
    
    # 对轨迹进行下采样以便演示
    downsample_factor = 100  # 每100个点取1个
    timestamps = timestamps[::downsample_factor]
    positions = positions[::downsample_factor]
    quaternions = quaternions[::downsample_factor]
    
    print(f"   下采样后的轨迹点数: {len(timestamps)}")
    print(f"   位置范围:")
    print(f"      X: [{positions[:, 0].min():.4f}, {positions[:, 0].max():.4f}]")
    print(f"      Y: [{positions[:, 1].min():.4f}, {positions[:, 1].max():.4f}]")
    print(f"      Z: [{positions[:, 2].min():.4f}, {positions[:, 2].max():.4f}]")
    
    # 6. 执行轨迹跟踪
    print("\n6. 开始轨迹跟踪")
    print("   (这可能需要一些时间...)")
    
    dt = 0.05  # 控制周期
    
    # 将轨迹位置缩放并调整以适应机器人工作空间
    # 对于简单的单关节机器人，我们主要关注y-z平面的运动
    scale = 0.1  # 缩放因子
    offset = np.array([0.0, 0.0, 0.3])  # 偏移量
    
    for i in range(0, len(positions), 1):
        # 创建目标变换矩阵
        target_position = positions[i] * scale + offset
        target_quaternion = quaternions[i]
        target_transform = create_transform_matrix(target_position, target_quaternion)
        
        # 将numpy数组转换为SE3对象
        target_se3 = pin.SE3(target_transform[:3, :3], target_transform[:3, 3])
        
        # 设置末端执行器目标
        tasks["end_effector"].set_target(target_se3)
        
        # 求解逆运动学
        try:
            velocity = solve_ik(
                configuration, 
                tasks.values(), 
                dt, 
                solver="quadprog",
                damping=1e-6
            )
            
            # 更新配置
            configuration.integrate_inplace(velocity, dt)
            
            # 更新可视化
            viz.display(configuration.q)
            
            if i % 5 == 0:  # 每5个点打印一次
                current_transform = configuration.get_transform_frame_to_world(end_effector_frame)
                position_error = np.linalg.norm(
                    current_transform.translation - target_position
                )
                print(f"   步骤 {i}/{len(positions)}, "
                      f"目标位置: [{target_position[0]:.3f}, {target_position[1]:.3f}, {target_position[2]:.3f}], "
                      f"位置误差: {position_error:.4f}m")
            
            time.sleep(dt / 10)  # 加速可视化
            
        except Exception as e:
            print(f"   警告: 步骤 {i} 求解失败: {e}")
            continue
    
    print("\n7. 轨迹跟踪完成!")
    print(f"   最终配置: {configuration.q}")
    print(f"\n   可视化将保持打开状态...")
    print(f"   MeshCat URL: {viz.viewer.url()}")
    print(f"   按Ctrl+C退出")
    
    # 保持程序运行
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n程序退出")

if __name__ == "__main__":
    main()

