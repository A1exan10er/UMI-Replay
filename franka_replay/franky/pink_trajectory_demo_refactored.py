#!/usr/bin/env python3
"""
Pink库 - FR3机器人轨迹跟踪演示（重构版）
使用IKSolver和RobotVisualizer类
"""

import numpy as np
import pinocchio as pin
import time
from scipy.spatial.transform import Rotation as R

from ik_solver import IKSolver
from robot_visualizer import RobotVisualizer


def apply_rotation_transform(quaternion):
    """
    对四元数应用旋转变换：先绕y轴旋转-90度，再绕x轴旋转180度
    
    Args:
        quaternion: 输入四元数 [x, y, z, w] 格式
        
    Returns:
        变换后的四元数 [x, y, z, w] 格式
    """
    rotation_y = R.from_euler('y', -90, degrees=True)
    rotation_x = R.from_euler('x', 180, degrees=True)
    rotation_z = R.from_euler('z', 0, degrees=True)
    
    combined_rotation = rotation_y * rotation_x * rotation_z
    input_rotation = R.from_quat(quaternion)
    transformed_rotation = input_rotation * combined_rotation
    
    return transformed_rotation.as_quat()


def get_rotation_transform_inverse():
    """
    获取apply_rotation_transform中使用的旋转变换的逆
    
    Returns:
        scipy Rotation对象，表示旋转的逆
    """
    rotation_y = R.from_euler('y', -90, degrees=True)
    rotation_x = R.from_euler('x', 180, degrees=True)
    rotation_z = R.from_euler('z', 0, degrees=True)
    combined_rotation = rotation_y * rotation_x * rotation_z
    return combined_rotation.inv()


def load_trajectory(trajectory_file, downsample=20):
    """加载并处理轨迹数据
    
    Args:
        trajectory_file: 轨迹文件路径
        downsample: 下采样率
        
    Returns:
        tuple: (timestamps, positions, quaternions)
    """
    print(f"\n加载轨迹: {trajectory_file}")
    
    data = np.loadtxt(trajectory_file)
    print(f"原始轨迹点数: {data.shape[0]}")
    
    # 下采样
    data = data[::downsample]
    
    timestamps = data[:, 0]
    positions = data[:, 1:4]
    quaternions = data[:, 4:8]
    
    # 标准化四元数
    quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    
    # 应用旋转变换
    print("应用四元数旋转变换...")
    transformed_quaternions = np.array([apply_rotation_transform(q) for q in quaternions])
    quaternions = transformed_quaternions
    
    print(f"✓ 下采样后轨迹点数: {len(timestamps)}")
    print(f"  位置范围:")
    print(f"    X: [{positions[:, 0].min():.4f}, {positions[:, 0].max():.4f}]")
    print(f"    Y: [{positions[:, 1].min():.4f}, {positions[:, 1].max():.4f}]")
    print(f"    Z: [{positions[:, 2].min():.4f}, {positions[:, 2].max():.4f}]")
    
    return timestamps, positions, quaternions


def prepare_tcp_trajectory(positions, quaternions, scale=1.0, offset=None,
                           flange_to_tcp_offset=np.array([0.0, 0.0, 0.1034])):
    """准备TCP轨迹（应用缩放、偏移和TCP补偿）
    
    Args:
        positions: 位置数组 (N, 3)
        quaternions: 四元数数组 (N, 4)
        scale: 缩放因子
        offset: 偏移量 (3,)
        flange_to_tcp_offset: 法兰到TCP的偏移量
        
    Returns:
        list: [(position, quaternion), ...]
    """
    if offset is None:
        offset = np.zeros(3)
    
    rotation_inv = get_rotation_transform_inverse()
    tcp_trajectory = []
    
    for i in range(len(positions)):
        # 应用缩放和偏移
        base_position = positions[i] * scale + offset
        
        # TCP偏移补偿
        tcp_offset_world = rotation_inv.apply(flange_to_tcp_offset)
        target_position = base_position + tcp_offset_world
        
        tcp_trajectory.append((target_position, quaternions[i]))
    
    return tcp_trajectory


def save_joint_trajectory_to_csv(joint_positions, output_csv):
    """保存关节轨迹到CSV文件
    
    Args:
        joint_positions: 关节位置列表
        output_csv: 输出文件路径
    """
    try:
        joint_array = np.array(joint_positions)
        header = ','.join([f'joint_{i+1}' for i in range(joint_array.shape[1])])
        np.savetxt(output_csv, joint_array, delimiter=',', 
                  header=header, comments='', fmt='%.6f')
        print(f"\n✓ 关节位置已保存到: {output_csv}")
        print(f"  共 {len(joint_positions)} 个轨迹点，{joint_array.shape[1]} 个关节")
    except Exception as e:
        print(f"警告: 保存关节位置到CSV失败: {e}")


def main():
    print("=" * 70)
    print(" Pink库 - FR3机器人轨迹跟踪演示（重构版）")
    print("=" * 70)
    
    # 配置参数
    urdf_path = "franka_description/urdfs/fr3v2_robotiq_85_gripper_limit.urdf"
    trajectory_file = "merged_trajectory.txt"
    end_effector_frame = "fr3v2_link8"
    output_csv = "joint_positions.csv"
    
    # 加载机器人模型
    print(f"\n加载URDF: {urdf_path}")
    model = pin.buildModelFromUrdf(urdf_path)
    data = model.createData()
    print(f"✓ 模型加载完成 (nq={model.nq}, nv={model.nv})")
    
    # 创建IK求解器
    ik_solver = IKSolver(
        model, data,
        end_effector_frame=end_effector_frame,
        dt=0.005
    )
    
    # 创建可视化器
    visualizer = RobotVisualizer(model, urdf_path)
    
    # 显示初始配置
    initial_q = ik_solver.get_current_joint_position()
    visualizer.display(initial_q)
    print(f"\n✓ 初始关节配置: {initial_q[0:7]}")
    
    time.sleep(2)
    
    # 加载轨迹
    timestamps, positions, quaternions = load_trajectory(
        trajectory_file,
        downsample=1
    )
    
    # 准备TCP轨迹
    print("\n准备TCP轨迹...")
    traj_scale = 1.0
    traj_offset = np.array([0.15, 0.25, 0.24])
    tcp_trajectory = prepare_tcp_trajectory(
        positions, quaternions,
        scale=traj_scale,
        offset=traj_offset
    )
    print(f"✓ TCP轨迹准备完成 ({len(tcp_trajectory)} 个点)")
    
    # 可视化目标轨迹
    target_positions = [pose[0] for pose in tcp_trajectory]
    visualizer.visualize_trajectory_path(target_positions)
    print("✓ 已可视化目标轨迹")
    
    # 求解关节轨迹
    result = ik_solver.solve_trajectory(
        tcp_trajectory,
        pos_threshold=0.01,
        rot_threshold=5.0,
        max_steps=20,
        reset_each_point=False,
        verbose=True
    )
    
    joint_positions = result['joint_positions']
    converged_flags = result['converged_flags']
    
    # 计算实际TCP位置并可视化
    print("\n计算实际TCP轨迹...")
    actual_positions = []
    for q in joint_positions:
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        frame_id = model.getFrameId(end_effector_frame)
        tcp_pose = data.oMf[frame_id]
        actual_positions.append(tcp_pose.translation.copy())
    
    visualizer.visualize_trajectory_path(target_positions, actual_positions)
    print("✓ 已可视化实际轨迹")
    
    # 保存关节轨迹
    save_joint_trajectory_to_csv(joint_positions, output_csv)
    
    # 动画播放
    print("\n开始动画播放...")
    visualizer.animate_trajectory(joint_positions, dt=0.01, loop=False)
    
    # 保持可视化
    visualizer.keep_alive()


if __name__ == "__main__":
    main()
