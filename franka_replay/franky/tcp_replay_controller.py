#!/usr/bin/env python3
"""
TCP轨迹回放控制器 - 使用IKSolver求解并控制真实机器人
读取TCP轨迹，批量求解IK，然后执行动作
"""

import argparse
import os
import sys
import time
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation as R
from franky import Robot, JointMotion
import pyrobotiqgripper
from tqdm import tqdm

# 添加父目录到路径以导入ik_solver
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ik_solver import IKSolver


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='TCP轨迹回放控制器')
    parser.add_argument('-f', '--file', type=str, required=True,
                       help='TCP轨迹文件路径 (merged_trajectory.txt)')
    parser.add_argument('-g', '--gripper-file', type=str, default=None,
                       help='夹爪数据文件路径 (clamp_data_tum.txt)')
    parser.add_argument('--downsample', type=int, default=2,
                       help='下采样间隔 (默认: 2)')
    parser.add_argument('--scale', type=float, default=1.0,
                       help='轨迹缩放因子 (默认: 1.0)')
    parser.add_argument('--offset', type=float, nargs=3, 
                       default=[0.2, 0.25, 0.24],
                       help='轨迹偏移量 [x, y, z] (默认: [0.15, 0.25, 0.24])')
    parser.add_argument('--robot-ip', type=str, default='172.16.1.2',
                       help='机器人IP地址 (默认: 172.16.1.2)')
    parser.add_argument('--gripper-port', type=str, default='/dev/ttyUSB0',
                       help='夹爪串口 (默认: /dev/ttyUSB0)')
    parser.add_argument('--compute-only', action='store_true',
                       help='仅计算IK，不执行动作')
    parser.add_argument('--skip-gripper', action='store_true',
                       help='跳过夹爪控制')
    parser.add_argument('--urdf', type=str,
                       default='franka_description/urdfs/fr3v2_robotiq_85_gripper_limit.urdf',
                       help='URDF文件路径')
    parser.add_argument('--ee-frame', type=str, default='fr3v2_link8',
                       help='末端执行器frame名称 (默认: fr3v2_link8)')
    parser.add_argument('--save-joints', type=str, default=None,
                       help='保存关节轨迹到CSV文件')
    return parser.parse_args()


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
    """获取旋转变换的逆"""
    rotation_y = R.from_euler('y', -90, degrees=True)
    rotation_x = R.from_euler('x', 180, degrees=True)
    rotation_z = R.from_euler('z', 0, degrees=True)
    combined_rotation = rotation_y * rotation_x * rotation_z
    return combined_rotation.inv()


def load_tcp_trajectory(trajectory_file, downsample=1):
    """
    加载TCP轨迹数据
    
    Args:
        trajectory_file: 轨迹文件路径
        downsample: 下采样间隔
        
    Returns:
        tuple: (timestamps, positions, quaternions)
    """
    print(f"\n加载TCP轨迹: {trajectory_file}")
    
    data = np.loadtxt(trajectory_file)
    print(f"原始轨迹点数: {data.shape[0]}")
    
    data = data[200:-200]
    # 下采样
    if downsample > 1:
        data = data[::downsample]
        print(f"下采样间隔: {downsample}")
    
    timestamps = data[:, 0]
    positions = data[:, 1:4]
    quaternions = data[:, 4:8]
    
    # 标准化四元数
    quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    
    # 应用旋转变换
    print("应用四元数旋转变换...")
    transformed_quaternions = np.array([apply_rotation_transform(q) for q in quaternions])
    quaternions = transformed_quaternions
    
    print(f"✓ 处理后轨迹点数: {len(timestamps)}")
    print(f"  位置范围:")
    print(f"    X: [{positions[:, 0].min():.4f}, {positions[:, 0].max():.4f}]")
    print(f"    Y: [{positions[:, 1].min():.4f}, {positions[:, 1].max():.4f}]")
    print(f"    Z: [{positions[:, 2].min():.4f}, {positions[:, 2].max():.4f}]")
    
    return timestamps, positions, quaternions


def load_gripper_data(gripper_file, downsample=1):
    """
    加载夹爪数据
    
    Args:
        gripper_file: 夹爪数据文件路径
        downsample: 下采样间隔（应与轨迹相同）
        
    Returns:
        np.array: 夹爪宽度数组
    """
    if gripper_file is None or not os.path.exists(gripper_file):
        print("警告: 未找到夹爪数据文件，使用默认值")
        return None
    
    print(f"\n加载夹爪数据: {gripper_file}")
    
    grippers = []
    with open(gripper_file, 'r') as f:
        lines = f.readlines()
        for line in lines:
            values = list(map(float, line.strip().split()))
            if len(values) == 2:
                grippers.append(values[1])  # 只取夹爪宽度
    
    # 下采样
    if downsample > 1:
        grippers = grippers[::downsample]
    
    gripper_widths = np.array(grippers)
    # 限制范围
    gripper_widths = np.clip(gripper_widths, 0, 85)
    
    print(f"✓ 夹爪数据点数: {len(gripper_widths)}")
    print(f"  宽度范围: [{gripper_widths.min():.2f}, {gripper_widths.max():.2f}] mm")
    
    return gripper_widths


def prepare_tcp_trajectory(positions, quaternions, scale=1.0, offset=None,
                           flange_to_tcp_offset=np.array([0.0, 0.0, 0.1034])):
    """
    准备TCP轨迹（应用缩放、偏移和TCP补偿）
    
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
    else:
        offset = np.array(offset)
    
    rotation_inv = get_rotation_transform_inverse()
    tcp_trajectory = []
    
    print("\n准备TCP轨迹...")
    print(f"  缩放因子: {scale}")
    print(f"  偏移量: {offset}")
    print(f"  法兰到TCP偏移: {flange_to_tcp_offset}")
    
    for i in range(len(positions)):
        # 应用缩放和偏移
        base_position = positions[i] * scale + offset
        
        # TCP偏移补偿
        tcp_offset_world = rotation_inv.apply(flange_to_tcp_offset)
        target_position = base_position + tcp_offset_world
        
        tcp_trajectory.append((target_position, quaternions[i]))
    
    print(f"✓ TCP轨迹准备完成 ({len(tcp_trajectory)} 个点)")
    
    return tcp_trajectory


def setup_robot(robot_ip, gripper_port, skip_gripper=False):
    """
    设置机器人和夹爪
    
    Args:
        robot_ip: 机器人IP地址
        gripper_port: 夹爪串口
        skip_gripper: 是否跳过夹爪初始化
        
    Returns:
        tuple: (robot, gripper)
    """
    print(f"\n连接机器人...")
    print(f"  IP地址: {robot_ip}")
    
    robot = Robot(robot_ip)
    robot.recover_from_errors()
    robot.relative_dynamics_factor = 0.15
    
    print(f"✓ 机器人连接成功")
    
    gripper = None
    if not skip_gripper:
        print(f"\n初始化夹爪...")
        print(f"  串口: {gripper_port}")
        try:
            gripper = pyrobotiqgripper.RobotiqGripper(portname=gripper_port)
            gripper.reset()
            gripper.activate()
            gripper.calibrate(0, 85)
            print(f"✓ 夹爪初始化成功")
        except Exception as e:
            print(f"警告: 夹爪初始化失败: {e}")
            gripper = None
    
    return robot, gripper


def save_joint_trajectory_to_csv(joint_positions, output_csv):
    """保存关节轨迹到CSV"""
    try:
        joint_array = np.array(joint_positions)
        header = ','.join([f'joint_{i+1}' for i in range(joint_array.shape[1])])
        np.savetxt(output_csv, joint_array, delimiter=',',
                  header=header, comments='', fmt='%.6f')
        print(f"\n✓ 关节轨迹已保存到: {output_csv}")
        print(f"  共 {len(joint_positions)} 个点，{joint_array.shape[1]} 个关节")
    except Exception as e:
        print(f"警告: 保存关节轨迹失败: {e}")


def main():
    args = parse_args()
    
    print("=" * 70)
    print(" TCP轨迹回放控制器 - 基于IKSolver")
    print("=" * 70)
    
    # 1. 加载机器人模型
    print(f"\n加载URDF模型: {args.urdf}")
    if not os.path.exists(args.urdf):
        print(f"错误: URDF文件不存在: {args.urdf}")
        return
    
    model = pin.buildModelFromUrdf(args.urdf)
    data = model.createData()
    print(f"✓ 模型加载完成 (nq={model.nq}, nv={model.nv})")
    
    # 2. 创建IK求解器
    print(f"\n初始化IK求解器...")
    ik_solver = IKSolver(
        model, data,
        end_effector_frame=args.ee_frame,
        dt=0.005
    )
    
    # 3. 加载TCP轨迹
    timestamps, positions, quaternions = load_tcp_trajectory(
        args.file,
        downsample=args.downsample
    )
    
    # 4. 加载夹爪数据
    gripper_widths = None
    if args.gripper_file:
        gripper_widths = load_gripper_data(args.gripper_file, args.downsample)
    
    # 5. 准备TCP轨迹
    tcp_trajectory = prepare_tcp_trajectory(
        positions, quaternions,
        scale=args.scale,
        offset=args.offset
    )
    
    # 6. 先求解第一个点，确保机器人接近轨迹起点
    print(f"\n{'='*70}")
    print(" 预先求解轨迹起点")
    print(f"{'='*70}")
    
    print("\n求解第一个点（使用更多迭代步数）...")
    first_point_q, converged, pos_err, rot_err = ik_solver.solve_single_point(
        ik_solver.get_current_joint_position(),
        tcp_trajectory[0],
        pos_threshold=0.01,
        rot_threshold=5.0,
        max_steps=100,  # 给第一个点更多步数
        verbose=True
    )
    
    if converged:
        print(f"✓ 第一个点求解成功")
        print(f"  位置误差: {pos_err:.4f}m | 旋转误差: {rot_err:.2f}°")
        # 更新配置到第一个点
        ik_solver.reset_configuration(first_point_q)
        print(f"✓ 机器人配置已更新到轨迹起点附近")
    else:
        print(f"警告: 第一个点未收敛")
        print(f"  位置误差: {pos_err:.4f}m | 旋转误差: {rot_err:.2f}°")
        print(f"  继续使用当前配置求解整条轨迹...")
    
    # 7. 批量求解IK
    print(f"\n{'='*70}")
    print(" 开始批量求解IK")
    print(f"{'='*70}")
    
    result = ik_solver.solve_trajectory(
        tcp_trajectory,
        pos_threshold=0.01,
        rot_threshold=5.0,
        max_steps=50,
        reset_each_point=False,
        verbose=True
    )
    
    joint_positions = result['joint_positions']
    converged_flags = result['converged_flags']
    success_rate = result['success_rate']
    
    print(f"\n✓ IK求解完成!")
    print(f"  总点数: {len(joint_positions)}")
    print(f"  收敛率: {success_rate:.1f}%")
    
    # 8. 保存关节轨迹（如果需要）
    if args.save_joints:
        save_joint_trajectory_to_csv(joint_positions, args.save_joints)
    
    # 9. 执行动作
    if args.compute_only:
        print("\n仅计算模式，不执行动作")
        print("程序完成")
        return
    
    print(f"\n{'='*70}")
    print(" 开始执行轨迹")
    print(f"{'='*70}")
    
    # 连接机器人
    robot, gripper = setup_robot(args.robot_ip, args.gripper_port, args.skip_gripper)
    
    joint_positions = joint_positions[::2]
    # 执行轨迹
    print(f"\n执行轨迹 ({len(joint_positions)} 个点)...")
    
    failed_count = 0
    for i in tqdm(range(len(joint_positions))):
        q = joint_positions[i]
        
        # 只使用前7个关节（FR3）
        joint_cmd = q[:7].tolist()
        
        try:
            # 执行关节运动
            jm = JointMotion(joint_cmd)
            # 第一个点使用同步动作，后续点使用异步动作
            is_async = (i > 0)
            robot.move(jm, asynchronous=is_async)
            time.sleep(0.05)
            # 控制夹爪
            if gripper is not None and gripper_widths is not None and i < len(gripper_widths):
                gripper.goTomm(float(gripper_widths[i]))
            
        except Exception as e:
            failed_count += 1
            print(f"\n警告: 第 {i+1} 点执行失败: {e}")
            if failed_count > 5:
                print("错误: 连续失败次数过多，停止执行")
                break
    
    print(f"\n✓ 轨迹执行完成!")
    print(f"  成功: {len(joint_positions) - failed_count}/{len(joint_positions)}")
    if failed_count > 0:
        print(f"  失败: {failed_count}")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
