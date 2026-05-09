#!/usr/bin/env python3
"""
URDF运动求解可视化脚本
使用PyBullet进行物理仿真和可视化
支持连续轨迹执行（xyz位置 + 四元数旋转）
使用逆运动学（IK）控制末端执行器位置，而不是移动基座
"""

import pybullet as p
import pybullet_data
import numpy as np
import time
from typing import List, Tuple, Optional
import argparse


class URDFVisualizer:
    """URDF可视化器，支持轨迹执行"""
    
    def __init__(self, urdf_path: str, gui: bool = True, timestep: float = 1/240, 
                 end_effector_link: Optional[int] = None, position_only_ik: bool = False):
        """
        初始化可视化器
        
        Args:
            urdf_path: URDF文件路径
            gui: 是否显示GUI界面
            timestep: 仿真时间步长
            end_effector_link: 末端执行器链接索引（None则自动检测）
            position_only_ik: 是否仅使用位置进行IK（不约束姿态）
        """
        self.position_only_ik = position_only_ik
        # 连接物理引擎
        if gui:
            self.client_id = p.connect(p.GUI)
        else:
            self.client_id = p.connect(p.DIRECT)
        
        # 设置搜索路径
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        
        # 设置重力
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(timestep)
        
        # 加载URDF模型
        print(f"正在加载URDF文件: {urdf_path}")
        self.robot_id = p.loadURDF(
            urdf_path,
            basePosition=[0, 0, 0],
            baseOrientation=[0, 0, 0, 1],
            useFixedBase=True,  # 固定基座，可根据需要修改
            flags=p.URDF_USE_INERTIA_FROM_FILE
        )
        
        # 获取机器人信息
        self.num_joints = p.getNumJoints(self.robot_id)
        print(f"机器人关节数量: {self.num_joints}")
        
        # 获取可控制的关节（排除固定关节）
        self.controllable_joints = []
        self.joint_names = []
        self.joint_lower_limits = []
        self.joint_upper_limits = []
        
        # 统计各种关节类型
        joint_type_names = {
            p.JOINT_REVOLUTE: "可旋转关节",
            p.JOINT_PRISMATIC: "可滑动关节",
            p.JOINT_FIXED: "固定关节",
            p.JOINT_SPHERICAL: "球关节",
            p.JOINT_PLANAR: "平面关节"
        }
        
        joint_type_counts = {}
        all_joint_details = []
        
        for i in range(self.num_joints):
            joint_info = p.getJointInfo(self.robot_id, i)
            joint_type = joint_info[2]
            joint_name = joint_info[1].decode('utf-8') if joint_info[1] else f"joint_{i}"
            joint_type_name = joint_type_names.get(joint_type, f"未知类型({joint_type})")
            
            # 统计关节类型
            if joint_type_name not in joint_type_counts:
                joint_type_counts[joint_type_name] = 0
            joint_type_counts[joint_type_name] += 1
            
            all_joint_details.append((i, joint_name, joint_type_name))
            
            # 只考虑可旋转和可滑动的关节
            if joint_type in [p.JOINT_REVOLUTE, p.JOINT_PRISMATIC]:
                self.controllable_joints.append(i)
                self.joint_names.append(joint_name)
                self.joint_lower_limits.append(joint_info[8])
                self.joint_upper_limits.append(joint_info[9])
        
        # 打印关节类型统计
        print(f"\n关节类型统计:")
        for joint_type_name, count in sorted(joint_type_counts.items()):
            print(f"  {joint_type_name}: {count} 个")
        
        print(f"\n可控制关节数量: {len(self.controllable_joints)}")
        print(f"可控制关节: {self.joint_names}")
        
        # 可选：打印所有关节的详细信息（用于调试）
        if len(self.controllable_joints) < self.num_joints:
            print(f"\n说明: 总共有 {self.num_joints} 个关节，其中 {len(self.controllable_joints)} 个可控制，"
                  f"{self.num_joints - len(self.controllable_joints)} 个是固定关节。")
            print("固定关节通常用于:")
            print("  - 连接机器人手臂的各个刚体部件")
            print("  - 连接末端执行器（gripper）的各个部件")
            print("  - 定义复杂的几何形状和装配关系")
        
        # 自动检测或设置末端执行器链接
        # 对于Franka机器人，通常是link8（索引7）或最后一个链接
        if end_effector_link is not None:
            self.end_effector_link_index = end_effector_link
        else:
            # 尝试自动检测：查找包含"hand"、"gripper"、"ee"或"tcp"的链接
            self.end_effector_link_index = None
            for i in range(self.num_joints):
                try:
                    link_info = p.getLinkState(self.robot_id, i)
                    # 获取链接名称（通过检查关节信息）
                    if i < self.num_joints:
                        # 尝试通过关节名称推断
                        pass
                except:
                    continue
            
            # 如果没找到，智能检测末端执行器：选择距离基座最远的链接
            if self.end_effector_link_index is None:
                max_distance = 0
                best_link_idx = self.num_joints - 1
                
                # 遍历所有链接，找到距离原点最远的链接
                for i in range(self.num_joints):
                    try:
                        link_state = p.getLinkState(self.robot_id, i)
                        link_pos = link_state[0]
                        # 计算距离原点的距离（欧几里得距离）
                        distance = np.sqrt(link_pos[0]**2 + link_pos[1]**2 + link_pos[2]**2)
                        
                        # 尝试通过名称判断是否是末端执行器（优先选择）
                        joint_info = p.getJointInfo(self.robot_id, i)
                        link_name = joint_info[12].decode('utf-8').lower() if joint_info[12] else ""
                        
                        # 如果链接名称包含tcp/hand/gripper/ee，给予额外权重
                        name_bonus = 0
                        if 'tcp' in link_name or 'hand_tcp' in link_name:
                            name_bonus = 1.0  # TCP是最优选择
                        elif 'hand' in link_name and 'finger' not in link_name:
                            name_bonus = 0.5  # hand也不错
                        elif 'gripper' in link_name or 'ee' in link_name:
                            name_bonus = 0.3
                        
                        weighted_distance = distance + name_bonus
                        
                        if weighted_distance > max_distance:
                            max_distance = weighted_distance
                            best_link_idx = i
                    except:
                        continue
                
                self.end_effector_link_index = best_link_idx
                
                # 打印检测结果
                try:
                    link_state = p.getLinkState(self.robot_id, best_link_idx)
                    link_pos = link_state[0]
                    joint_info = p.getJointInfo(self.robot_id, best_link_idx)
                    link_name = joint_info[12].decode('utf-8') if joint_info[12] else f"link_{best_link_idx}"
                    print(f"自动检测到末端执行器链接: {link_name} (索引 {best_link_idx})")
                    print(f"  位置: [{link_pos[0]:.3f}, {link_pos[1]:.3f}, {link_pos[2]:.3f}]")
                except:
                    print(f"使用链接索引 {best_link_idx} 作为末端执行器")
        
        try:
            end_effector_info = p.getLinkState(self.robot_id, self.end_effector_link_index)
            end_effector_pos = end_effector_info[0]
            print(f"末端执行器链接索引: {self.end_effector_link_index}")
            print(f"末端执行器初始位置: x={end_effector_pos[0]:.3f}, y={end_effector_pos[1]:.3f}, z={end_effector_pos[2]:.3f}")
        except Exception as e:
            print(f"警告: 无法访问链接 {self.end_effector_link_index}: {e}")
            # 尝试使用最后一个链接
            try:
                self.end_effector_link_index = self.num_joints - 1
                p.getLinkState(self.robot_id, self.end_effector_link_index)
                print(f"改用最后一个链接: 索引 {self.end_effector_link_index}")
            except:
                print(f"错误: 无法找到有效的末端执行器链接")
                raise
        
        # 设置相机参数
        p.resetDebugVisualizerCamera(
            cameraDistance=2.0,
            cameraYaw=45,
            cameraPitch=-30,
            cameraTargetPosition=[0, 0, 0.5]
        )
        
        # 打印初始末端执行器位置（用于参考）
        try:
            initial_pos, initial_orient = self.get_end_effector_pose()
            print(f"初始末端执行器位置: x={initial_pos[0]:.3f}, y={initial_pos[1]:.3f}, z={initial_pos[2]:.3f}")
        except Exception as e:
            print(f"警告: 无法获取初始末端执行器位置: {e}")
        
        # 打印所有链接信息（用于调试）
        print(f"\n所有链接信息（用于确定末端执行器链接索引）:")
        # PyBullet中，链接索引从-1（base）到num_joints-1
        # 但getLinkState通常使用0到num_joints-1
        for i in range(self.num_joints):
            try:
                link_state = p.getLinkState(self.robot_id, i)
                link_pos = link_state[0]
                joint_info = p.getJointInfo(self.robot_id, i)
                joint_name = joint_info[1].decode('utf-8') if joint_info[1] else f"link_{i}"
                link_name = joint_info[12].decode('utf-8') if joint_info[12] else f"link_{i}"
                print(f"  链接 {i}: 位置=[{link_pos[0]:.3f}, {link_pos[1]:.3f}, {link_pos[2]:.3f}], "
                      f"关节名={joint_name}, 链接名={link_name}")
            except Exception as e:
                if i == 0:  # 只在第一个链接失败时打印错误
                    print(f"  无法获取链接 {i} 的信息: {e}")
        
        # 轨迹执行参数
        self.current_trajectory = None
        self.trajectory_index = 0
        
        # IK求解参数
        self.max_iterations = 100  # IK最大迭代次数
        self.residual_threshold = 1e-3  # IK收敛阈值
        self.ik_debug = False  # 是否打印IK调试信息
        
        # 禁用默认的关节控制，使用位置控制
        # 同时设置初始关节位置为0（或rest pose），避免机器人"垂下去"
        for i, joint_idx in enumerate(self.controllable_joints):
            # 设置初始位置为0或rest pose
            initial_angle = 0.0
            # 如果关节限制包含0，使用0；否则使用限制的中点
            if self.joint_lower_limits[i] <= 0 <= self.joint_upper_limits[i]:
                initial_angle = 0.0
            else:
                initial_angle = (self.joint_lower_limits[i] + self.joint_upper_limits[i]) / 2.0
            
            p.resetJointState(self.robot_id, joint_idx, initial_angle)
            p.setJointMotorControl2(
                self.robot_id,
                joint_idx,
                controlMode=p.VELOCITY_CONTROL,
                force=0
            )
        
        # 执行几步仿真，让机器人稳定到初始位置
        for _ in range(10):
            p.stepSimulation()
        
    def euler_to_quaternion(self, roll: float, pitch: float, yaw: float, 
                           degrees: bool = False) -> List[float]:
        """
        将欧拉角（roll, pitch, yaw）转换为四元数 [x, y, z, w]
        
        Args:
            roll: 绕x轴旋转角度
            pitch: 绕y轴旋转角度
            yaw: 绕z轴旋转角度
            degrees: 如果为True，角度单位为度数；如果为False，为弧度
                    如果为None，自动检测（绝对值>2π认为是度数）
        
        Returns:
            PyBullet格式的四元数 [x, y, z, w]
        """
        # 自动检测角度单位：如果角度绝对值大于2π，可能是度数
        if degrees is False:
            # 检查是否有角度绝对值大于2π（约6.28），如果是，可能是度数
            if abs(roll) > 6.28 or abs(pitch) > 6.28 or abs(yaw) > 6.28:
                degrees = True
                print(f"检测到角度值较大，自动转换为弧度: roll={roll}, pitch={pitch}, yaw={yaw}")
        
        # 转换为弧度
        if degrees:
            roll = np.deg2rad(roll)
            pitch = np.deg2rad(pitch)
            yaw = np.deg2rad(yaw)
        
        # 使用标准欧拉角到四元数转换公式（ZYX顺序）
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        
        return [qx, qy, qz, qw]
    
    def quaternion_to_pybullet(self, qx: float, qy: float, qz: float, qw: Optional[float] = None) -> List[float]:
        """
        将四元数转换为PyBullet格式 [x, y, z, w]
        
        Args:
            qx, qy, qz: 四元数的x, y, z分量
            qw: 四元数的w分量，如果为None则自动计算
        
        Returns:
            PyBullet格式的四元数 [x, y, z, w]
        """
        if qw is None:
            # 从qx, qy, qz计算qw（假设单位四元数）
            qw_squared = 1.0 - (qx*qx + qy*qy + qz*qz)
            if qw_squared < 0:
                qw = 0.0
            else:
                qw = np.sqrt(qw_squared)
        
        return [qx, qy, qz, qw]
    
    def set_end_effector_pose(self, x: float, y: float, z: float, 
                              qx: float, qy: float, qz: float, qw: Optional[float] = None):
        """
        使用逆运动学设置末端执行器位姿
        
        Args:
            x, y, z: 末端执行器目标位置坐标（相对于基座）
            qx, qy, qz: 四元数旋转分量
            qw: 四元数w分量（可选，自动计算）
        
        Returns:
            bool: 是否成功求解
        """
        target_position = [x, y, z]
        target_orientation = self.quaternion_to_pybullet(qx, qy, qz, qw)
        
        print(f"目标位置: [{x:.3f}, {y:.3f}, {z:.3f}]")
        print(f"目标姿态: [{target_orientation[0]:.3f}, {target_orientation[1]:.3f}, {target_orientation[2]:.3f}, {target_orientation[3]:.3f}]")
        
        # 获取当前关节位置作为初始猜测
        current_joint_positions = []
        for joint_idx in self.controllable_joints:
            joint_state = p.getJointState(self.robot_id, joint_idx)
            current_joint_positions.append(joint_state[0])
        
        # 使用PyBullet的IK求解器计算关节角度
        try:
            # PyBullet的IK求解器需要所有关节的索引（包括固定关节）
            # 但我们只需要可控制关节的角度
            all_joint_indices = list(range(self.num_joints))
            all_joint_lower_limits = []
            all_joint_upper_limits = []
            all_joint_ranges = []
            all_rest_poses = []
            
            for i in range(self.num_joints):
                joint_info = p.getJointInfo(self.robot_id, i)
                all_joint_lower_limits.append(joint_info[8])
                all_joint_upper_limits.append(joint_info[9])
                all_joint_ranges.append(joint_info[9] - joint_info[8])
                joint_state = p.getJointState(self.robot_id, i)
                all_rest_poses.append(joint_state[0])
            
            # 使用可控制关节的当前位置作为restPoses（更准确）
            # 但PyBullet需要所有关节的restPoses，所以我们需要构建一个完整的数组
            rest_poses_full = []
            controllable_idx = 0
            for i in range(self.num_joints):
                if i in self.controllable_joints:
                    rest_poses_full.append(current_joint_positions[controllable_idx])
                    controllable_idx += 1
                else:
                    joint_state = p.getJointState(self.robot_id, i)
                    rest_poses_full.append(joint_state[0])
            
            # 使用更好的IK求解参数
            joint_angles = p.calculateInverseKinematics(
                self.robot_id,
                self.end_effector_link_index,
                target_position,
                target_orientation,
                lowerLimits=all_joint_lower_limits,
                upperLimits=all_joint_upper_limits,
                jointRanges=all_joint_ranges,
                restPoses=rest_poses_full,
                maxNumIterations=200,  # 增加迭代次数
                residualThreshold=1e-4  # 降低收敛阈值以提高精度
            )
            
            # 将结果转换为列表（PyBullet可能返回元组或numpy数组）
            joint_angles = list(joint_angles)
            
            print(f"IK返回的关节角度数量: {len(joint_angles)}")
            print(f"可控制关节数量: {len(self.controllable_joints)}")
            print(f"总关节数量: {self.num_joints}")
            
            # PyBullet的IK求解器可能返回：
            # 1. 所有关节的角度（包括固定关节）- 长度等于num_joints
            # 2. 只返回可控制关节的角度 - 长度等于controllable_joints的数量
            # 我们需要根据返回的长度来正确处理
            
            success = False
            if len(joint_angles) == len(self.controllable_joints):
                # 情况1: IK只返回可控制关节的角度（最常见的情况）
                # 直接按顺序映射到可控制关节
                for i, joint_idx in enumerate(self.controllable_joints):
                    angle = joint_angles[i]
                    # 确保关节角度在限制范围内
                    angle = max(self.joint_lower_limits[i], 
                               min(self.joint_upper_limits[i], angle))
                    
                    # 使用更强的力参数和速度参数
                    p.setJointMotorControl2(
                        self.robot_id,
                        joint_idx,
                        controlMode=p.POSITION_CONTROL,
                        targetPosition=angle,
                        force=5000,  # 增加力参数
                        maxVelocity=2.0,  # 限制最大速度
                        positionGain=0.3,  # 增加位置增益
                        velocityGain=1.0   # 增加速度增益
                    )
                success = True
            elif len(joint_angles) == self.num_joints:
                # 情况2: IK返回所有关节的角度（包括固定关节）
                # 需要从所有关节中提取可控制关节的角度
                for i, joint_idx in enumerate(self.controllable_joints):
                    # 确保关节索引在有效范围内
                    if joint_idx >= len(joint_angles):
                        print(f"警告: 关节索引 {joint_idx} 超出范围 (数组长度: {len(joint_angles)})")
                        continue
                        
                    # 确保关节角度在限制范围内
                    angle = joint_angles[joint_idx]
                    angle = max(self.joint_lower_limits[i], 
                               min(self.joint_upper_limits[i], angle))
                    
                    # 使用更强的力参数和速度参数
                    p.setJointMotorControl2(
                        self.robot_id,
                        joint_idx,
                        controlMode=p.POSITION_CONTROL,
                        targetPosition=angle,
                        force=5000,  # 增加力参数
                        maxVelocity=2.0,  # 限制最大速度
                        positionGain=0.3,  # 增加位置增益
                        velocityGain=1.0   # 增加速度增益
                    )
                success = True
            else:
                # 情况3: 返回的长度不符合预期
                raise ValueError(
                    f"IK返回的关节角度数量 ({len(joint_angles)}) 不符合预期。"
                    f"期望: {len(self.controllable_joints)} (可控制关节) 或 {self.num_joints} (所有关节)"
                )
            
            # 验证IK求解结果：检查末端执行器是否真的到达了目标位置
            if success:
                # 等待更多步仿真让关节移动到目标位置
                # 增加仿真步数以确保关节有足够时间到达目标
                for _ in range(100):  # 增加到100步
                    p.stepSimulation()
                    time.sleep(0.001)  # 添加小延迟让物理引擎有时间计算
                
                # 获取实际到达的位置
                actual_pos, actual_orient = self.get_end_effector_pose()
                pos_error = np.linalg.norm(np.array(actual_pos) - np.array(target_position))
                
                print(f"实际位置: [{actual_pos[0]:.3f}, {actual_pos[1]:.3f}, {actual_pos[2]:.3f}]")
                print(f"位置误差: {pos_error:.4f} m")
                
                # 如果位置误差太大，认为IK求解失败
                if pos_error > 0.1:  # 10cm误差阈值
                    print(f"警告: IK求解位置误差较大 ({pos_error:.4f} m)，可能求解失败")
                    # 不返回False，因为可能只是精度问题，让机器人继续尝试
            
            return success
            
        except Exception as e:
            print(f"IK求解失败: {e}")
            if self.ik_debug:
                import traceback
                traceback.print_exc()
            return False
    
    def set_robot_pose(self, x: float, y: float, z: float, 
                       qx: float, qy: float, qz: float, qw: Optional[float] = None):
        """
        设置机器人位姿（使用末端执行器IK）
        
        Args:
            x, y, z: 位置坐标
            qx, qy, qz: 四元数旋转分量
            qw: 四元数w分量（可选，自动计算）
        """
        return self.set_end_effector_pose(x, y, z, qx, qy, qz, qw)
    
    def set_end_effector_position_only(self, x: float, y: float, z: float):
        """
        仅使用位置进行IK求解（不约束姿态）
        这种方法通常更容易求解成功
        
        Args:
            x, y, z: 末端执行器目标位置坐标（相对于基座）
        
        Returns:
            bool: 是否成功求解
        """
        target_position = [x, y, z]
        
        print(f"目标位置（仅位置IK）: [{x:.3f}, {y:.3f}, {z:.3f}]")
        
        # 获取当前关节位置作为初始猜测
        current_joint_positions = []
        for joint_idx in self.controllable_joints:
            joint_state = p.getJointState(self.robot_id, joint_idx)
            current_joint_positions.append(joint_state[0])
        
        try:
            # 构建所有关节的限制和rest poses
            all_joint_lower_limits = []
            all_joint_upper_limits = []
            all_joint_ranges = []
            rest_poses_full = []
            
            controllable_idx = 0
            for i in range(self.num_joints):
                joint_info = p.getJointInfo(self.robot_id, i)
                all_joint_lower_limits.append(joint_info[8])
                all_joint_upper_limits.append(joint_info[9])
                all_joint_ranges.append(joint_info[9] - joint_info[8])
                
                if i in self.controllable_joints:
                    rest_poses_full.append(current_joint_positions[controllable_idx])
                    controllable_idx += 1
                else:
                    joint_state = p.getJointState(self.robot_id, i)
                    rest_poses_full.append(joint_state[0])
            
            # 使用仅位置的IK求解（不指定目标方向）
            joint_angles = p.calculateInverseKinematics(
                self.robot_id,
                self.end_effector_link_index,
                target_position,
                # 不指定targetOrientation，让求解器自由选择姿态
                lowerLimits=all_joint_lower_limits,
                upperLimits=all_joint_upper_limits,
                jointRanges=all_joint_ranges,
                restPoses=rest_poses_full,
                maxNumIterations=200,
                residualThreshold=1e-4
            )
            
            joint_angles = list(joint_angles)
            
            # 应用关节角度
            success = False
            if len(joint_angles) == len(self.controllable_joints):
                for i, joint_idx in enumerate(self.controllable_joints):
                    angle = joint_angles[i]
                    angle = max(self.joint_lower_limits[i], 
                               min(self.joint_upper_limits[i], angle))
                    
                    p.setJointMotorControl2(
                        self.robot_id,
                        joint_idx,
                        controlMode=p.POSITION_CONTROL,
                        targetPosition=angle,
                        force=5000,
                        maxVelocity=2.0,
                        positionGain=0.3,
                        velocityGain=1.0
                    )
                success = True
            elif len(joint_angles) == self.num_joints:
                for i, joint_idx in enumerate(self.controllable_joints):
                    if joint_idx >= len(joint_angles):
                        continue
                    angle = joint_angles[joint_idx]
                    angle = max(self.joint_lower_limits[i], 
                               min(self.joint_upper_limits[i], angle))
                    
                    p.setJointMotorControl2(
                        self.robot_id,
                        joint_idx,
                        controlMode=p.POSITION_CONTROL,
                        targetPosition=angle,
                        force=5000,
                        maxVelocity=2.0,
                        positionGain=0.3,
                        velocityGain=1.0
                    )
                success = True
            
            # 验证结果
            if success:
                for _ in range(100):
                    p.stepSimulation()
                    time.sleep(0.001)
                
                actual_pos, _ = self.get_end_effector_pose()
                pos_error = np.linalg.norm(np.array(actual_pos) - np.array(target_position))
                
                print(f"实际位置: [{actual_pos[0]:.3f}, {actual_pos[1]:.3f}, {actual_pos[2]:.3f}]")
                print(f"位置误差: {pos_error:.4f} m")
                
                if pos_error > 0.1:
                    print(f"警告: 仅位置IK求解误差较大 ({pos_error:.4f} m)")
            
            return success
            
        except Exception as e:
            print(f"仅位置IK求解失败: {e}")
            return False
    
    def load_trajectory(self, trajectory: List[Tuple]):
        """
        加载轨迹数据
        
        Args:
            trajectory: 轨迹列表，每个元素可以是：
                - (x, y, z, roll, pitch, yaw): 欧拉角格式（6个值，角度单位为弧度）
                - (x, y, z, qx, qy, qz, qw): 完整四元数格式（7个值）
        """
        self.current_trajectory = trajectory
        self.trajectory_index = 0
        print(f"已加载轨迹，共 {len(trajectory)} 个点")
    
    def execute_trajectory(self, speed: float = 1.0, loop: bool = False):
        """
        执行轨迹
        
        Args:
            speed: 执行速度倍数（1.0为正常速度）
            loop: 是否循环执行
        """
        if self.current_trajectory is None or len(self.current_trajectory) == 0:
            print("错误: 没有加载轨迹数据")
            return
        
        print(f"开始执行轨迹，速度: {speed}x")
        
        while True:
            if self.trajectory_index >= len(self.current_trajectory):
                if loop:
                    self.trajectory_index = 0
                    print("轨迹循环执行")
                else:
                    print("轨迹执行完成")
                    break
            
            # 获取当前轨迹点
            point = self.current_trajectory[self.trajectory_index]
            
            # 支持两种格式：
            # 1. 6个值：(x, y, z, roll, pitch, yaw) - 欧拉角格式（弧度）
            # 2. 7个值：(x, y, z, qx, qy, qz, qw) - 完整四元数格式
            if len(point) == 6:
                # 欧拉角格式
                x, y, z, roll, pitch, yaw = point
                quat = self.euler_to_quaternion(roll, pitch, yaw)
                success = self.set_end_effector_pose(x, y, z, quat[0], quat[1], quat[2], quat[3])
            elif len(point) == 7:
                # 完整四元数格式
                x, y, z, qx, qy, qz, qw = point
                success = self.set_end_effector_pose(x, y, z, qx, qy, qz, qw)
            else:
                print(f"错误: 轨迹点 {self.trajectory_index} 格式不正确，需要6个值（欧拉角）或7个值（四元数），实际有 {len(point)} 个值")
                success = False
            
            if not success:
                print(f"警告: 轨迹点 {self.trajectory_index} IK求解失败，跳过该点")
                # 不移动机器人，保持当前位置
                self.trajectory_index += 1
                continue
            
            # 步进仿真（需要多步让关节移动到目标位置）
            for _ in range(10):  # 多步仿真以确保关节到达目标
                p.stepSimulation()
            
            # 控制执行速度（增加基础延迟使运动更慢）
            time.sleep(0.05 / speed)
            
            self.trajectory_index += 1
    
    def execute_trajectory_smooth(self, duration: float = 10.0, loop: bool = False):
        """
        平滑执行轨迹（插值）
        
        Args:
            duration: 总执行时间（秒）
            loop: 是否循环执行
        """
        if self.current_trajectory is None or len(self.current_trajectory) == 0:
            print("错误: 没有加载轨迹数据")
            return
        
        print(f"开始平滑执行轨迹，总时长: {duration}秒")
        
        num_points = len(self.current_trajectory)
        dt = duration / num_points
        
        start_time = time.time()
        
        while True:
            elapsed = time.time() - start_time
            
            if elapsed >= duration:
                if loop:
                    start_time = time.time()
                    elapsed = 0
                    print("轨迹循环执行")
                else:
                    print("轨迹执行完成")
                    break
            
            # 计算当前应该执行的轨迹点索引
            t = elapsed / duration
            idx = int(t * num_points)
            idx = min(idx, num_points - 1)
            
            # 获取当前轨迹点
            point = self.current_trajectory[idx]
            
            # 支持两种格式：
            # 1. 6个值：(x, y, z, roll, pitch, yaw) - 欧拉角格式（弧度）
            # 2. 7个值：(x, y, z, qx, qy, qz, qw) - 完整四元数格式
            # 3. 3个值：(x, y, z) - 仅位置格式
            if self.position_only_ik or len(point) == 3:
                # 仅位置IK
                if len(point) >= 3:
                    x, y, z = point[0], point[1], point[2]
                    success = self.set_end_effector_position_only(x, y, z)
                else:
                    print(f"错误: 轨迹点 {idx} 格式不正确")
                    success = False
            elif len(point) == 6:
                # 欧拉角格式
                x, y, z, roll, pitch, yaw = point
                quat = self.euler_to_quaternion(roll, pitch, yaw)
                success = self.set_end_effector_pose(x, y, z, quat[0], quat[1], quat[2], quat[3])
            elif len(point) == 7:
                # 完整四元数格式
                x, y, z, qx, qy, qz, qw = point
                success = self.set_end_effector_pose(x, y, z, qx, qy, qz, qw)
            else:
                print(f"错误: 轨迹点 {idx} 格式不正确，需要3个值（仅位置）、6个值（欧拉角）或7个值（四元数），实际有 {len(point)} 个值")
                success = False
            
            if not success:
                # IK失败时，不更新机器人位置，继续下一个点
                continue
            
            # 步进仿真（需要多步让关节移动到目标位置）
            for _ in range(10):  # 多步仿真以确保关节到达目标
                p.stepSimulation()
            
            time.sleep(0.05)  # 增加延迟使运动更慢
    
    def get_end_effector_pose(self) -> Tuple[List[float], List[float]]:
        """
        获取当前末端执行器的位姿
        
        Returns:
            (position, orientation): 位置 [x, y, z] 和四元数 [x, y, z, w]
        """
        link_state = p.getLinkState(self.robot_id, self.end_effector_link_index)
        position = list(link_state[0])
        orientation = list(link_state[1])  # 四元数 [x, y, z, w]
        return position, orientation
    
    def print_current_pose(self):
        """打印当前末端执行器的位姿（用于调试）"""
        position, orientation = self.get_end_effector_pose()
        print(f"当前末端执行器位置: x={position[0]:.3f}, y={position[1]:.3f}, z={position[2]:.3f}")
        print(f"当前末端执行器姿态（四元数）: {orientation}")
    
    def print_all_link_positions(self):
        """打印所有链接的当前位置（用于调试和查找末端执行器）"""
        print("\n=== 所有链接当前位置 ===")
        for i in range(self.num_joints):
            try:
                link_state = p.getLinkState(self.robot_id, i)
                link_pos = link_state[0]
                joint_info = p.getJointInfo(self.robot_id, i)
                joint_name = joint_info[1].decode('utf-8') if joint_info[1] else f"joint_{i}"
                link_name = joint_info[12].decode('utf-8') if joint_info[12] else f"link_{i}"
                joint_type = joint_info[2]
                
                # 标记当前末端执行器链接
                marker = " <-- 当前末端执行器" if i == self.end_effector_link_index else ""
                
                print(f"  链接 {i:2d}: 位置=[{link_pos[0]:7.3f}, {link_pos[1]:7.3f}, {link_pos[2]:7.3f}], "
                      f"关节名={joint_name:30s}, 链接名={link_name:30s}{marker}")
            except Exception as e:
                print(f"  链接 {i:2d}: 无法获取信息 - {e}")
        print("=" * 80)
    
    def close(self):
        """关闭可视化器"""
        p.disconnect(self.client_id)
        print("可视化器已关闭")


def load_trajectory_from_file(filepath: str) -> List[Tuple]:
    """
    从文件加载轨迹数据
    
    文件格式: 每行一个轨迹点，支持两种格式：
        - 欧拉角格式: x y z roll pitch yaw (6个值，角度单位为弧度)
        - 四元数格式: x y z qx qy qz qw (7个值)
    或CSV格式: x,y,z,roll,pitch,yaw 或 x,y,z,qx,qy,qz,qw
    
    Args:
        filepath: 轨迹文件路径
    
    Returns:
        轨迹列表
    """
    trajectory = []
    
    try:
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                # 尝试解析空格分隔或逗号分隔
                if ',' in line:
                    parts = [float(x.strip()) for x in line.split(',')]
                else:
                    parts = [float(x) for x in line.split()]
                
                if len(parts) == 6:
                    # 欧拉角格式
                    trajectory.append((parts[0], parts[1], parts[2], 
                                     parts[3], parts[4], parts[5]))
                elif len(parts) == 7:
                    # 完整四元数格式
                    trajectory.append((parts[0], parts[1], parts[2], 
                                     parts[3], parts[4], parts[5], parts[6]))
                elif len(parts) >= 6:
                    # 兼容旧格式（只取前6个值，作为欧拉角）
                    print(f"警告: 行有 {len(parts)} 个值，只使用前6个作为欧拉角")
                    trajectory.append((parts[0], parts[1], parts[2], 
                                     parts[3], parts[4], parts[5]))
                else:
                    print(f"警告: 跳过无效行（只有 {len(parts)} 个值）: {line}")
        
        print(f"从文件加载了 {len(trajectory)} 个轨迹点")
        return trajectory
    
    except Exception as e:
        print(f"加载轨迹文件失败: {e}")
        return []


def create_example_trajectory() -> List[Tuple]:
    """
    创建示例轨迹（圆形路径，使用欧拉角格式）
    
    Returns:
        示例轨迹列表，格式为 (x, y, z, roll, pitch, yaw)
    """
    trajectory = []
    num_points = 100
    radius = 0.5
    height = 0.5
    
    for i in range(num_points):
        angle = 2 * np.pi * i / num_points
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        z = height
        
        # 简单的旋转（绕z轴旋转，使用欧拉角）
        roll = 0.0
        pitch = 0.0
        yaw = angle  # 绕z轴旋转角度
        
        trajectory.append((x, y, z, roll, pitch, yaw))
    
    return trajectory


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='URDF轨迹可视化工具')
    # parser.add_argument('--urdf', type=str, default='franka_description/urdfs/fr3v2_robotiq_85_gripper.urdf',
    parser.add_argument('--urdf', type=str, default='franka_description/urdfs/fr3_franka_hand.urdf',
                       help='URDF文件路径 (默认: fr3v2_robotiq_85_gripper.urdf)')
    parser.add_argument('--trajectory', type=str, default=None,
                       help='轨迹文件路径（可选，格式: x y z roll pitch yaw 或 x y z qx qy qz qw）')
    parser.add_argument('--example', action='store_true',
                       help='使用示例轨迹')
    parser.add_argument('--duration', type=float, default=20.0,
                       help='轨迹执行时长（秒，默认: 10.0）')
    parser.add_argument('--loop', action='store_true',
                       help='循环执行轨迹')
    parser.add_argument('--no-gui', action='store_true',
                       help='不显示GUI（仅用于测试）')
    parser.add_argument('--end-effector-link', type=int, default=None,
                       help='末端执行器链接索引（默认: 自动检测，Franka通常为7）')
    parser.add_argument('--ik-debug', action='store_true',
                       help='启用IK求解调试信息')
    parser.add_argument('--print-links', action='store_true',
                       help='打印所有链接位置（用于调试末端执行器链接选择）')
    parser.add_argument('--position-only', action='store_true',
                       help='仅使用位置进行IK求解（不约束姿态，通常更容易成功）')
    
    args = parser.parse_args()
    
    # 创建可视化器
    visualizer = URDFVisualizer(args.urdf, gui=not args.no_gui, 
                                end_effector_link=args.end_effector_link,
                                position_only_ik=args.position_only)
    
    # 设置调试模式
    if args.ik_debug:
        visualizer.ik_debug = True
    
    # 打印所有链接位置（如果需要）
    if args.print_links:
        visualizer.print_all_link_positions()
    
    # 加载轨迹
    if args.trajectory:
        trajectory = load_trajectory_from_file(args.trajectory)
    elif args.example:
        trajectory = create_example_trajectory()
        print("使用示例轨迹（圆形路径）")
    else:
        # 默认轨迹：使用欧拉角格式 (x, y, z, roll, pitch, yaw)
        # 注意：角度可以使用度数（绝对值>6.28会自动转换）或弧度
        # 建议的Franka工作空间范围：x: 0.2-0.6, y: -0.4-0.4, z: 0.1-0.5
        print("使用默认轨迹（欧拉角格式：x, y, z, roll, pitch, yaw）")
        print("提示：角度可以使用度数（如-90.0）或弧度（如-1.57），绝对值>6.28会自动识别为度数")
        trajectory = [
            (0.6, 0.0, 0.5, 90.0, 0.0, 0.0),  # 初始位置：机器人前方，中等高度
            (0.6, 0.1, 0.25, 90.0, 0.0, 0.0),  # 移动到右侧
            # (0.4, -0.2, 0.25, 0.0, 0.0, 0.0),  # 移动到左侧
            # (0.4, 0.0, 0.3, 0.0, 0.0, 0.0),  # 回到初始位置
        ]
    
    if len(trajectory) == 0:
        print("错误: 没有有效的轨迹数据")
        visualizer.close()
        return
    
    visualizer.load_trajectory(trajectory)
    
    # 执行轨迹
    try:
        if args.no_gui:
            # 无GUI模式，慢速执行
            visualizer.execute_trajectory(speed=0.5, loop=args.loop)
        else:
            # GUI模式，平滑执行
            visualizer.execute_trajectory_smooth(duration=args.duration, loop=args.loop)
    except KeyboardInterrupt:
        print("\n用户中断执行")
    finally:
        visualizer.close()


if __name__ == '__main__':
    main()

