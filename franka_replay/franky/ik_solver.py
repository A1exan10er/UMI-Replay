#!/usr/bin/env python3
"""
IK求解器 - 基于Pink库的逆运动学求解工具类
"""

import numpy as np
import pinocchio as pin
import pink
from pink.tasks import FrameTask, PostureTask
from pink import solve_ik


class IKSolver:
    """逆运动学求解器"""
    
    def __init__(self, model, data, end_effector_frame="fr3_hand_tcp", 
                 initial_q=None, dt=0.005):
        """初始化IK求解器
        
        Args:
            model: Pinocchio 模型
            data: Pinocchio 数据
            end_effector_frame: 末端执行器frame名称
            initial_q: 初始关节配置
            dt: 控制周期（秒）
        """
        self.model = model
        self.data = data
        self.end_effector_frame = end_effector_frame
        self.dt = dt
        
        # 初始化配置
        if initial_q is None:
            initial_q = pin.neutral(model)
            # FR3 的舒适姿态
            if model.nq >= 7:
                initial_q[0:7] = np.array([
                    0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785
                ])
        
        self.initial_q = initial_q.copy()
        self.configuration = pink.Configuration(model, data, initial_q.copy())
        
        # 设置IK任务
        self._setup_tasks()
        
        print(f"✓ IKSolver 初始化完成")
        print(f"  末端执行器: {end_effector_frame}")
        print(f"  控制周期: {dt}s")
    
    def _setup_tasks(self):
        """设置IK任务"""
        self.tasks = {
            "end_effector": FrameTask(
                self.end_effector_frame,
                position_cost=10.0,
                orientation_cost=0.1,
            ),
            "posture": PostureTask(
                cost=1e-4,
            ),
        }
        
        # 设置姿态任务目标
        self.tasks["posture"].set_target(self.configuration.q)
        
        # 设置末端执行器初始目标
        initial_transform = self.configuration.get_transform_frame_to_world(
            self.end_effector_frame
        )
        self.tasks["end_effector"].set_target(initial_transform)
    
    def reset_configuration(self, q=None):
        """重置机器人配置
        
        Args:
            q: 目标关节配置，如果为None则使用初始配置
        """
        if q is None:
            q = self.initial_q.copy()
        self.configuration = pink.Configuration(self.model, self.data, q.copy())
        self.tasks["posture"].set_target(self.configuration.q)
    
    def _solve_ik_step(self):
        """执行一次IK求解步骤
        
        Returns:
            bool: 求解是否成功
        """
        try:
            velocity = solve_ik(
                self.configuration,
                list(self.tasks.values()),
                self.dt,
                solver="quadprog",
                damping=1e-3
            )
            
            # 只更新前7个关节（FR3）
            if len(velocity) > 7:
                velocity[7:] = 0.0
            
            # 积分配置
            self.configuration.integrate_inplace(velocity, self.dt)
            
            return True
        except Exception as e:
            return False
    
    def _compute_error(self, target_se3):
        """计算当前位置与目标的误差
        
        Args:
            target_se3: 目标SE3变换
            
        Returns:
            tuple: (位置误差(m), 旋转误差(度))
        """
        current_ee = self.configuration.get_transform_frame_to_world(
            self.end_effector_frame
        )
        
        # 位置误差
        pos_error = np.linalg.norm(current_ee.translation - target_se3.translation)
        
        # 旋转误差
        R_error = target_se3.rotation.T @ current_ee.rotation
        rotation_error_vec = pin.log3(R_error)
        rot_error = np.linalg.norm(rotation_error_vec) * 180.0 / np.pi
        
        return pos_error, rot_error
    
    def solve_single_point(self, current_state, target_pose, 
                          pos_threshold=0.01, rot_threshold=5.0, 
                          max_steps=20, verbose=False):
        """求解单个目标点（返回收敛后的关节位置）
        
        Args:
            current_state: 当前状态，可以是:
                - joint_position: np.array shape (nq,)
                - tcp_pose: pin.SE3 对象
            target_pose: 目标TCP位姿 (position, quaternion)
                - position: np.array shape (3,)
                - quaternion: np.array shape (4,) [x, y, z, w]
            pos_threshold: 位置误差阈值（米）
            rot_threshold: 旋转误差阈值（度）
            max_steps: 最大收敛步数
            verbose: 是否打印详细信息
            
        Returns:
            tuple: (joint_position, converged, pos_error, rot_error)
                - joint_position: 收敛后的关节位置 np.array
                - converged: 是否收敛 bool
                - pos_error: 最终位置误差 float
                - rot_error: 最终旋转误差 float
        """
        # 设置当前状态
        if isinstance(current_state, np.ndarray):
            # 输入是关节位置
            self.reset_configuration(current_state)
        elif isinstance(current_state, pin.SE3):
            # 输入是TCP位姿，保持当前配置不变
            pass
        
        # 解析目标位姿
        position, quaternion = target_pose
        qx, qy, qz, qw = quaternion
        R = pin.Quaternion(qw, qx, qy, qz).toRotationMatrix()
        target_se3 = pin.SE3(R, position)
        
        # 更新任务目标
        self.tasks["end_effector"].set_target(target_se3)
        
        # 迭代求解直到收敛
        converged = False
        for step in range(max_steps):
            # 执行一次IK求解
            success = self._solve_ik_step()
            if not success:
                break
            
            # 计算误差
            pos_error, rot_error = self._compute_error(target_se3)
            
            # 检查收敛
            if pos_error < pos_threshold and rot_error < rot_threshold:
                converged = True
                if verbose:
                    print(f"  ✓ 收敛 | 步数: {step+1} | "
                          f"位置误差: {pos_error:.4f}m | 旋转误差: {rot_error:.2f}°")
                break
        
        if not converged and verbose:
            pos_error, rot_error = self._compute_error(target_se3)
            print(f"  ✗ 未收敛 | 步数: {max_steps} | "
                  f"位置误差: {pos_error:.4f}m | 旋转误差: {rot_error:.2f}°")
        
        return self.configuration.q.copy(), converged, pos_error, rot_error
    
    def solve_single_step(self, current_state, target_pose,
                         pos_threshold=0.01, rot_threshold=5.0,
                         max_steps=20, verbose=False):
        """求解单步（返回收敛过程的完整轨迹）
        
        Args:
            参数同 solve_single_point
            
        Returns:
            tuple: (joint_trajectory, converged, errors)
                - joint_trajectory: 关节轨迹列表 [q1, q2, ...]
                - converged: 是否收敛 bool
                - errors: 误差列表 [(pos_err1, rot_err1), ...]
        """
        # 设置当前状态
        if isinstance(current_state, np.ndarray):
            self.reset_configuration(current_state)
        
        # 解析目标位姿
        position, quaternion = target_pose
        qx, qy, qz, qw = quaternion
        R = pin.Quaternion(qw, qx, qy, qz).toRotationMatrix()
        target_se3 = pin.SE3(R, position)
        
        # 更新任务目标
        self.tasks["end_effector"].set_target(target_se3)
        
        # 记录轨迹
        joint_trajectory = []
        errors = []
        converged = False
        
        for step in range(max_steps):
            # 执行一次IK求解
            success = self._solve_ik_step()
            if not success:
                break
            
            # 记录当前配置
            joint_trajectory.append(self.configuration.q.copy())
            
            # 计算误差
            pos_error, rot_error = self._compute_error(target_se3)
            errors.append((pos_error, rot_error))
            
            # 检查收敛
            if pos_error < pos_threshold and rot_error < rot_threshold:
                converged = True
                if verbose:
                    print(f"  ✓ 收敛 | 步数: {step+1} | "
                          f"位置误差: {pos_error:.4f}m | 旋转误差: {rot_error:.2f}°")
                break
        
        if not converged and verbose:
            print(f"  ✗ 未收敛 | 步数: {len(joint_trajectory)} | "
                  f"位置误差: {errors[-1][0]:.4f}m | 旋转误差: {errors[-1][1]:.2f}°")
        
        return joint_trajectory, converged, errors
    
    def solve_trajectory(self, tcp_trajectory, 
                        pos_threshold=0.01, rot_threshold=5.0,
                        max_steps=20, reset_each_point=False,
                        verbose=True):
        """求解TCP轨迹，返回关节轨迹
        
        Args:
            tcp_trajectory: TCP轨迹列表 [(position, quaternion), ...]
                - position: np.array shape (3,)
                - quaternion: np.array shape (4,) [x, y, z, w]
            pos_threshold: 位置误差阈值（米）
            rot_threshold: 旋转误差阈值（度）
            max_steps: 每个点的最大收敛步数
            reset_each_point: 是否每个点都重置到初始配置（否则连续求解）
            verbose: 是否打印详细信息
            
        Returns:
            dict: {
                'joint_positions': 关节位置列表 [q1, q2, ...],
                'converged_flags': 收敛标志列表 [True, False, ...],
                'errors': 误差列表 [(pos_err, rot_err), ...],
                'success_rate': 收敛成功率
            }
        """
        if verbose:
            print(f"\n开始求解轨迹 ({len(tcp_trajectory)} 个点)...")
        
        joint_positions = []
        converged_flags = []
        errors = []
        
        for i, target_pose in enumerate(tcp_trajectory):
            # 如果需要，重置到初始配置
            if reset_each_point and i > 0:
                self.reset_configuration()
            
            # 求解当前点
            current_state = self.configuration.q.copy()
            q, converged, pos_err, rot_err = self.solve_single_point(
                current_state, target_pose,
                pos_threshold, rot_threshold, max_steps,
                verbose=False
            )
            
            joint_positions.append(q)
            converged_flags.append(converged)
            errors.append((pos_err, rot_err))
            
            if verbose and (i + 1) % 10 == 0:
                success_rate = sum(converged_flags) / len(converged_flags) * 100
                print(f"  进度: {i+1}/{len(tcp_trajectory)} | "
                      f"收敛率: {success_rate:.1f}%")
        
        success_count = sum(converged_flags)
        success_rate = success_count / len(tcp_trajectory) * 100
        
        if verbose:
            print(f"✓ 轨迹求解完成!")
            print(f"  收敛: {success_count}/{len(tcp_trajectory)} ({success_rate:.1f}%)")
        
        return {
            'joint_positions': joint_positions,
            'converged_flags': converged_flags,
            'errors': errors,
            'success_rate': success_rate
        }
    
    def get_current_tcp_pose(self):
        """获取当前TCP位姿
        
        Returns:
            pin.SE3: 当前TCP的SE3变换
        """
        return self.configuration.get_transform_frame_to_world(
            self.end_effector_frame
        )
    
    def get_current_joint_position(self):
        """获取当前关节位置
        
        Returns:
            np.array: 当前关节配置
        """
        return self.configuration.q.copy()
