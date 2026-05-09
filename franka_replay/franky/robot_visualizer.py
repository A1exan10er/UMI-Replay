#!/usr/bin/env python3
"""
机器人可视化类 - 基于MeshCat的3D可视化工具
"""

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer
import os
import time


class RobotVisualizer:
    """机器人可视化器"""
    
    def __init__(self, model, urdf_path, package_dir=None):
        """初始化可视化器
        
        Args:
            model: Pinocchio 模型
            urdf_path: URDF文件路径
            package_dir: ROS package 目录路径
        """
        self.model = model
        self.urdf_path = urdf_path
        self.viz = None
        
        if package_dir is None:
            package_dir = os.path.dirname(os.path.dirname(urdf_path))
        self.package_dir = package_dir
        
        # 初始化可视化
        self._initialize_meshcat()
        
        print(f"✓ RobotVisualizer 初始化完成")
    
    def _initialize_meshcat(self):
        """初始化MeshCat可视化"""
        print("初始化MeshCat可视化器...")
        
        # 设置 ROS_PACKAGE_PATH
        os.environ['ROS_PACKAGE_PATH'] = self.package_dir
        
        # 加载视觉和碰撞模型
        try:
            collision_model = pin.buildGeomFromUrdf(
                self.model, self.urdf_path, pin.GeometryType.COLLISION
            )
            visual_model = pin.buildGeomFromUrdf(
                self.model, self.urdf_path, pin.GeometryType.VISUAL
            )
            print(f"✓ 加载了 {len(visual_model.geometryObjects)} 个视觉几何体")
        except Exception as e:
            print(f"警告: 无法加载几何模型: {e}")
            collision_model = pin.GeometryModel()
            visual_model = pin.GeometryModel()
        
        self.viz = MeshcatVisualizer(
            self.model,
            collision_model=collision_model,
            visual_model=visual_model
        )
        
        try:
            self.viz.initViewer(open=True)
            self.viz.loadViewerModel()
            
            # 修复属性名兼容性
            if not hasattr(self.viz, 'display_frames'):
                self.viz.display_frames = False
            if not hasattr(self.viz, 'display_collisions'):
                self.viz.display_collisions = False
            if not hasattr(self.viz, 'display_visuals'):
                self.viz.display_visuals = True
            
            print(f"✓ MeshCat已启动")
            print(f"✓ 可视化URL: {self.viz.viewer.url()}")
        except Exception as e:
            print(f"警告: 可视化初始化失败: {e}")
    
    def display(self, q):
        """显示机器人在指定关节配置下的状态
        
        Args:
            q: 关节配置 np.array
        """
        if self.viz:
            self.viz.display(q)
    
    def visualize_trajectory_path(self, target_positions, actual_positions=None,
                                   target_color=[1.0, 0.0, 0.0], 
                                   actual_color=[0.0, 1.0, 0.0]):
        """在MeshCat中可视化轨迹路径
        
        Args:
            target_positions: 目标位置列表 (N, 3)
            actual_positions: 实际位置列表 (N, 3)，可选
            target_color: 目标轨迹颜色 [R, G, B]
            actual_color: 实际轨迹颜色 [R, G, B]
        """
        if not self.viz:
            return
        
        try:
            import meshcat
            
            # 绘制目标轨迹
            if len(target_positions) > 1:
                target_points = np.array(target_positions)
                self.viz.viewer["trajectory/target"].set_object(
                    meshcat.geometry.Line(
                        meshcat.geometry.PointsGeometry(target_points.T),
                        meshcat.geometry.LineBasicMaterial(
                            color=int(target_color[0] * 0x10000 + 
                                    target_color[1] * 0x100 + 
                                    target_color[2]),
                            linewidth=3
                        )
                    )
                )
            
            # 绘制实际轨迹
            if actual_positions is not None and len(actual_positions) > 1:
                actual_points = np.array(actual_positions)
                self.viz.viewer["trajectory/actual"].set_object(
                    meshcat.geometry.Line(
                        meshcat.geometry.PointsGeometry(actual_points.T),
                        meshcat.geometry.LineBasicMaterial(
                            color=int(actual_color[0] * 0x10000 + 
                                    actual_color[1] * 0x100 + 
                                    actual_color[2]),
                            linewidth=2
                        )
                    )
                )
            
            # 添加起始点标记
            if len(target_positions) > 0:
                start_point = target_positions[0]
                transform = np.eye(4)
                transform[:3, 3] = start_point
                self.viz.viewer["trajectory/start"].set_object(
                    meshcat.geometry.Sphere(0.01),
                    meshcat.geometry.MeshLambertMaterial(color=0x00ff00)
                )
                self.viz.viewer["trajectory/start"].set_transform(transform)
            
            # 添加结束点标记
            if len(target_positions) > 0:
                end_point = target_positions[-1]
                transform = np.eye(4)
                transform[:3, 3] = end_point
                self.viz.viewer["trajectory/end"].set_object(
                    meshcat.geometry.Sphere(0.01),
                    meshcat.geometry.MeshLambertMaterial(color=0xff0000)
                )
                self.viz.viewer["trajectory/end"].set_transform(transform)
                
        except ImportError:
            print("警告: 无法导入meshcat，跳过轨迹可视化")
        except Exception as e:
            print(f"警告: 轨迹可视化失败: {e}")
    
    def clear_trajectory(self):
        """清除轨迹可视化"""
        if not self.viz:
            return
        try:
            self.viz.viewer["trajectory"].delete()
        except:
            pass
    
    def animate_trajectory(self, joint_trajectory, dt=0.05, loop=False):
        """动画播放关节轨迹
        
        Args:
            joint_trajectory: 关节轨迹列表 [q1, q2, ...]
            dt: 每帧间隔时间（秒）
            loop: 是否循环播放
        """
        if not self.viz:
            return
        
        print(f"播放轨迹动画 ({len(joint_trajectory)} 帧)...")
        
        try:
            while True:
                for i, q in enumerate(joint_trajectory):
                    self.display(q)
                    time.sleep(dt)
                    
                    if (i + 1) % 50 == 0:
                        print(f"  播放进度: {i+1}/{len(joint_trajectory)}")
                
                print("✓ 动画播放完成")
                
                if not loop:
                    break
                else:
                    print("循环播放...")
                    time.sleep(1.0)
                    
        except KeyboardInterrupt:
            print("\n动画播放中断")
    
    def visualize_tcp_trajectory(self, ik_solver, joint_trajectory, 
                                 end_effector_frame=None):
        """根据关节轨迹计算并可视化TCP轨迹
        
        Args:
            ik_solver: IKSolver实例（用于前向运动学计算）
            joint_trajectory: 关节轨迹列表
            end_effector_frame: 末端执行器frame名称
        """
        if end_effector_frame is None:
            end_effector_frame = ik_solver.end_effector_frame
        
        tcp_positions = []
        for q in joint_trajectory:
            # 更新配置
            pin.forwardKinematics(ik_solver.model, ik_solver.data, q)
            pin.updateFramePlacements(ik_solver.model, ik_solver.data)
            
            # 获取TCP位置
            frame_id = ik_solver.model.getFrameId(end_effector_frame)
            tcp_pose = ik_solver.data.oMf[frame_id]
            tcp_positions.append(tcp_pose.translation.copy())
        
        # 可视化
        self.visualize_trajectory_path(tcp_positions)
        print(f"✓ 已可视化TCP轨迹 ({len(tcp_positions)} 个点)")
    
    def keep_alive(self, message="按 Ctrl+C 退出..."):
        """保持可视化窗口打开
        
        Args:
            message: 显示的提示信息
        """
        if self.viz:
            print(f"\n可视化URL: {self.viz.viewer.url()}")
            print(message)
            
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\n程序退出")
    
    def get_viewer_url(self):
        """获取可视化器URL
        
        Returns:
            str: MeshCat viewer URL
        """
        if self.viz:
            return self.viz.viewer.url()
        return None
