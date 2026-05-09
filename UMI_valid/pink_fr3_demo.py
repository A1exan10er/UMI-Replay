#!/usr/bin/env python3
"""
Pink库 - FR3机器人轨迹跟踪演示
使用Franka FR3机器人模型进行差分逆运动学轨迹跟踪
"""

import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer
import time
import pink
from pink.tasks import FrameTask, PostureTask, JointCouplingTask
from pink import solve_ik
import os
from scipy.spatial.transform import Rotation as R

def apply_rotation_transform(quaternion):
    """
    对四元数应用旋转变换：先绕y轴旋转-90度，再绕x轴旋转180度
    
    Args:
        quaternion: 输入四元数 [x, y, z, w] 格式
        
    Returns:
        变换后的四元数 [x, y, z, w] 格式
    """
    # 创建旋转：先绕y轴-90度，再绕x轴180度
    rotation_y = R.from_euler('y', -90, degrees=True)
    rotation_x = R.from_euler('x', 180, degrees=True)
    rotation_z = R.from_euler('z', 0, degrees=True)
    
    # 组合旋转：rotation_y * rotation_x（先应用y，再应用x）
    combined_rotation = rotation_y * rotation_x * rotation_z
    # combined_rotation = R.from_euler('z', 0, degrees=True)
    # 应用组合旋转到输入四元数
    input_rotation = R.from_quat(quaternion)  # quaternion 是 [x, y, z, w]
    transformed_rotation = input_rotation * combined_rotation
    
    return transformed_rotation.as_quat()  # 返回 [x, y, z, w]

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

class PinkFR3Demo:
    def __init__(self, urdf_path):
        """初始化Pink FR3演示"""
        self.urdf_path = urdf_path
        self.model = None
        self.data = None
        self.viz = None
        self.configuration = None
        self.tasks = {}
        
    def load_robot(self):
        """加载机器人模型"""
        print(f"加载URDF: {self.urdf_path}")
        
        # 获取 package 目录（franka_description 的父目录）
        package_dir = os.path.dirname(os.path.dirname(self.urdf_path))
        print(f"Package目录: {package_dir}")
        
        # 加载URDF模型
        self.model = pin.buildModelFromUrdf(self.urdf_path)
        self.data = self.model.createData()
        
        # 保存 package 目录供后续使用
        self.package_dir = package_dir
        
        print(f"✓ 模型名称: {self.model.name}")
        print(f"✓ 自由度 (nq): {self.model.nq}")
        print(f"✓ 速度维度 (nv): {self.model.nv}")
        print(f"✓ 连杆数量: {len(self.model.names)}")
        
        return self
    
    def setup_visualization(self):
        """设置MeshCat可视化"""
        print("\n初始化MeshCat可视化器...")
        
        # 设置 ROS_PACKAGE_PATH 环境变量以解析 package:// 路径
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
            
            # 修复属性名兼容性问题
            if not hasattr(self.viz, 'display_frames'):
                self.viz.display_frames = False
            if not hasattr(self.viz, 'display_collisions'):
                self.viz.display_collisions = False
            if not hasattr(self.viz, 'display_visuals'):
                self.viz.display_visuals = True
            
            # 初始化轨迹可视化路径
            self.trajectory_paths = {
                'target': [],
                'actual': []
            }
                
            print(f"✓ MeshCat已启动")
            print(f"✓ 可视化URL: {self.viz.viewer.url()}")
            print(f"  请在浏览器中打开URL查看3D可视化")
        except Exception as e:
            print(f"警告: 可视化初始化失败: {e}")
            
        return self
    
    def initialize_configuration(self):
        """初始化机器人配置"""
        print("\n初始化机器人配置...")
        
        # 使用中性配置作为初始位置（获取完整维度）
        q0 = pin.neutral(self.model)
        
        print(f"模型自由度: {self.model.nq}")
        print(f"初始配置维度: {len(q0)}")
        
        # 对于FR3，设置一个更好的初始姿态（只修改前7个关节）
        if self.model.nq >= 7:  # 确保有足够的关节
            # FR3的一个舒适姿态
            q0[0:7] = np.array([
                0.0,      # joint1
                -0.785,   # joint2 (-45度)
                0.0,      # joint3
                -2.356,   # joint4 (-135度)
                0.0,      # joint5
                1.571,    # joint6 (90度)
                0.785     # joint7 (45度)
            ])
            # 后面的关节（夹爪）保持neutral值（固定）
        
        self.configuration = pink.Configuration(self.model, self.data, q0)
        
        if self.viz:
            self.viz.display(self.configuration.q)
            
        print(f"✓ FR3关节配置 (前7个): {self.configuration.q[0:7]}")
        print(f"✓ 夹爪关节配置 (固定): {self.configuration.q[7:]}")
        
        return self
    
    def setup_tasks(self, end_effector_frame="fr3_hand_tcp"):
        """设置IK任务"""
        print(f"\n设置IK任务...")
        print(f"末端执行器frame: {end_effector_frame}")
        
        # 检查frame是否存在
        frame_exists = False
        for frame in self.model.frames:
            if frame.name == end_effector_frame:
                frame_exists = True
                break
        
        if not frame_exists:
            print(f"警告: frame '{end_effector_frame}' 不存在")
            print("可用frames:")
            for i, frame in enumerate(self.model.frames):
                print(f"  {i}: {frame.name}")
            # 使用最后一个frame作为后备
            end_effector_frame = self.model.frames[-1].name
            print(f"使用后备frame: {end_effector_frame}")
        
        # 定义任务
        self.tasks = {
            "end_effector": FrameTask(
                end_effector_frame,
                position_cost=10.0,         # 位置跟踪权重（提高以减小误差）
                orientation_cost=0.1,       # 方向跟踪权重
            ),
            "posture": PostureTask(
                cost=1e-4,                  # 姿态正则化（降低以优先位置跟踪）
            ),
        }
        
        # 设置姿态任务目标
        self.tasks["posture"].set_target(self.configuration.q)
        
        # 设置末端执行器初始目标
        initial_transform = self.configuration.get_transform_frame_to_world(
            end_effector_frame
        )
        self.tasks["end_effector"].set_target(initial_transform)
        
        print(f"✓ 末端执行器初始位置: {initial_transform.translation}")
        
        return self
    
    def load_trajectory(self, trajectory_file, downsample=20):
        """加载并处理轨迹数据"""
        print(f"\n加载轨迹: {trajectory_file}")
        
        data = np.loadtxt(trajectory_file)
        # data = data[0:2000]
        
        print(f"原始轨迹点数: {data.shape[0]}")
        
        # 下采样
        data = data[::downsample]
        
        timestamps = data[:, 0]
        positions = data[:, 1:4]
        quaternions = data[:, 4:8]
        
        # 标准化四元数
        quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
        
        # 应用旋转变换到所有四元数
        print("应用四元数旋转变换...")
        transformed_quaternions = np.array([apply_rotation_transform(q) for q in quaternions])
        quaternions = transformed_quaternions
        
        print(f"✓ 下采样后轨迹点数: {len(timestamps)}")
        print(f"  位置范围:")
        print(f"    X: [{positions[:, 0].min():.4f}, {positions[:, 0].max():.4f}]")
        print(f"    Y: [{positions[:, 1].min():.4f}, {positions[:, 1].max():.4f}]")
        print(f"    Z: [{positions[:, 2].min():.4f}, {positions[:, 2].max():.4f}]")
        
        return timestamps, positions, quaternions
    
    def visualize_trajectory_path(self, target_positions, actual_positions=None, 
                                   target_color=[1.0, 0.0, 0.0], actual_color=[0.0, 1.0, 0.0]):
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
                        meshcat.geometry.LineBasicMaterial(color=int(target_color[0] * 0x10000 + 
                                                          target_color[1] * 0x100 + 
                                                          target_color[2]), 
                                                          linewidth=3)
                    )
                )
            
            # 绘制实际轨迹
            if actual_positions is not None and len(actual_positions) > 1:
                actual_points = np.array(actual_positions)
                self.viz.viewer["trajectory/actual"].set_object(
                    meshcat.geometry.Line(
                        meshcat.geometry.PointsGeometry(actual_points.T),
                        meshcat.geometry.LineBasicMaterial(color=int(actual_color[0] * 0x10000 + 
                                                          actual_color[1] * 0x100 + 
                                                          actual_color[2]), 
                                                          linewidth=2)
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
    
    def clear_trajectory_visualization(self):
        """清除轨迹可视化"""
        if not self.viz:
            return
        try:
            self.viz.viewer["trajectory"].delete()
        except:
            pass
    
    def execute_trajectory(self, positions, quaternions, scale=0.05, offset=None, 
                          pos_threshold=0.01, rot_threshold=5.0, max_converge_steps=20,
                          flange_to_tcp_offset=np.array([0.0, 0.0, 0.1034]),
                          output_csv=None):
        """执行轨迹跟踪（带收敛等待）
        
        Args:
            pos_threshold: 位置误差阈值（米）
            rot_threshold: 旋转误差阈值（度）
            max_converge_steps: 每个点最大收敛步数
            flange_to_tcp_offset: 法兰到TCP的偏移量（法兰局部坐标系）
            output_csv: 输出CSV文件路径，如果为None则不保存
        """
        print("\n开始轨迹跟踪（带收敛等待）...")
        
        # 获取末端执行器frame名称
        ee_frame = self.tasks["end_effector"].frame
        
        if offset is None:
            # 获取当前末端执行器位置作为偏移
            current_ee = self.configuration.get_transform_frame_to_world(ee_frame)
            offset = current_ee.translation.copy()
        
        # 获取旋转变换的逆
        rotation_inv = get_rotation_transform_inverse()
        
        dt = 0.005  # 控制周期 10ms (更小的步长，更精确)
        success_count = 0
        fail_count = 0
        
        print(f"控制周期: {dt}s")
        print(f"缩放因子: {scale}")
        print(f"偏移: {offset}")
        print(f"法兰到TCP偏移: {flange_to_tcp_offset}")
        print(f"收敛阈值: 位置 < {pos_threshold}m, 旋转 < {rot_threshold}°")
        print(f"最大收敛步数: {max_converge_steps}")
        
        # 记录轨迹位置用于可视化
        target_positions = []
        actual_positions = []
        
        # 记录关节位置
        joint_positions = []
        
        # 预先计算所有目标位置并可视化目标轨迹
        print("预计算目标轨迹...")
        for i in range(len(positions)):
            base_position = positions[i] * scale + offset
            tcp_offset_world = rotation_inv.apply(flange_to_tcp_offset)
            target_position = base_position + tcp_offset_world
            target_positions.append(target_position.copy())
        
        # 可视化目标轨迹
        self.visualize_trajectory_path(target_positions, actual_positions=None)
        print(f"✓ 已可视化目标轨迹 ({len(target_positions)} 个点)")
        
        for i in range(len(positions)):
            # 准备目标变换
            base_position = positions[i] * scale + offset
            target_quat = quaternions[i]
            
            # 将法兰偏移量从局部坐标系转换到世界坐标系
            # 使用旋转变换的逆
            tcp_offset_world = rotation_inv.apply(flange_to_tcp_offset)
            target_position = base_position + tcp_offset_world
            
            # 创建旋转矩阵
            qx, qy, qz, qw = target_quat
            R = pin.Quaternion(qw, qx, qy, qz).toRotationMatrix()
            
            # 创建SE3变换
            target_se3 = pin.SE3(R, target_position)
            
            # 更新任务目标
            self.tasks["end_effector"].set_target(target_se3)
            
            # 等待收敛到目标
            converged = False
            converge_step = 0
            
            while not converged and converge_step < max_converge_steps:
                try:
                    # 求解IK
                    velocity = solve_ik(
                        self.configuration,
                        list(self.tasks.values()),
                        dt,
                        solver="quadprog",
                        damping=1e-3
                    )
                    
                    # 只更新前7个关节（FR3）
                    if len(velocity) > 7:
                        velocity[7:] = 0.0
                    
                    # 积分配置
                    self.configuration.integrate_inplace(velocity, dt)
                    
                    # 更新可视化
                    if self.viz:
                        self.viz.display(self.configuration.q)
                    
                    # 计算当前误差
                    current_ee = self.configuration.get_transform_frame_to_world(ee_frame)
                    pos_error = np.linalg.norm(current_ee.translation - target_position)
                    
                    R_error = target_se3.rotation.T @ current_ee.rotation
                    rotation_error_vec = pin.log3(R_error)
                    rot_error = np.linalg.norm(rotation_error_vec) * 180.0 / np.pi
                    
                    # 检查是否收敛
                    if pos_error < pos_threshold and rot_error < rot_threshold:
                        converged = True
                        success_count += 1
                        # 记录实际位置
                        actual_positions.append(current_ee.translation.copy())
                        # 记录关节位置
                        joint_positions.append(self.configuration.q.copy())
                        # 更新实际轨迹可视化（每10个点更新一次以提高性能）
                        if len(actual_positions) % 10 == 0 or i == len(positions) - 1:
                            self.visualize_trajectory_path(target_positions[:i+1], actual_positions)
                        print(f"  ✓ 点 {i+1}/{len(positions)} 收敛 | "
                              f"步数: {converge_step+1} | "
                              f"位置误差: {pos_error:.4f}m | 旋转误差: {rot_error:.2f}°")
                    
                    converge_step += 1
                    time.sleep(dt * 0.5)  # 收敛过程加速
                    
                except Exception as e:
                    if converge_step == 0:  # 只在第一次失败时打印
                        print(f"  警告: 点 {i+1} IK求解失败: {e}")
                    break
            
            # 如果未收敛，打印警告
            if not converged:
                fail_count += 1
                current_ee = self.configuration.get_transform_frame_to_world(ee_frame)
                pos_error = np.linalg.norm(current_ee.translation - target_position)
                R_error = target_se3.rotation.T @ current_ee.rotation
                rotation_error_vec = pin.log3(R_error)
                rot_error = np.linalg.norm(rotation_error_vec) * 180.0 / np.pi
                # 即使未收敛也记录实际位置
                actual_positions.append(current_ee.translation.copy())
                # 记录关节位置
                joint_positions.append(self.configuration.q.copy())
                
                print(f"  ✗ 点 {i+1}/{len(positions)} 未收敛 | "
                      f"步数: {converge_step} | "
                      f"位置误差: {pos_error:.4f}m | 旋转误差: {rot_error:.2f}°")
        
        # 最终更新实际轨迹可视化
        if len(actual_positions) > 0:
            self.visualize_trajectory_path(target_positions, actual_positions)
            print(f"✓ 已可视化实际轨迹 ({len(actual_positions)} 个点)")
        
        # 保存关节位置到CSV文件
        if output_csv and len(joint_positions) > 0:
            try:
                joint_array = np.array(joint_positions)
                # 创建表头
                header = ','.join([f'joint_{i+1}' for i in range(joint_array.shape[1])])
                # 保存到CSV
                np.savetxt(output_csv, joint_array, delimiter=',', header=header, comments='', fmt='%.6f')
                print(f"\n✓ 关节位置已保存到: {output_csv}")
                print(f"  共 {len(joint_positions)} 个轨迹点，{joint_array.shape[1]} 个关节")
            except Exception as e:
                print(f"警告: 保存关节位置到CSV失败: {e}")
        
        print(f"\n✓ 轨迹跟踪完成!")
        print(f"  收敛: {success_count}/{len(positions)}")
        print(f"  未收敛: {fail_count}/{len(positions)}")
        print(f"  最终关节配置: {self.configuration.q}")
        
        return self
    
    def keep_alive(self, loop_callback=None, loop_interval=3.0):
        """保持可视化窗口打开，可选循环执行回调函数"""
        if self.viz:
            print(f"\n可视化URL: {self.viz.viewer.url()}")
            if loop_callback:
                print(f"循环播放已启用，每{loop_interval}秒重复一次")
            print("按 Ctrl+C 退出...")
            
            try:
                while True:
                    if loop_callback:
                        loop_callback()
                        time.sleep(loop_interval)
                    else:
                        time.sleep(1)
            except KeyboardInterrupt:
                print("\n程序退出")

def main():
    print("=" * 70)
    print(" Pink库 - FR3机器人轨迹跟踪演示")
    print("=" * 70)
    
    # URDF路径
    urdf_path = "./franka_description/urdfs/fr3v2_robotiq_85_gripper_limit.urdf"
    trajectory_file = "./merged_trajectory.txt"
    
    # 创建演示实例
    demo = PinkFR3Demo(urdf_path)
    
    # 执行演示流程
    demo.load_robot() \
        .setup_visualization() \
        .initialize_configuration() \
        .setup_tasks(end_effector_frame="fr3v2_link8")  # Robotiq gripper的TCP

    time.sleep(2)  # 等待可视化初始化
    
    # 加载轨迹
    timestamps, positions, quaternions = demo.load_trajectory(
        trajectory_file,
        downsample=1
    )
    print(positions)
    
    # 保存初始配置用于循环重置
    initial_q = demo.configuration.q.copy()
    
    # 准备轨迹参数
    traj_positions = positions[:]  # 只使用前50个点进行演示
    traj_quaternions = quaternions[:]
    traj_scale = 1.0    # 缩放到合适的工作空间
    traj_offset = np.array([0.15, -0.2, 0.24])  # 机器人前方
    
    # CSV输出文件路径
    output_csv = "/home/ubuntu/Documents/fastumi-valid/joint_positions.csv"
    
    # 定义循环播放函数
    def loop_trajectory():
        print("\n" + "="*50)
        print("重新播放轨迹...")
        print("="*50)
        
        # 清除之前的轨迹可视化
        demo.clear_trajectory_visualization()
        
        # 重置到初始配置（创建新的Configuration对象）
        demo.configuration = pink.Configuration(demo.model, demo.data, initial_q.copy())
        
        # 更新姿态任务目标
        demo.tasks["posture"].set_target(demo.configuration.q)
        
        # 显示初始姿态
        if demo.viz:
            demo.viz.display(demo.configuration.q)
        time.sleep(2)  # 暂停2秒显示初始姿态
        
        # 执行轨迹
        demo.execute_trajectory(
            traj_positions,
            traj_quaternions,
            scale=traj_scale,
            offset=traj_offset
        )
    
    # 首次执行轨迹
    demo.execute_trajectory(
        traj_positions,
        traj_quaternions,
        scale=traj_scale,
        offset=traj_offset,
        output_csv=output_csv
    )
    
    # 保持可视化并循环播放
    demo.keep_alive(loop_callback=loop_trajectory, loop_interval=5.0)

if __name__ == "__main__":
    main()

