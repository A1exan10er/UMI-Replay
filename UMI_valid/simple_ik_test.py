#!/usr/bin/env python3
"""
简单的IK测试脚本 - 直接测试单个目标位置
"""

from urdf_visualizer import URDFVisualizer
import time

def test_single_position():
    """测试单个目标位置"""
    print("="*60)
    print("简单IK测试 - 使用保守的目标位置")
    print("="*60)
    
    visualizer = URDFVisualizer(
        'franka_description/urdfs/fr3_franka_hand.urdf',
        gui=True,  # 使用GUI观察
        position_only_ik=True  # 使用仅位置IK
    )
    
    # 打印初始状态
    print("\n初始状态:")
    visualizer.print_current_pose()
    
    # 测试一个非常保守的目标位置（更接近机器人）
    test_positions = [
        (0.3, 0.0, 0.4),   # 非常保守
        (0.4, 0.0, 0.4),   # 稍远一点
        (0.5, 0.0, 0.4),   # 更远
    ]
    
    for i, (x, y, z) in enumerate(test_positions):
        print(f"\n{'='*60}")
        print(f"测试位置 {i+1}/{len(test_positions)}: ({x}, {y}, {z})")
        print(f"{'='*60}")
        
        # 使用仅位置IK
        print(f"正在求解IK...")
        success = visualizer.set_end_effector_position_only(x, y, z)
        
        if success:
            print(f"✓ IK求解返回成功")
            
            # 等待足够长的时间让关节移动
            print("等待关节移动到目标位置...")
            for step in range(500):  # 增加到500步
                visualizer.robot_id  # 确保visualizer可用
                import pybullet as p
                p.stepSimulation()
                if step % 100 == 0:
                    print(f"  仿真步数: {step}/500")
                time.sleep(0.002)
            
            # 检查最终位置
            actual_pos, _ = visualizer.get_end_effector_pose()
            import numpy as np
            error = np.linalg.norm(np.array(actual_pos) - np.array([x, y, z]))
            
            print(f"\n最终结果:")
            print(f"  目标位置: [{x:.3f}, {y:.3f}, {z:.3f}]")
            print(f"  实际位置: [{actual_pos[0]:.3f}, {actual_pos[1]:.3f}, {actual_pos[2]:.3f}]")
            print(f"  位置误差: {error:.4f} m")
            
            if error < 0.05:
                print(f"  ✓✓✓ 成功！误差 < 5cm")
            elif error < 0.1:
                print(f"  ✓ 可接受，误差 < 10cm")
            else:
                print(f"  ✗ 误差较大")
            
            print(f"\n等待3秒观察...")
            time.sleep(3)
        else:
            print(f"✗ IK求解失败")
            time.sleep(2)
    
    print(f"\n{'='*60}")
    print("测试完成！")
    print(f"{'='*60}")
    
    visualizer.close()

if __name__ == '__main__':
    test_single_position()

