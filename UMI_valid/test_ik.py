#!/usr/bin/env python3
"""
IK求解测试脚本
用于快速测试不同的IK配置和目标位置
"""

from urdf_visualizer import URDFVisualizer
import time

def test_position_only_ik():
    """测试仅位置IK（推荐）"""
    print("\n" + "="*60)
    print("测试1: 仅位置IK (不约束姿态)")
    print("="*60)
    
    visualizer = URDFVisualizer(
        'franka_description/urdfs/fr3_franka_hand.urdf',
        gui=True,
        position_only_ik=True
    )
    
    # 打印所有链接位置
    visualizer.print_all_link_positions()
    
    # 测试几个不同的目标位置
    test_positions = [
        (0.3, 0.0, 0.3),   # 保守位置
        (0.4, 0.0, 0.3),   # 稍远
        (0.4, 0.1, 0.3),   # 右侧
        (0.4, -0.1, 0.3),  # 左侧
    ]
    
    for i, (x, y, z) in enumerate(test_positions):
        print(f"\n--- 测试位置 {i+1}: ({x}, {y}, {z}) ---")
        success = visualizer.set_end_effector_position_only(x, y, z)
        if success:
            print(f"✓ 位置 {i+1} 成功")
        else:
            print(f"✗ 位置 {i+1} 失败")
        time.sleep(2)  # 等待观察
    
    visualizer.close()

def test_full_pose_ik():
    """测试完整位姿IK（位置+姿态）"""
    print("\n" + "="*60)
    print("测试2: 完整位姿IK (位置+姿态)")
    print("="*60)
    
    visualizer = URDFVisualizer(
        'franka_description/urdfs/fr3_franka_hand.urdf',
        gui=True,
        position_only_ik=False
    )
    
    # 测试几个不同的目标位姿（欧拉角格式）
    test_poses = [
        (0.3, 0.0, 0.3, 0.0, 0.0, 0.0),      # 保守位置，0度旋转
        (0.4, 0.0, 0.3, 0.0, 0.0, 0.0),      # 稍远
        (0.4, 0.1, 0.3, 0.0, 0.0, 45.0),     # 右侧，旋转45度
    ]
    
    for i, (x, y, z, roll, pitch, yaw) in enumerate(test_poses):
        print(f"\n--- 测试位姿 {i+1}: 位置=({x}, {y}, {z}), 姿态=({roll}, {pitch}, {yaw}) ---")
        quat = visualizer.euler_to_quaternion(roll, pitch, yaw)
        success = visualizer.set_end_effector_pose(x, y, z, quat[0], quat[1], quat[2], quat[3])
        if success:
            print(f"✓ 位姿 {i+1} 成功")
        else:
            print(f"✗ 位姿 {i+1} 失败")
        time.sleep(2)  # 等待观察
    
    visualizer.close()

def test_different_end_effector_links():
    """测试不同的末端执行器链接索引"""
    print("\n" + "="*60)
    print("测试3: 不同的末端执行器链接索引")
    print("="*60)
    
    # 尝试几个常见的链接索引
    test_links = [7, 8, 9, 10]  # Franka通常在7-10之间
    target_pos = (0.4, 0.0, 0.3)
    
    for link_idx in test_links:
        print(f"\n--- 测试链接索引 {link_idx} ---")
        try:
            visualizer = URDFVisualizer(
                'franka_description/urdfs/fr3_franka_hand.urdf',
                gui=True,
                end_effector_link=link_idx,
                position_only_ik=True
            )
            
            print(f"当前末端执行器链接: {visualizer.end_effector_link_index}")
            success = visualizer.set_end_effector_position_only(*target_pos)
            
            if success:
                print(f"✓ 链接 {link_idx} 成功到达目标位置")
            else:
                print(f"✗ 链接 {link_idx} 失败")
            
            time.sleep(2)
            visualizer.close()
        except Exception as e:
            print(f"✗ 链接 {link_idx} 出错: {e}")

def test_workspace_limits():
    """测试工作空间边界"""
    print("\n" + "="*60)
    print("测试4: 工作空间边界测试")
    print("="*60)
    
    visualizer = URDFVisualizer(
        'franka_description/urdfs/fr3_franka_hand.urdf',
        gui=True,
        position_only_ik=True
    )
    
    # 测试不同距离
    test_positions = [
        (0.2, 0.0, 0.3),   # 很近
        (0.3, 0.0, 0.3),   # 近
        (0.4, 0.0, 0.3),   # 中等
        (0.5, 0.0, 0.3),   # 远
        (0.6, 0.0, 0.3),   # 很远（可能超出范围）
        (0.7, 0.0, 0.3),   # 非常远（很可能失败）
    ]
    
    results = []
    for i, (x, y, z) in enumerate(test_positions):
        print(f"\n--- 测试距离 {x}m ---")
        success = visualizer.set_end_effector_position_only(x, y, z)
        results.append((x, success))
        time.sleep(1.5)
    
    print("\n" + "="*60)
    print("工作空间测试结果:")
    print("="*60)
    for x, success in results:
        status = "✓ 成功" if success else "✗ 失败"
        print(f"  距离 {x}m: {status}")
    
    visualizer.close()

def main():
    """主测试函数"""
    print("""
╔════════════════════════════════════════════════════════════╗
║          IK求解测试脚本                                     ║
║                                                             ║
║  本脚本将测试不同的IK配置以找到最佳设置                      ║
╚════════════════════════════════════════════════════════════╝
    """)
    
    tests = [
        ("1", "仅位置IK测试 (推荐)", test_position_only_ik),
        ("2", "完整位姿IK测试", test_full_pose_ik),
        ("3", "不同末端执行器链接测试", test_different_end_effector_links),
        ("4", "工作空间边界测试", test_workspace_limits),
        ("5", "运行所有测试", None),
    ]
    
    print("请选择要运行的测试:")
    for num, name, _ in tests:
        print(f"  {num}. {name}")
    print()
    
    choice = input("输入选择 (1-5) [默认: 1]: ").strip() or "1"
    
    try:
        if choice == "5":
            # 运行所有测试
            for num, name, test_func in tests[:-1]:
                if test_func:
                    test_func()
                    print("\n按Enter继续下一个测试...")
                    input()
        else:
            # 运行选定的测试
            test_idx = int(choice) - 1
            if 0 <= test_idx < len(tests) - 1:
                _, name, test_func = tests[test_idx]
                if test_func:
                    test_func()
            else:
                print("无效的选择")
    except KeyboardInterrupt:
        print("\n\n测试被用户中断")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n测试完成!")

if __name__ == '__main__':
    main()

