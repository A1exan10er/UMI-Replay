import os
import json
import numpy as np
import pandas as pd
import h5py
from pathlib import Path
import sys

# 添加当前目录到路径，以便导入 convert_gripper_width
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

# 确保 convert_gripper_width 能找到配置文件
# 临时修改工作目录到脚本所在目录
original_cwd = os.getcwd()
os.chdir(script_dir)

from convert_gripper_width import get_gripper_width_raw_from_video

# 恢复原始工作目录（在函数中会再次设置）


def load_video_timestamps(csv_path: str) -> np.ndarray:
    """
    从 video_timestamps.csv 加载时间戳。
    返回时间戳数组，索引对应帧号。
    """
    df = pd.read_csv(csv_path)
    timestamps = df['Timestamp'].values
    return timestamps


def load_trajectory_actions(csv_path: str) -> tuple:
    """
    从 trajectory.csv 加载动作和时间戳。
    返回 (actions, timestamps)，其中 actions 是 (N, 7) 数组 [x, y, z, qx, qy, qz, qw]
    """
    df = pd.read_csv(csv_path)
    timestamps = df['Timestamp'].values
    
    # 提取位置和四元数
    actions = np.column_stack([
        df['Pos X'].values,
        df['Pos Y'].values,
        df['Pos Z'].values,
        df['Q_X'].values,
        df['Q_Y'].values,
        df['Q_Z'].values,
        df['Q_W'].values
    ])
    
    return actions, timestamps


def interpolate_action_at_timestamp(actions: np.ndarray, action_timestamps: np.ndarray, 
                                   target_timestamp: float) -> np.ndarray:
    """
    在给定时间戳处插值动作。
    使用线性插值。
    """
    # 找到最近的索引
    idx = np.searchsorted(action_timestamps, target_timestamp)
    
    if idx == 0:
        return actions[0]
    elif idx >= len(actions):
        return actions[-1]
    else:
        # 线性插值
        t1 = action_timestamps[idx - 1]
        t2 = action_timestamps[idx]
        alpha = (target_timestamp - t1) / (t2 - t1) if t2 != t1 else 0.0
        return actions[idx - 1] * (1 - alpha) + actions[idx] * alpha


def find_all_episodes(base_dir: str = "/home/ubuntu/dataset/test_task_tmp_0206") -> list:
    """
    查找所有可用的 episode 编号。
    通过检查 CSV 文件来确定。
    
    Returns:
        episode_nums: 排序后的 episode 编号列表
    """
    csv_dir = os.path.join(base_dir, "csv")
    if not os.path.exists(csv_dir):
        return []
    
    episode_nums = set()
    
    # 从 video_timestamps.csv 文件查找
    for filename in os.listdir(csv_dir):
        if filename.startswith("episode_") and filename.endswith("_video_timestamps.csv"):
            try:
                # 提取 episode 编号: episode_X_video_timestamps.csv
                episode_num = int(filename.replace("episode_", "").replace("_video_timestamps.csv", ""))
                episode_nums.add(episode_num)
            except ValueError:
                continue
    
    return sorted(list(episode_nums))


def process_episode(episode_num: int, 
                   base_dir: str = "/home/ubuntu/dataset/test_task_tmp_0206",
                   output_dir: str = None,
                   verbose: bool = True):
    """
    处理单个 episode，合并 gripper width 和 action 数据。
    
    Args:
        episode_num: Episode 编号
        base_dir: 数据基础目录
        output_dir: 输出目录（默认为 base_dir/episode_w_gripper）
    """
    # 确保在脚本目录下运行，以便 convert_gripper_width 能找到配置文件
    os.chdir(script_dir)
    
    if output_dir is None:
        output_dir = os.path.join(base_dir, "episode_w_gripper")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 从视频获取 gripper width
    # 优先使用 episode_X.mp4，如果没有则尝试 left_wrist 和 right_wrist
    video_paths = [
        os.path.join(base_dir, "camera", f"episode_{episode_num}.mp4"),
    ]
    
    video_path = None
    for vp in video_paths:
        if os.path.exists(vp):
            video_path = vp
            break
    
    if video_path is None:
        if verbose:
            print(f"跳过 episode {episode_num}: 找不到视频文件")
        return None
    
    if verbose:
        print(f"使用视频文件: {video_path}")
        print("正在从视频提取 gripper width...")
    gripper_widths = get_gripper_width_raw_from_video(video_path)
    if verbose:
        print(f"提取到 {len(gripper_widths)} 帧的 gripper width")
    
    # 2. 从 video_timestamps.csv 获取每帧的时间戳
    video_timestamps_path = os.path.join(base_dir, "csv", f"episode_{episode_num}_video_timestamps.csv")
    if not os.path.exists(video_timestamps_path):
        if verbose:
            print(f"跳过 episode {episode_num}: 找不到 {video_timestamps_path}")
        return None
    
    if verbose:
        print(f"正在加载视频时间戳: {video_timestamps_path}")
    video_timestamps = load_video_timestamps(video_timestamps_path)
    if verbose:
        print(f"加载了 {len(video_timestamps)} 个视频时间戳")
    
    # 确保 gripper_widths 和 video_timestamps 长度一致
    min_len = min(len(gripper_widths), len(video_timestamps))
    gripper_widths = gripper_widths[:min_len]
    video_timestamps = video_timestamps[:min_len]
    
    if verbose:
        print(f"对齐后长度: {min_len}")
    
    # 3. 从 trajectory.csv 获取 action 和时间戳
    trajectory_path = os.path.join(base_dir, "csv", f"episode_{episode_num}_trajectory.csv")
    if not os.path.exists(trajectory_path):
        if verbose:
            print(f"跳过 episode {episode_num}: 找不到 {trajectory_path}")
        return None
    
    if verbose:
        print(f"正在加载轨迹数据: {trajectory_path}")
    actions, action_timestamps = load_trajectory_actions(trajectory_path)
    if verbose:
        print(f"加载了 {len(actions)} 个轨迹点")
    
    # 4. 为每个视频帧的时间戳插值对应的 action
    if verbose:
        print("正在对齐 action 和 gripper 数据...")
    aligned_actions = []
    aligned_grippers = []
    aligned_timestamps = []
    
    for i, (gripper_width, video_ts) in enumerate(zip(gripper_widths, video_timestamps)):
        # 在 video_ts 处插值 action
        action = interpolate_action_at_timestamp(actions, action_timestamps, video_ts)
        aligned_actions.append(action)
        aligned_grippers.append(gripper_width)
        aligned_timestamps.append(video_ts)
    
    aligned_actions = np.array(aligned_actions, dtype=np.float32)
    aligned_grippers = np.array(aligned_grippers, dtype=np.float32)
    aligned_timestamps = np.array(aligned_timestamps, dtype=np.float64)
    
    # 统计 gripper 数据
    gripper_min = float(np.min(aligned_grippers))
    gripper_max = float(np.max(aligned_grippers))
    gripper_avg = float(np.mean(aligned_grippers))
    
    # 判断数据是否有误：如果平均值基本为0（小于阈值1.0），则认为数据有误
    is_invalid = gripper_avg < 1.0
    
    if verbose:
        print(f"对齐后数据形状:")
        print(f"  actions: {aligned_actions.shape}")
        print(f"  grippers: {aligned_grippers.shape}")
        print(f"  timestamps: {aligned_timestamps.shape}")
        print(f"Gripper 统计:")
        print(f"  最小值: {gripper_min:.2f}")
        print(f"  最大值: {gripper_max:.2f}")
        print(f"  平均值: {gripper_avg:.2f}")
        if is_invalid:
            print(f"  ⚠️  警告: 平均值接近0，数据可能有误！")
    
    # 5. 保存为 HDF5 文件
    output_path = os.path.join(output_dir, f"episode_{episode_num}.hdf5")
    if verbose:
        print(f"正在保存到: {output_path}")
    
    with h5py.File(output_path, 'w') as f:
        # 保存 action: (N, 7) - [x, y, z, qx, qy, qz, qw]
        f.create_dataset('action', data=aligned_actions, dtype=np.float32)
        
        # 保存 gripper: (N,) - gripper width
        f.create_dataset('gripper', data=aligned_grippers, dtype=np.float32)
        
        # 可选：保存时间戳
        f.create_dataset('timestamp', data=aligned_timestamps, dtype=np.float64)
    
    if verbose:
        print(f"成功保存 episode {episode_num} 到 {output_path}")
    
    # 返回统计信息
    stats = {
        'episode_num': episode_num,
        'gripper_min': gripper_min,
        'gripper_max': gripper_max,
        'gripper_avg': gripper_avg,
        'is_invalid': is_invalid,
        'output_path': output_path
    }
    return stats


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="批量合并 gripper width 和 action 数据，保存为 HDF5 格式"
    )
    parser.add_argument(
        "--episode_num",
        type=int,
        default=None,
        help="可选：指定单个 Episode 编号（例如：1）。如果不指定，将处理所有 episode"
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        required=True,
        help="数据基础目录"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录（默认为 base_dir/episode_w_gripper）"
    )
    
    args = parser.parse_args()
    
    # 确保在脚本目录下运行
    os.chdir(script_dir)
    
    try:
        if args.episode_num is not None:
            # 处理单个 episode
            print(f"\n{'='*60}")
            print(f"处理单个 episode: {args.episode_num}")
            print(f"{'='*60}\n")
            result = process_episode(
                episode_num=args.episode_num,
                base_dir=args.base_dir,
                output_dir=args.output_dir,
                verbose=True
            )
            if result and result.get('is_invalid', False):
                print(f"\n⚠️  警告: Episode {args.episode_num} 的数据可能有误（gripper平均值: {result['gripper_avg']:.2f} < 1.0）")
        else:
            # 批量处理所有 episode
            print(f"\n{'='*60}")
            print("开始批量处理所有 episode")
            print(f"{'='*60}\n")
            
            episode_nums = find_all_episodes(args.base_dir)
            if not episode_nums:
                print(f"在 {args.base_dir} 中未找到任何 episode")
                return 1
            
            print(f"找到 {len(episode_nums)} 个 episode: {episode_nums[:10]}{'...' if len(episode_nums) > 10 else ''}\n")
            
            success_count = 0
            failed_episodes = []
            invalid_episodes = []  # 数据可能有误的episode
            all_stats = []  # 所有episode的统计信息
            
            for i, episode_num in enumerate(episode_nums, 1):
                print(f"\n{'='*60}")
                print(f"处理 episode {episode_num} ({i}/{len(episode_nums)})")
                print(f"{'='*60}")
                
                try:
                    result = process_episode(
                        episode_num=episode_num,
                        base_dir=args.base_dir,
                        output_dir=args.output_dir,
                        verbose=True
                    )
                    if result is not None:
                        success_count += 1
                        all_stats.append(result)
                        # 检查数据是否有误
                        if result.get('is_invalid', False):
                            invalid_episodes.append(episode_num)
                            print(f"  ⚠️  Episode {episode_num} 被标记为可能有误（gripper平均值: {result['gripper_avg']:.2f}）")
                except Exception as e:
                    print(f"\n❌ Episode {episode_num} 处理失败: {e}")
                    failed_episodes.append(episode_num)
                    import traceback
                    traceback.print_exc()
            
            # 总结
            print(f"\n{'='*60}")
            print("批量处理完成")
            print(f"{'='*60}")
            print(f"成功处理: {success_count}/{len(episode_nums)}")
            if failed_episodes:
                print(f"处理失败: {failed_episodes}")
            
            # 输出数据质量统计
            if all_stats:
                print(f"\n{'='*60}")
                print("数据质量统计")
                print(f"{'='*60}")
                
                # 统计有误的episode
                if invalid_episodes:
                    print(f"\n⚠️  可能有误的 Episode 列表（gripper平均值 < 1.0）:")
                    print(f"   共 {len(invalid_episodes)} 个: {invalid_episodes}")
                    print(f"\n详细信息:")
                    for ep_num in invalid_episodes:
                        stats = next((s for s in all_stats if s['episode_num'] == ep_num), None)
                        if stats:
                            print(f"  Episode {ep_num}: min={stats['gripper_min']:.2f}, "
                                  f"max={stats['gripper_max']:.2f}, "
                                  f"avg={stats['gripper_avg']:.2f}")
                else:
                    print(f"\n✓ 所有episode的gripper数据看起来正常（平均值均 >= 1.0）")
                
                # 整体统计
                valid_stats = [s for s in all_stats if not s.get('is_invalid', False)]
                if valid_stats:
                    avg_min = np.mean([s['gripper_min'] for s in valid_stats])
                    avg_max = np.mean([s['gripper_max'] for s in valid_stats])
                    avg_avg = np.mean([s['gripper_avg'] for s in valid_stats])
                    print(f"\n正常数据的整体统计（{len(valid_stats)}个episode）:")
                    print(f"  平均最小值: {avg_min:.2f}")
                    print(f"  平均最大值: {avg_max:.2f}")
                    print(f"  平均平均值: {avg_avg:.2f}")
            
            print()
            
    except Exception as e:
        print(f"处理失败: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
