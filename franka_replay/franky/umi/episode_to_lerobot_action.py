#!/usr/bin/env python
"""
将 episode h5 文件转换为 LeRobot 标准格式，支持：
1. 从 h5 文件读取 episode 数据（action, image, gripper_width）
2. 只保存 wrist_camera 图像
3. 统一的 prompt 和 task（通过 args 输入）
4. observation.state = 当前帧的 action，actions = 下一帧的 action
5. 支持 ee 或 joint 编码
6. gripper_width 转换为 gripper 状态(-1：打开；1：关闭)

使用示例：
python episode_to_lerobot.py \
    --episode-dir /path/to/aligned_episode \
    --repo-id real_franka/dataset_name \
    --state-type ee \
    --prompt "complete the task" \
    --task "complete the task" \
    --num-processes 4
"""

from __future__ import annotations

import argparse
import gc
import logging
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from scipy.spatial.transform import Rotation

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# 数据集配置
FPS = 30
ROBOT_TYPE = "manipulator"
CAMERA_NAMES = ["CP2R553000YK", "CP2R553000FZ", "CP02653000MR"]
CAMERA_SERIAL_TO_NAME = {
    "CP2R553000YK": "left_camera",
    "CP2R553000FZ": "right_camera",
    "CP02653000MR": "wrist_camera",
}
STATE_SPACE = 7
DEFAULT_WINDOW = 20
DEFAULT_SILENCE = 5e-3
DEFAULT_MIN_CLOSE = 25
GRIPPER_BINARY_THRESHOLD = 175.0

def compute_deltas(actions: np.ndarray) -> np.ndarray:
    diffs = np.abs(np.diff(actions, axis=0))
    return diffs.sum(axis=1)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values
    window = max(1, int(window))
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def find_trim_indices(l1_roll: np.ndarray, threshold: float, n_actions: int) -> Tuple[int, int]:
    valid = np.where(l1_roll >= threshold)[0]
    if valid.size == 0:
        return 0, 0
    start = int(valid[0])
    end = int(valid[-1] + 2)
    end = min(end, n_actions)
    return start, end


def fix_short_gripper_close(actions: np.ndarray, min_len: int) -> np.ndarray:
    if actions.shape[0] == 0:
        return actions
    out = actions.copy()
    grip = out[:, -1]
    is_close = grip == 1
    idx = 0
    n = out.shape[0]
    while idx < n:
        if not is_close[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and is_close[idx]:
            idx += 1
        if idx - start < min_len:
            out[start:idx, -1] = -1
    return out


def preprocess_actions_and_slice(
    actions: np.ndarray,
    states: np.ndarray,
    gripper_states: np.ndarray,
    camera_images: Dict[str, np.ndarray],
    window: int,
    silence_threshold: float,
    min_close: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    if actions.shape[0] < 2:
        return actions, states, gripper_states, camera_images

    l1 = compute_deltas(actions)
    l1_roll = rolling_mean(l1, window)
    start, end = find_trim_indices(l1_roll, silence_threshold, actions.shape[0])
    if end - start < 2:
        return actions[:0], states[:0], gripper_states[:0], {k: v[:0] for k, v in camera_images.items()}

    max_end = min(
        end,
        states.shape[0],
        gripper_states.shape[0],
        *(v.shape[0] for v in camera_images.values()),
    )
    start = min(start, max_end)
    actions_slice = actions[start:max_end]
    states_slice = states[start:max_end]
    gripper_slice = gripper_states[start:max_end]
    cam_slices = {k: v[start:max_end] for k, v in camera_images.items()}

    actions_fixed = fix_short_gripper_close(actions_slice, min_len=min_close)
    return actions_fixed, states_slice, gripper_slice, cam_slices

def get_features(state_type: str) -> Dict[str, Dict]:
    """根据 state_type 构造 LeRobot FEATURES 声明。"""
    global STATE_SPACE
    if state_type == "ee":
        STATE_SPACE = 7
        state_name = ["x", "y", "z", "r", "p", "y", "gripper"]
    elif state_type == "joint":
        STATE_SPACE = 8
        state_name = [
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "joint7",
            "gripper",
        ]
    else:
        raise ValueError(f"Unknown state_type: {state_type}. Must be 'ee' or 'joint'.")

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (STATE_SPACE,),
            "names": {"axes": state_name},
        },
        "action": {
            "dtype": "float32",
            "shape": (STATE_SPACE,),
            "names": {"axes": state_name},
        },
        "prompt": {
            "dtype": "string",
            "shape": (1,),
            "names": None,
        },
    }

    # 只添加 wrist_camera
    features["observation.images.wrist_camera"] = {
        "dtype": "video",
        "shape": (480, 640, 3),  # 默认尺寸，实际会从数据中获取
        "names": ["height", "width", "channels"],
    }

    return features


def load_npz(filepath: Path) -> Optional[Dict[str, np.ndarray]]:
    """安全加载 npz 文件，失败返回 None。"""
    if not filepath.exists():
        logging.warning("Missing file: %s", filepath)
        return None

    try:
        data = np.load(filepath, allow_pickle=False)
        return {key: data[key] for key in data.files}
    except Exception as exc:  # noqa: BLE001
        logging.error("Error loading %s: %s", filepath, exc)
        return None


def ensure_2d(array: np.ndarray) -> np.ndarray:
    """将一维数组转换为 (N, 1) 便于后续拼接。"""
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array


def _coerce_uint8(image: np.ndarray) -> np.ndarray:
    """确保图像为 uint8，避免写入时类型不一致。"""
    if image.dtype == np.uint8:
        return image
    return np.clip(image, 0, 255).astype(np.uint8)


def transform_matrix_to_pose(T: np.ndarray) -> np.ndarray:
    """
    从 4x4 变换矩阵提取 [x, y, z, roll, pitch, yaw]。
    保留此函数，方便外部调用。
    """
    if T.shape == (16,):
        T = T.reshape(4, 4)
    elif T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix or 16-dim array, got shape {T.shape}")

    translation = T[:3, 3]
    rotation_matrix = T[:3, :3]
    euler = Rotation.from_matrix(rotation_matrix).as_euler("xyz", degrees=False)
    return np.concatenate([translation, euler])


def quaternion_to_rpy(actions: np.ndarray) -> np.ndarray:
    """
    将 action 从 [x, y, z, qx, qy, qz, qw] 转换为 [x, y, z, r, p, y]
    
    Args:
        actions: (N, 7) array with [x, y, z, qx, qy, qz, qw]
    
    Returns:
        (N, 6) array with [x, y, z, roll, pitch, yaw]
    """
    num_frames = actions.shape[0]
    converted_actions = np.zeros((num_frames, 6), dtype=np.float32)
    
    for idx in range(num_frames):
        # 提取位置和四元数
        pos = actions[idx, :3]  # [x, y, z]
        quat = actions[idx, 3:7]  # [qx, qy, qz, qw]
        
        # 将四元数转换为欧拉角
        rot = Rotation.from_quat(quat)
        euler = rot.as_euler("xyz", degrees=False)  # [roll, pitch, yaw]
        
        # 组合位置和欧拉角
        converted_actions[idx] = np.concatenate([pos, euler])
    
    return converted_actions


def process_episode(args: Tuple[str, str, str, str, bool]) -> Tuple[Optional[List[Dict]], Optional[str]]:
    """
    处理单个 episode h5 文件，返回帧列表或错误信息。
    
    Args:
        args: (episode_path, state_type, prompt, task, qpos_to_rpy)
    """
    episode_path_str, state_type, prompt, task, qpos_to_rpy = args
    episode_path = Path(episode_path_str)

    if state_type == "joint":
        expected_action_dim = 8
    else:
        expected_action_dim = 7

    try:
        # 从 h5 文件读取数据
        with h5py.File(episode_path, 'r') as f:
            actions = f['action'][:]  # (N, 7) 或 (N, 8)
            images = f['image'][:]  # (N, H, W, 3)
            gripper_width = f['gripper_width'][:]  # (N,)

        # 将 gripper_width 转换为二值状态
        # gripper_width < threshold → 1 (关上)
        # gripper_width >= threshold → -1 (打开)
        gripper_width = np.where(
            gripper_width < GRIPPER_BINARY_THRESHOLD,
            1.0,  # 关上
            -1.0  # 打开
        ).astype(np.float32)

        # 如果启用 qpos_to_rpy，将四元数转换为欧拉角
        if qpos_to_rpy:
            if state_type != "ee":
                raise ValueError("qpos_to_rpy requires state_type to be 'ee'")
            if actions.shape[1] != 7:
                raise ValueError(f"qpos_to_rpy expects 7D actions [x,y,z,qx,qy,qz,qw], got {actions.shape[1]}D")
            # 转换为 [x, y, z, r, p, y] (6维，不含 gripper)
            actions = quaternion_to_rpy(actions)  # (N, 6)
            expected_action_dim = 6  # 转换后是 6 维（不含 gripper）

        # 验证数据维度
        if actions.shape[1] != expected_action_dim:
            raise ValueError(f"Expected {expected_action_dim}D actions, got {actions.shape[1]}")
        
        num_frames = len(actions)
        if num_frames == 0:
            raise ValueError(f"No frames available in {episode_path.name}")
        
        # 确保所有数据长度一致
        if len(images) != num_frames or len(gripper_width) != num_frames:
            raise ValueError(f"Data length mismatch in {episode_path.name}: actions={num_frames}, images={len(images)}, gripper={len(gripper_width)}")

        frame_data_list: List[Dict] = []
        for idx in range(num_frames):
            # observation.state = 当前帧的 action + gripper
            current_action = actions[idx].astype(np.float32)
            
            # 根据 qpos_to_rpy 和 action 维度决定是否需要添加 gripper
            if qpos_to_rpy:
                # 转换后是 6 维 [x,y,z,r,p,y]，需要添加 gripper
                observation_state = np.concatenate([current_action, [gripper_width[idx]]]).astype(np.float32)
            elif current_action.shape[0] == expected_action_dim - 1:
                # action 不包含 gripper，需要添加
                observation_state = np.concatenate([current_action, [gripper_width[idx]]]).astype(np.float32)
            elif current_action.shape[0] == expected_action_dim:
                # action 已经包含 gripper（可能是 joint 类型）
                observation_state = current_action.copy()
            else:
                raise ValueError(f"Unexpected action dimension: {current_action.shape[0]}, expected {expected_action_dim-1} or {expected_action_dim}")
            
            # actions = 下一帧的 action + gripper，最后一帧复制当前 observation
            if idx < num_frames - 1:
                next_action = actions[idx + 1].astype(np.float32)
                if qpos_to_rpy:
                    # 转换后是 6 维，需要添加 gripper
                    action = np.concatenate([next_action, [gripper_width[idx + 1]]]).astype(np.float32)
                elif next_action.shape[0] == expected_action_dim - 1:
                    action = np.concatenate([next_action, [gripper_width[idx + 1]]]).astype(np.float32)
                elif next_action.shape[0] == expected_action_dim:
                    action = next_action.copy()
                else:
                    raise ValueError(f"Unexpected next action dimension: {next_action.shape[0]}")
            else:
                # 最后一帧：action = 当前 observation
                action = observation_state.copy()

            frame: Dict[str, np.ndarray] = {
                "observation.state": observation_state,
                "action": action,
                "prompt": prompt,
                "task": task,
            }

            # 只保存 wrist_camera 图像
            img_slice = images[idx]
            frame["observation.images.wrist_camera"] = _coerce_uint8(img_slice)

            frame_data_list.append(frame)

        return frame_data_list, None

    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Error processing episode {episode_path.name}: {exc}")


def convert_to_lerobot(
    episode_dir: Path,
    repo_id: str,
    state_type: str,
    prompt: str,
    task: str,
    num_processes: int = 4,
    qpos_to_rpy: bool = False,
) -> None:
    """
    遍历 episode_dir 下的所有 episode_*.hdf5 文件，转换为 LeRobot 数据集。
    """
    if num_processes < 1:
        num_processes = 1
    max_processes = mp.cpu_count()
    if num_processes > max_processes:
        logging.warning(
            "Requested %d processes, but only %d CPUs available. Using %d processes.",
            num_processes,
            max_processes,
            max_processes,
        )
        num_processes = max_processes

    if not episode_dir.exists():
        logging.error("Episode directory does not exist: %s", episode_dir)
        return

    # 收集所有 episode_*.hdf5 文件
    episode_files = sorted(episode_dir.glob("episode_*.hdf5"))
    
    if not episode_files:
        logging.error("No episode files found in %s", episode_dir)
        return

    features = get_features(state_type)

    logging.info("Found %d episodes to convert", len(episode_files))
    logging.info("State type: %s", state_type)
    logging.info("Output repo_id: %s", repo_id)
    logging.info("Prompt: %s", prompt)
    logging.info("Task: %s", task)
    logging.info("Using %d processes\n", num_processes)

    lerobot_dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type=ROBOT_TYPE,
        fps=FPS,
        features=features,
        image_writer_threads=4,
    )

    start_time = time.time()
    # 准备处理参数
    process_args = [
        (str(episode_file), state_type, prompt, task, qpos_to_rpy)
        for episode_file in episode_files
    ]

    episode_count = 0
    total_frames = 0
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        future_to_episode = {
            executor.submit(process_episode, args): Path(args[0])
            for args in process_args
        }
        process_args = None
        
        for future in as_completed(future_to_episode):
            episode_path = future_to_episode.pop(future)
            try:
                frame_data_list, error = future.result()
            except Exception as exc:  # noqa: BLE001
                logging.error("Exception processing episode %s: %s", episode_path.name, exc)
                del future
                continue

            if error:
                logging.error(error)
                del future
                continue

            if not frame_data_list:
                logging.warning("  ✗ Skipped episode %s (no frames)\n", episode_path.name)
                del future, frame_data_list
                continue

            logging.info("Processing episode %s (%d frames)", 
                        episode_path.name, len(frame_data_list))
            for frame_data in frame_data_list:
                lerobot_dataset.add_frame(frame_data)

            lerobot_dataset.save_episode()
            episode_count += 1
            total_frames += len(frame_data_list)
            logging.info("  ✓ Saved episode with %d frames\n", len(frame_data_list))
            
            del frame_data_list, future
            
            if episode_count % 10 == 0:
                gc.collect()

    logging.info("Finalizing dataset...")
    lerobot_dataset.finalize()

    elapsed = time.time() - start_time
    logging.info("=" * 60)
    logging.info("✓ Conversion complete! (%.2f s)", elapsed)
    logging.info("Output directory: %s", lerobot_dataset.meta.root)
    logging.info("Total episodes: %s", lerobot_dataset.meta.total_episodes)
    logging.info("Total frames: %s", lerobot_dataset.meta.total_frames or total_frames)
    logging.info("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert episode h5 files to LeRobot format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 处理 episode 目录（task 可选，缺省时使用 prompt）
  python episode_to_lerobot.py \\
      --episode-dir /path/to/aligned_episode \\
      --repo-id real_franka/dataset_name \\
      --state-type ee \\
      --prompt "complete the task" \\
      --num-processes 4
  
  # 或者显式指定 task
  python episode_to_lerobot.py \\
      --episode-dir /path/to/aligned_episode \\
      --repo-id real_franka/dataset_name \\
      --state-type ee \\
      --prompt "complete the task" \\
      --task "complete the task" \\
      --num-processes 4
        """
    )
    parser.add_argument(
        "--episode-dir",
        type=Path,
        required=True,
        help="Directory containing episode_*.hdf5 files",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Repository identifier (e.g., 'real_franka/dataset_name')",
    )
    parser.add_argument(
        "--state-type",
        type=str,
        choices=["ee", "joint"],
        default="ee",
        help="State type: 'ee' for end-effector (7D: x,y,z,qx,qy,qz,qw+gripper) or 'joint' for joint states (8D: 7 joints+gripper)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Prompt text for all episodes",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Task text for all episodes (defaults to prompt if not provided)",
    )
    parser.add_argument(
        "--num-processes",
        type=int,
        default=4,
        help="Number of processes for parallel processing",
    )
    parser.add_argument(
        "--qpos-to-rpy",
        action="store_true",
        help="Convert quaternion (qx,qy,qz,qw) to Euler angles (r,p,y). Requires state_type='ee'",
    )
    args = parser.parse_args()
    
    # 检查 qpos_to_rpy 参数
    if args.qpos_to_rpy and args.state_type != "ee":
        raise ValueError("--qpos-to-rpy requires --state-type to be 'ee'")
    
    if not args.episode_dir.exists():
        logging.error("Episode directory does not exist: %s", args.episode_dir)
        return

    # 如果 task 未提供，使用 prompt 作为 task
    task = args.task if args.task is not None else args.prompt

    convert_to_lerobot(
        episode_dir=args.episode_dir,
        repo_id=args.repo_id,
        state_type=args.state_type,
        prompt=args.prompt,
        task=task,
        num_processes=args.num_processes,
        qpos_to_rpy=args.qpos_to_rpy,
    )


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

