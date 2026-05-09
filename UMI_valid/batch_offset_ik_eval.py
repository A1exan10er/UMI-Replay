#!/usr/bin/env python3
"""
批量评估不同 traj_offset 下，UMI 轨迹是否会导致关节越界。

外层循环：遍历 traj_offsets
内层循环：遍历 data_root 下所有 Merged_Trajectory/merged_trajectory.txt

对每个(offset, traj)：
- 读取轨迹: [t, x, y, z, qx, qy, qz, qw]
- 归一化 + 四元数轴变换（与 pink_fr3_demo.py 一致）
- 用 Pink 差分 IK 逐点跟踪并积分得到关节角 q
- 用 URDF 关节上下限判断越界，并记录越界量（rad / deg）

输出：
- 每条轨迹的概览行（CSV）
- 每个 offset 的汇总统计（终端 + JSON）
"""

from __future__ import annotations

import argparse
import json
import math
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from itertools import repeat
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pinocchio as pin
import pink
from pink import solve_ik
from pink.tasks import FrameTask, PostureTask
from scipy.spatial.transform import Rotation as R


# -----------------------------
# 与 pink_fr3_demo.py 保持一致的姿态变换
# -----------------------------
def apply_rotation_transform(quaternion_xyzw: np.ndarray) -> np.ndarray:
    """输入 quaternion: [x,y,z,w]，输出同格式。"""
    rotation_y = R.from_euler("y", -90, degrees=True)
    rotation_x = R.from_euler("x", 180, degrees=True)
    rotation_z = R.from_euler("z", 0, degrees=True)
    combined = rotation_y * rotation_x * rotation_z

    input_rot = R.from_quat(quaternion_xyzw)
    transformed = input_rot * combined
    return transformed.as_quat()


def get_rotation_transform_inverse() -> R:
    rotation_y = R.from_euler("y", -90, degrees=True)
    rotation_x = R.from_euler("x", 180, degrees=True)
    rotation_z = R.from_euler("z", 0, degrees=True)
    combined = rotation_y * rotation_x * rotation_z
    return combined.inv()


# -----------------------------
# 数据结构
# -----------------------------
@dataclass
class TrajEvalResult:
    traj_path: str
    num_points: int
    num_converged: int
    num_not_converged: int

    # 关节越界统计（仅对前 controlled_nq 个关节）
    any_limit_violation: bool
    violating_points: int

    # 每个关节最大越界量（rad）
    max_violation_per_joint_rad: List[float]
    # 整体最大越界量（rad）
    max_violation_rad: float

    # 记录最大越界发生在哪个点（便于定位）
    max_violation_point_index: int


@dataclass
class OffsetSummary:
    offset_xyz: List[float]
    trajectories_total: int
    trajectories_all_within_limits: int
    trajectories_with_violation: int
    trajectories_failed: int

    total_points: int
    total_violating_points: int
    total_not_converged_points: int

    # 跨所有轨迹/点的最大越界
    global_max_violation_rad: float
    global_max_violation_deg: float
    global_max_violation_traj: str
    global_max_violation_point_index: int

    # 每个关节跨所有轨迹的最大越界
    global_max_violation_per_joint_rad: List[float]


# -----------------------------
# 轨迹读取
# -----------------------------
def load_merged_trajectory_txt(path: Path, downsample: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    文件格式: timestamp x y z qx qy qz qw
    返回: timestamps(N,), positions(N,3), quats_xyzw(N,4)
    """
    data = np.loadtxt(str(path))
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 8:
        raise ValueError(f"Trajectory file has {data.shape[1]} columns, expected >= 8: {path}")

    data = data[::downsample]
    timestamps = data[:, 0]
    positions = data[:, 1:4]
    quats = data[:, 4:8]

    # normalize quats
    norm = np.linalg.norm(quats, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    quats = quats / norm

    # apply fixed rotation transform (same as pink_fr3_demo.py)
    quats = np.array([apply_rotation_transform(q) for q in quats], dtype=float)

    return timestamps, positions, quats


# -----------------------------
# IK + 越界评估核心
# -----------------------------
def build_initial_q(model: pin.Model) -> np.ndarray:
    """复制 pink_fr3_demo.py 的初始姿态设置逻辑。"""
    q0 = pin.neutral(model)
    if model.nq >= 7:
        q0[0:7] = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
    return q0


def build_tasks(model: pin.Model, configuration: pink.Configuration, ee_frame: str) -> Dict[str, object]:
    # 检查 frame 存在性
    if ee_frame not in [f.name for f in model.frames]:
        # 退化到最后一个 frame
        ee_frame = model.frames[-1].name

    tasks = {
        "end_effector": FrameTask(
            ee_frame,
            position_cost=10.0,
            orientation_cost=0.1,
        ),
        "posture": PostureTask(cost=1e-4),
    }
    tasks["posture"].set_target(configuration.q)

    initial_tf = configuration.get_transform_frame_to_world(ee_frame)
    tasks["end_effector"].set_target(initial_tf)
    return tasks


def joint_limit_violation(q: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    返回：
    - per_joint_violation_rad: 每关节越界量（>=0）
    - max_violation_rad: 最大越界量
    """
    below = np.maximum(lower - q, 0.0)
    above = np.maximum(q - upper, 0.0)
    v = below + above
    return v, float(v.max(initial=0.0))


#
# 多进程 worker 相关：每个进程只初始化一次模型/常量，然后重复处理不同轨迹
#
_G_MODEL: Optional[pin.Model] = None
_G_EE_FRAME: Optional[str] = None
_G_CONTROLLED_NQ: int = 7
_G_LOWER: Optional[np.ndarray] = None
_G_UPPER: Optional[np.ndarray] = None
_G_TCP_OFFSET_WORLD: Optional[np.ndarray] = None
_G_SCALE: float = 1.0
_G_DT: float = 0.005
_G_DAMPING: float = 1e-3
_G_POS_THRESHOLD: float = 0.01
_G_ROT_THRESHOLD_DEG: float = 5.0
_G_MAX_CONVERGE_STEPS: int = 20
_G_DOWNSAMPLE: int = 10


def _init_worker(
    urdf_path: str,
    ee_frame: str,
    controlled_nq: int,
    flange_to_tcp_offset_xyz: Tuple[float, float, float],
    scale: float,
    dt: float,
    damping: float,
    pos_threshold: float,
    rot_threshold_deg: float,
    max_converge_steps: int,
    downsample: int,
) -> None:
    """
    每个子进程启动时调用一次：加载 Pinocchio 模型，预计算关节限制与 TCP 偏移。
    注意：这里不做 MeshCat 可视化。
    """
    global _G_MODEL, _G_EE_FRAME, _G_CONTROLLED_NQ, _G_LOWER, _G_UPPER, _G_TCP_OFFSET_WORLD
    global _G_SCALE, _G_DT, _G_DAMPING, _G_POS_THRESHOLD, _G_ROT_THRESHOLD_DEG, _G_MAX_CONVERGE_STEPS, _G_DOWNSAMPLE

    _G_MODEL = pin.buildModelFromUrdf(urdf_path)
    _G_EE_FRAME = ee_frame
    _G_CONTROLLED_NQ = int(controlled_nq)

    _G_LOWER = _G_MODEL.lowerPositionLimit[: _G_CONTROLLED_NQ].copy()
    _G_UPPER = _G_MODEL.upperPositionLimit[: _G_CONTROLLED_NQ].copy()

    rotation_inv = get_rotation_transform_inverse()
    flange_to_tcp_offset = np.array(flange_to_tcp_offset_xyz, dtype=float)
    _G_TCP_OFFSET_WORLD = rotation_inv.apply(flange_to_tcp_offset)

    _G_SCALE = float(scale)
    _G_DT = float(dt)
    _G_DAMPING = float(damping)
    _G_POS_THRESHOLD = float(pos_threshold)
    _G_ROT_THRESHOLD_DEG = float(rot_threshold_deg)
    _G_MAX_CONVERGE_STEPS = int(max_converge_steps)
    _G_DOWNSAMPLE = int(downsample)


def _evaluate_one_trajectory_worker(traj_path: str, offset_xyz: Tuple[float, float, float]) -> Dict:
    """
    子进程 worker：评估一条轨迹在给定 offset 下的 IK 与关节越界情况。
    返回 dict（便于跨进程序列化）。
    """
    if _G_MODEL is None or _G_EE_FRAME is None or _G_LOWER is None or _G_UPPER is None or _G_TCP_OFFSET_WORLD is None:
        raise RuntimeError("Worker globals not initialized. Did initializer run?")

    try:
        model = _G_MODEL
        controlled_nq = _G_CONTROLLED_NQ
        lower = _G_LOWER
        upper = _G_UPPER

        # 每条轨迹单独建 data/config（避免状态互相污染）
        data = model.createData()
        q0 = build_initial_q(model)
        configuration = pink.Configuration(model, data, q0.copy())
        tasks = build_tasks(model, configuration, _G_EE_FRAME)

        # load trajectory
        _, positions, quats = load_merged_trajectory_txt(Path(traj_path), downsample=_G_DOWNSAMPLE)

        offset = np.array(offset_xyz, dtype=float)
        tcp_offset_world = _G_TCP_OFFSET_WORLD

        num_points = int(positions.shape[0])
        num_converged = 0
        num_not_converged = 0

        violating_points = 0
        max_violation_per_joint = np.zeros((controlled_nq,), dtype=float)
        global_max_violation = 0.0
        global_max_violation_idx = -1

        ee = tasks["end_effector"].frame
        rot_threshold = float(_G_ROT_THRESHOLD_DEG)

        for i in range(num_points):
            base_position = positions[i] * _G_SCALE + offset
            target_position = base_position + tcp_offset_world

            qx, qy, qz, qw = quats[i]
            Rm = pin.Quaternion(qw, qx, qy, qz).toRotationMatrix()
            target_se3 = pin.SE3(Rm, target_position)
            tasks["end_effector"].set_target(target_se3)

            converged = False
            for _ in range(_G_MAX_CONVERGE_STEPS):
                v = solve_ik(
                    configuration,
                    list(tasks.values()),
                    _G_DT,
                    solver="quadprog",
                    damping=_G_DAMPING,
                )

                # 只动前7个关节（与 pink_fr3_demo.py 一致）
                if len(v) > 7:
                    v[7:] = 0.0

                configuration.integrate_inplace(v, _G_DT)

                current_ee = configuration.get_transform_frame_to_world(ee)
                pos_error = float(np.linalg.norm(current_ee.translation - target_position))

                R_error = target_se3.rotation.T @ current_ee.rotation
                rot_err_vec = pin.log3(R_error)
                rot_error_deg = float(np.linalg.norm(rot_err_vec) * 180.0 / math.pi)

                if pos_error < _G_POS_THRESHOLD and rot_error_deg < rot_threshold:
                    converged = True
                    break

            if converged:
                num_converged += 1
            else:
                num_not_converged += 1

            # 关节越界检查（用当前 q）
            q_eval = configuration.q[:controlled_nq]
            vj, vmax = joint_limit_violation(q_eval, lower, upper)
            if vmax > 0:
                violating_points += 1
                max_violation_per_joint = np.maximum(max_violation_per_joint, vj)
                if vmax > global_max_violation:
                    global_max_violation = vmax
                    global_max_violation_idx = i

        result = TrajEvalResult(
            traj_path=str(traj_path),
            num_points=num_points,
            num_converged=num_converged,
            num_not_converged=num_not_converged,
            any_limit_violation=bool(violating_points > 0),
            violating_points=violating_points,
            max_violation_per_joint_rad=[float(x) for x in max_violation_per_joint.tolist()],
            max_violation_rad=float(global_max_violation),
            max_violation_point_index=int(global_max_violation_idx),
        )
        d = asdict(result)
        d["ok"] = True
        d["error"] = None
        return d
    except Exception as e:
        return {
            "ok": False,
            "error": repr(e),
            "traj_path": str(traj_path),
            "num_points": 0,
            "num_converged": 0,
            "num_not_converged": 0,
            "any_limit_violation": False,
            "violating_points": 0,
            "max_violation_per_joint_rad": [],
            "max_violation_rad": 0.0,
            "max_violation_point_index": -1,
        }


def find_all_merged_trajectories(data_root: Path) -> List[Path]:
    return sorted(data_root.rglob("Merged_Trajectory/merged_trajectory.txt"))


def _parse_offset_line(line: str) -> Optional[Tuple[float, float, float]]:
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    # 允许逗号/空格分隔，也允许行尾注释
    if "#" in s:
        s = s.split("#", 1)[0].strip()
    parts = [p for p in s.replace(",", " ").split() if p]
    if len(parts) < 3:
        return None
    try:
        return float(parts[0]), float(parts[1]), float(parts[2])
    except ValueError:
        return None


def load_offsets(offsets_path: Path) -> List[Tuple[float, float, float]]:
    """
    读取 offset 列表，支持：
    - .npy: Nx3
    - .npz: key=offsets 或第一个 array（Nx3）
    - 文本/CSV: 每行 x y z 或 x,y,z（可带 # 注释）
    """
    if not offsets_path.exists():
        raise FileNotFoundError(f"offsets file not found: {offsets_path}")

    suf = offsets_path.suffix.lower()
    if suf == ".npy":
        arr = np.load(str(offsets_path))
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(f"{offsets_path} must be Nx3 array")
        return [(float(x), float(y), float(z)) for x, y, z in arr[:, :3]]
    if suf == ".npz":
        z = np.load(str(offsets_path))
        if "offsets" in z:
            arr = z["offsets"]
        else:
            # 取第一个
            k0 = list(z.keys())[0]
            arr = z[k0]
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(f"{offsets_path} must contain Nx3 array")
        return [(float(x), float(y), float(zv)) for x, y, zv in arr[:, :3]]

    offsets: List[Tuple[float, float, float]] = []
    for line in offsets_path.read_text().splitlines():
        parsed = _parse_offset_line(line)
        if parsed is not None:
            offsets.append(parsed)
    if not offsets:
        raise ValueError(f"No offsets parsed from {offsets_path}")
    return offsets


# -----------------------------
# 主程序
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", type=str, default="./franka_description/urdfs/fr3v2_robotiq_85_gripper_limit.urdf")
    parser.add_argument("--data-root", type=str, default="./data/umi_20260108/background_01")
    parser.add_argument("--ee-frame", type=str, default="fr3v2_link8")
    parser.add_argument(
        "--offsets-file",
        type=str,
        default=None,
        help="offset 列表文件（推荐，用于几千个 offset）：支持 .npy/.npz 或文本每行 x y z",
    )
    parser.add_argument(
        "--traj-limit",
        type=int,
        default=None,
        help="仅处理前 N 条轨迹（用于快速测试）",
    )

    parser.add_argument("--downsample", type=int, default=10, help="轨迹下采样，每N个点取1个（默认10，避免太慢）")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--damping", type=float, default=1e-3)
    parser.add_argument("--pos-threshold", type=float, default=0.01)
    parser.add_argument("--rot-threshold-deg", type=float, default=5.0)
    parser.add_argument("--max-converge-steps", type=int, default=20)

    parser.add_argument("--controlled-nq", type=int, default=7, help="只检查前N个关节的限制（默认7）")
    parser.add_argument("--flange-to-tcp-offset", type=float, nargs=3, default=[0.0, 0.0, 0.1034])

    parser.add_argument("--out-json", type=str, default="./offset_ik_summary.json")
    parser.add_argument("--out-csv", type=str, default="./offset_ik_traj_report.csv")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="并行进程数（默认根据 CPU 自动选择）",
    )
    parser.add_argument(
        "--no-traj-csv",
        action="store_true",
        help="不输出逐轨迹 CSV（仅输出 offset 汇总 JSON + 打印）",
    )

    args = parser.parse_args()

    urdf_path = Path(args.urdf).resolve()
    data_root = Path(args.data_root).resolve()

    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")
    if not data_root.exists():
        raise FileNotFoundError(f"data root not found: {data_root}")

    # offsets：支持几千个，从文件加载；如果未提供则使用默认单个 offset（便于 sanity check）
    if args.offsets_file:
        offsets_path = Path(args.offsets_file).resolve()
        traj_offsets = load_offsets(offsets_path)
    else:
        traj_offsets = [(0.15, -0.2, 0.0)]

    traj_files = find_all_merged_trajectories(data_root)
    if not traj_files:
        raise RuntimeError(f"No trajectories found under {data_root} with pattern **/Merged_Trajectory/merged_trajectory.txt")
    if args.traj_limit is not None:
        traj_files = traj_files[: int(args.traj_limit)]

    # workers：你机器是 20 vCPU（10核2线程），这里默认用 12，给系统/IO 留余量
    cpu = os.cpu_count() or 1
    default_workers = max(1, min(12, cpu - 2))
    workers = int(args.workers) if args.workers is not None else default_workers

    flange_to_tcp_offset = tuple(float(x) for x in args.flange_to_tcp_offset)

    # 汇总结果：只保存 offset 级别的统计，避免 offsets×traj 细节导致 JSON 爆炸
    all_offset_summaries: List[Dict] = []
    out_csv = Path(args.out_csv).resolve()
    csv_fh = None
    if not args.no_traj_csv:
        csv_fh = out_csv.open("w", encoding="utf-8")
        csv_header = [
            "offset_x",
            "offset_y",
            "offset_z",
            "traj_path",
            "ok",
            "error",
            "num_points",
            "num_converged",
            "num_not_converged",
            "any_limit_violation",
            "violating_points",
            "max_violation_rad",
            "max_violation_deg",
            "max_violation_point_index",
            "max_violation_per_joint_rad",
        ]
        csv_fh.write(",".join(csv_header) + "\n")
        csv_fh.flush()

    # 进程池：常驻，避免每个 offset 反复 spawn + 反复加载模型
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(
            str(urdf_path),
            str(args.ee_frame),
            int(args.controlled_nq),
            flange_to_tcp_offset,
            float(args.scale),
            float(args.dt),
            float(args.damping),
            float(args.pos_threshold),
            float(args.rot_threshold_deg),
            int(args.max_converge_steps),
            int(args.downsample),
        ),
    ) as ex:
        traj_path_strs = [str(p) for p in traj_files]

        for offset in traj_offsets:
            ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])
            offset_tuple = (ox, oy, oz)

            # 汇总容器（每个 offset 一套）
            sum_total = 0
            sum_ok = 0
            sum_bad = 0
            sum_failed = 0
            total_points = 0
            total_viol_points = 0
            total_not_conv = 0

            global_max_v = 0.0
            global_max_traj = ""
            global_max_idx = -1
            global_max_per_joint = np.zeros((int(args.controlled_nq),), dtype=float)

            # 并行跑所有轨迹：每个 offset 一次 map
            # chunksize：减少进程通信开销
            chunksize = max(1, len(traj_path_strs) // (workers * 4) if workers > 0 else 1)
            results_iter = ex.map(_evaluate_one_trajectory_worker, traj_path_strs, repeat(offset_tuple), chunksize=chunksize)

            for r in results_iter:
                sum_total += 1
                ok = bool(r.get("ok", False))

                if not ok:
                    sum_failed += 1
                else:
                    total_points += int(r["num_points"])
                    total_viol_points += int(r["violating_points"])
                    total_not_conv += int(r["num_not_converged"])
                    if bool(r["any_limit_violation"]):
                        sum_bad += 1
                    else:
                        sum_ok += 1

                    # 更新 global max
                    if float(r["max_violation_rad"]) > global_max_v:
                        global_max_v = float(r["max_violation_rad"])
                        global_max_traj = str(r["traj_path"])
                        global_max_idx = int(r["max_violation_point_index"])

                    if r.get("max_violation_per_joint_rad"):
                        global_max_per_joint = np.maximum(
                            global_max_per_joint, np.array(r["max_violation_per_joint_rad"], dtype=float)
                        )

                # 流式写 CSV（逐轨迹）
                if csv_fh is not None:
                    max_violation_rad = float(r.get("max_violation_rad", 0.0))
                    csv_fh.write(
                        ",".join(
                            [
                                f"{ox:.6f}",
                                f"{oy:.6f}",
                                f"{oz:.6f}",
                                json.dumps(str(r.get("traj_path", ""))),
                                "1" if ok else "0",
                                json.dumps(r.get("error")),
                                str(int(r.get("num_points", 0))),
                                str(int(r.get("num_converged", 0))),
                                str(int(r.get("num_not_converged", 0))),
                                "1" if bool(r.get("any_limit_violation", False)) else "0",
                                str(int(r.get("violating_points", 0))),
                                f"{max_violation_rad:.6g}",
                                f"{(max_violation_rad * 180.0 / math.pi):.6g}",
                                str(int(r.get("max_violation_point_index", -1))),
                                json.dumps(r.get("max_violation_per_joint_rad", [])),
                            ]
                        )
                        + "\n"
                    )

            if csv_fh is not None:
                csv_fh.flush()

            summary = OffsetSummary(
                offset_xyz=[ox, oy, oz],
                trajectories_total=sum_total,
                trajectories_all_within_limits=sum_ok,
                trajectories_with_violation=sum_bad,
                trajectories_failed=sum_failed,
                total_points=total_points,
                total_violating_points=total_viol_points,
                total_not_converged_points=total_not_conv,
                global_max_violation_rad=float(global_max_v),
                global_max_violation_deg=float(global_max_v * 180.0 / math.pi),
                global_max_violation_traj=global_max_traj,
                global_max_violation_point_index=int(global_max_idx),
                global_max_violation_per_joint_rad=[float(x) for x in global_max_per_joint.tolist()],
            )
            all_offset_summaries.append(asdict(summary))

            # 终端打印汇总（每个 offset 一段）
            print("\n" + "=" * 80)
            print(f"Offset: {summary.offset_xyz}")
            print(f"Traj total: {summary.trajectories_total}")
            print(f"Traj OK (no joint-limit violation): {summary.trajectories_all_within_limits}")
            print(f"Traj BAD (has violation): {summary.trajectories_with_violation}")
            print(f"Traj FAILED (exception): {summary.trajectories_failed}")
            print(f"Total points evaluated: {summary.total_points}")
            print(f"Violating points: {summary.total_violating_points}")
            print(f"Not converged points: {summary.total_not_converged_points}")
            print(
                f"Global max violation: {summary.global_max_violation_rad:.6g} rad "
                f"({summary.global_max_violation_deg:.3f} deg)"
            )
            if summary.global_max_violation_traj:
                print(f"  at traj: {summary.global_max_violation_traj}")
                print(f"  point index: {summary.global_max_violation_point_index}")
            print("=" * 80)

    if csv_fh is not None:
        csv_fh.close()

    # 输出 JSON（汇总 + 每条轨迹详情）
    out = {
        "config": {
            "urdf": str(urdf_path),
            "data_root": str(data_root),
            "ee_frame": args.ee_frame,
            "offsets_file": args.offsets_file,
            "offsets_count": len(traj_offsets),
            "workers": workers,
            "downsample": args.downsample,
            "scale": args.scale,
            "dt": args.dt,
            "damping": args.damping,
            "pos_threshold": args.pos_threshold,
            "rot_threshold_deg": args.rot_threshold_deg,
            "max_converge_steps": args.max_converge_steps,
            "controlled_nq": args.controlled_nq,
            "flange_to_tcp_offset": [float(x) for x in flange_to_tcp_offset],
        },
        "offset_summaries": all_offset_summaries,
    }

    out_json = Path(args.out_json).resolve()
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(f"\n写出 JSON: {out_json}")
    if not args.no_traj_csv:
        print(f"写出 CSV : {out_csv}")


if __name__ == "__main__":
    main()