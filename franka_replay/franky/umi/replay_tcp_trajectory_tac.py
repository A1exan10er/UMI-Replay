import argparse
import os
import time
import h5py
import math
import numpy as np
from scipy.spatial.transform import Rotation as R
from franky import *
from tqdm import tqdm
import pyrobotiqgripper


__ALIGN_CONFIG__ = {
    'luming': {
        # 'pos_offset': [0.13757, 0.0, 0.2316],
        'pos_offset': [0.2, 0.3, 0.185],
        'quat_rotation': [[180, 0, 0], [0, -90, 0]],
        'calibrate': [0, 85],
        'ee_offset': [0, 0, -0.075],    # local offset
    }

}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--file', type=str, required=True)
    parser.add_argument('--compute-only', action='store_true', help='only to display aligned actions')
    return parser.parse_args()


def setup():
    robot = Robot("192.168.50.27")

    # Recover from errors
    robot.recover_from_errors()
    robot.relative_dynamics_factor = 0.01

    print(f'Robot setup.')

    gripper = pyrobotiqgripper.RobotiqGripper(
        portname='/dev/ttyUSB0'
    )
    gripper.reset()    # reset gripper in case incomplete exit
    gripper.activate()    # gripper init
    gripper.calibrate(0, 85)
    return robot, gripper


def get_h5py_action(file_path):
    with h5py.File(file_path, 'r') as f:
        actions = f['action'][:]
    return actions


def sync_action_timestamp(actions, grippers):
    paired_actions = []

    for action in actions:
        # Find the closest gripper timestamp to the action timestamp
        closest_gripper = min(grippers, key=lambda g: abs(g['timestamp'] - action['timestamp']))

        tcp = action['action']
        # Pair the action with the closest gripper
        paired_actions.append({
            'action': tcp,
            'gripper': closest_gripper['gripper']
        })

    return paired_actions

def get_plain_action(file_path):
    # read from txt
    action_file_path = os.path.join(file_path, 'Merged_Trajectory', 'merged_trajectory.txt')
    gripper_file_path = os.path.join(file_path, 'Clamp_Data', 'clamp_data_tum.txt')
    actions = []
    grippers = []
    with open(action_file_path, 'r') as fa:
        lines = fa.readlines()
        for line in lines:
            # Strip any leading/trailing whitespace and split the line into values
            values = list(map(float, line.strip().split()))
            
            # Create a dictionary for each line: the first value is timestamp, and the rest are the action values
            record = {
                "timestamp": values[0],
                "action": values[1:]
            }
            
            # Append the dictionary to the actions list
            actions.append(record)
    with open(gripper_file_path, 'r') as fg:
        lines = fg.readlines()
        for line in lines:
            # Strip any leading/trailing whitespace and split the line into values
            values = list(map(float, line.strip().split()))
            if len(values) == 2:  # This is for gripper data (timestamp + 1 gripper value)
                record = {
                    "timestamp": values[0],
                    "gripper": values[1]
                }
                grippers.append(record)
    time_aligned_actions = sync_action_timestamp(actions, grippers)
    return time_aligned_actions


def get_action_sequence(file_path):
    if os.path.splitext(file_path)[-1] == '.h5':
        return get_h5py_action(file_path)
    else:
        if os.path.isdir(os.path.join(file_path, 'Merged_Trajectory')):
            return get_plain_action(file_path)
    raise NotImplementedError


def workspace_clip(actions, min_bound=[0.35, -0.4, 0.16], max_bound=[0.6, 0.3, 0.65], boundary=0.03):
    actions_pose = actions[:, :3]
    min_bound = np.array(min_bound) + boundary  # add margin inside
    max_bound = np.array(max_bound) - boundary  # subtract margin inside
    
    # Clip only the first 3 dimensions (x, y, z)
    actions[:, :3] = np.clip(actions[:, :3], min_bound, max_bound)
    
    return actions


def workspace_shift(actions, min_bound=[0.4, -0.3, 0.16], max_bound=[0.6, 0.2, 0.65], boundary=0.05, eps=1e-6):
    pos = actions[:, :3]
    min_bound = np.array(min_bound) + boundary  # add margin inside
    max_bound = np.array(max_bound) - boundary  # subtract margin inside
    cur_min = pos.min(axis=0)
    cur_max = pos.max(axis=0)

    scale = (max_bound - min_bound) / np.maximum(cur_max - cur_min, eps)
    pos_scaled = (pos - cur_min) * scale + min_bound

    actions[:, :3] = pos_scaled
    return actions


def unnormalize_workspace_position(actions):
    positions = actions[:, :3]
    min_position = np.array(positions).min(axis=0)
    max_bound = np.array(max_bound) - boundary  # subtract margin inside
    
    # Clip only the first 3 dimensions (x, y, z)
    actions[:, :3] = np.clip(actions[:, :3], min_bound, max_bound)
    
    return actions


def pose_eef_shift(pose):
    """
        Shift the trajectories from FastUMI-Data to fr3 in workspace
    """
    R_x180 = R.from_euler('x', -180, degrees=True)    # shift x-axis for eef
    R_y90 = R.from_euler('y', 45, degrees=True)

    x, y, z, qx, qy, qz, qw = pose.tolist()

    R_orig = R.from_quat([qx, qy, qz, qw])

    R_new = R_orig * R_x180 * R_y90

    q_new = R_new.as_quat()

    new_pose = [x, y, z, q_new[0], q_new[1], q_new[2], q_new[3]]

    return np.array(new_pose)


def align_action_workspace(actions, tag):
    if tag not in __ALIGN_CONFIG__:
        raise ValueError(f'tag {tag} not found in aligned config.')
    aligned_config = __ALIGN_CONFIG__[tag]
    aligned_actions = []
    for action in actions:
        tcp = action['action']
        # position offset
        if 'pos_offset' in aligned_config:
            for i in range(3):
                tcp[i] += aligned_config['pos_offset'][i]
        # quat rotation
        if 'quat_rotation' in aligned_config:
            quat = np.array(tcp[3:])
            base_rot1 = R.from_euler("xyz", [0, -90, 0], degrees=True).as_quat()
            base_rot2 = R.from_euler("xyz", [180, 0, 0], degrees=True).as_quat()
            result_quat =  R.from_quat(quat) * R.from_quat(base_rot1) * R.from_quat(base_rot2)
            tcp[3:] = result_quat.as_quat()
        if 'calibrate' in aligned_config:
            gripper_width = action['gripper']
            gripper_width = np.clip(gripper_width, aligned_config['calibrate'][0], aligned_config['calibrate'][1])
        tcp.append(gripper_width)
        aligned_actions.append(tcp)
    return np.array(aligned_actions)


def check_tcp_pos(actions):
    feasiblity = []
    for action in actions:
        x, y, z = action[:3]
        if x > 0.3 and z > 0.15:
            feasiblity.append(True)
        else:
            feasiblity.append(False)
    return feasiblity


def replay(args):
    if not args.compute_only:
        robot, gripper = setup()
    actions = get_action_sequence(args.file)    # action: [x y z qx qy qz qw], gripper: width
    aligned_actions = align_action_workspace(actions, tag='luming')
    execution_enabled = False
    # feasiblity = check_tcp_pos(aligned_actions)
    # indices_of_t = [index for index, value in enumerate(feasiblity) if value is True]

    for i, action in enumerate(tqdm(aligned_actions)):
        if i % 10 != 0:
            continue
        # if i < 300:
        #     continue
        if action.shape[0] == 8:
            action, gripper_width = action[:7], action[-1]
            print(f'action: {action}. gripper width: {gripper_width}')
            if args.compute_only:
                continue
            # if not feasiblity[i]:
            #     continue
            quat = action[3:7]
            cp = CartesianMotion(RobotPose(Affine(action[:3].tolist(), quat)))
            robot.move(cp)
            gripper.goTomm(gripper_width)
        elif action.shape[0] == 7:
            action = action[:7]
            quat = action[3:7]
            print(f'action: {action}.')
            if args.compute_only:
                continue
            cp = CartesianMotion(Affine(action[:3].tolist(), quat))
            robot.move(cp)


if __name__ == '__main__':
    args = parse_args()
    replay(args)