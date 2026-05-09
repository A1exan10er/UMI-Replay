import argparse
import franky
from franky import Robot
import pyrobotiqgripper

def setup():
    robot = Robot("172.16.1.2")

    # Recover from errors
    robot.recover_from_errors()
    robot.relative_dynamics_factor = 0.05

    print(f'Robot setup.')
    gripper = pyrobotiqgripper.RobotiqGripper(
        portname='/dev/ttyUSB0'
    )
    gripper.reset()    # reset gripper in case incomplete exit
    gripper.activate()    # gripper init
    gripper.calibrate(0, 85)
    return robot, gripper


def get_robot_state(robot):
    robot_states = {}
    cartesian_state = robot.current_cartesian_state
    robot_pose = cartesian_state.pose  # Contains end-effector pose and elbow position
    ee_pose = robot_pose.end_effector_pose
    elbow_pos = robot_pose.elbow_state
    robot_velocity = cartesian_state.velocity  # Contains end-effector twist and elbow velocity
    ee_twist = robot_velocity.end_effector_twist
    elbow_vel = robot_velocity.elbow_velocity


    # Get the robot's joint state
    joint_state = robot.current_joint_state
    joint_pos = joint_state.position
    joint_vel = joint_state.velocity

    robot_states['cartesian_state'] = cartesian_state
    robot_states['robot_pose'] = robot_pose
    robot_states['ee_pose'] = ee_pose    # x y z qx qy qz qw
    robot_states['elbow_pos'] = elbow_pos
    robot_states['robot_velocity'] = robot_velocity
    robot_states['ee_twist'] = ee_twist
    robot_states['elbow_vel'] = elbow_vel
    robot_states['joint_state'] = joint_state
    robot_states['joint_pos'] = joint_pos    # 7D
    robot_states['joint_vel'] = joint_vel
    print(ee_pose.quaternion)
    return robot_states

        
if __name__ == '__main__':
    robot, gripper = setup()
    robot_states = get_robot_state(robot)
    for k, v in robot_states.items():
        print(f'{k}: {v}')
    
    gripper.goTomm(85)
    position_in_mm = gripper.getPositionmm()
    print(f'gripper width: {position_in_mm}')