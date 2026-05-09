import math
from scipy.spatial.transform import Rotation
from franky import *


def setup():
    robot = Robot("172.16.1.2")

    # Recover from errors
    robot.recover_from_errors()
    robot.relative_dynamics_factor = 0.05

    print(f'Robot setup.')
    return robot


robot = setup()

# Cartesian Position Motion (Absolute)
tcp = robot.current_cartesian_state.pose.end_effector_pose
quat = tcp.quaternion
pos = tcp.translation
cp = CartesianMotion(Affine([0.02, 0.0, 0.0]), ReferenceType.Relative)
robot.move(cp)
print(f'Robot at {robot.current_cartesian_state.pose.end_effector_pose.translation}')