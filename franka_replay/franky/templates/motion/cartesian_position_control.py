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
quat = Rotation.from_euler("xyz", [180, 0, 0], degrees=True).as_quat()
cp = CartesianMotion(Affine([0.5, 0.0, 0.65], quat))
robot.move(cp)