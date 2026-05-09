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
quat = [0.732042, 0.0898858, 0.674725, 0.0279593]
cp = CartesianMotion(Affine([0.4, -0.4, 0.287], quat))
robot.move(cp)