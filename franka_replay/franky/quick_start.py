import math
from scipy.spatial.transform import Rotation
from franky import Affine, Robot, ReferenceType, CartesianMotion
import numpy as np
robot = Robot("172.16.1.2")  # Replace this with your robot's IP

# Let's start slow (this lets the robot use a maximum of 5% of its velocity, acceleration, and jerk limits)
robot.relative_dynamics_factor = 0.05
# quat_1 = Rotation.from_euler("xyz", [180, -30, 0], degrees=True).as_quat()
quat_1 = np.array([0.019854586649466946, 0.020264194893635002, 0.020834808845737643, 0.9993803422794814])
trans_0 = Rotation.from_euler("xyz", [180, 0, 0], degrees=True).as_quat()
trans_1 = Rotation.from_euler("xyz", [0, -90, 0], degrees=True).as_quat()
trans_2 = Rotation.from_euler("xyz", [0, 0, 180], degrees=True).as_quat()

#  0.30036187  0.08674323  0.33275936 -0.01533643  0.75801917  0.0217912
#   0.65168771

result_quat =  Rotation.from_quat(quat_1) * Rotation.from_quat(trans_1) * Rotation.from_quat(trans_0) * Rotation.from_quat(trans_2)
# result_quat = Rotation.from_quat(quat_1)
# 0.2828912147785948 -0.049519845892121724 0.2174681603540649 0.6802402669867289 -0.07852954345978247 -0.07308890121239424 0.7250960643207125

xyz_offset = [0.06, 0, 0.27]
result_quat_as_quat = result_quat.as_quat()

# Move the robot 20cm along the relative X-axis of its end-effector
motion = CartesianMotion(Affine([0.55036187,  0.03674323, 0.45275936], result_quat_as_quat))
robot.move(motion)

# x + 0.12 z+0.24