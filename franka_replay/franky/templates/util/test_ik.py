import ikpy.chain
from scipy.spatial.transform import Rotation as R


def cartesian_to_joints(robot_chain, position, quaternion, initial_joint_angles=None, **kwargs):
    """
    Convert Cartesian coordinates to robot joint angles using inverse kinematics.
    """
    rotation = R.from_quat(quaternion)
    rotation_matrix = rotation.as_matrix()

    if initial_joint_angles is None:
        initial_joint_angles = [0] * len(my_chain)

    joint_angles = robot_chain.inverse_kinematics(
        position,
        rotation_matrix,
        orientation_mode='all',
        initial_position=initial_joint_angles
    )

    return joint_angles