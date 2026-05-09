import pyrobotiqgripper

gripper = pyrobotiqgripper.RobotiqGripper(
    # portname='/dev/ttyUSB0'
)
gripper.reset()    # reset gripper in case incomplete exit
gripper.activate()    # gripper init


gripper.calibrate(0, 85)

gripper.open()
# gripper.close()
# gripper.goTo(235)
# position_in_bit = gripper.getPosition()
# print(position_in_bit)

gripper.goTomm(85)
position_in_mm = gripper.getPositionmm()
print(position_in_mm)