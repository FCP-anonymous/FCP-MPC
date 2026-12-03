import numpy as np


# Encoding -> (numpy dtype, number of channels)
_ENCODING_MAP = {
    'rgb8': (np.uint8, 3), 'rgba8': (np.uint8, 4),
    'bgr8': (np.uint8, 3), 'bgra8': (np.uint8, 4),
    'mono8': (np.uint8, 1), 'mono16': (np.uint16, 1),
    '8UC1': (np.uint8, 1), '8UC3': (np.uint8, 3),
    '16UC1': (np.uint16, 1), '32FC1': (np.float32, 1),
}


def imgmsg_to_numpy(msg):
    """Convert a sensor_msgs/Image to a numpy array without cv_bridge.

    Works on either ROS1 or ROS2 Image messages -- only reads the
    encoding/height/width/data fields, which are identical across
    versions.
    """
    dtype, channels = _ENCODING_MAP[msg.encoding]
    img = np.frombuffer(msg.data, dtype=dtype).reshape(
        msg.height, msg.width, -1 if channels > 1 else 1)
    if channels == 1:
        img = img[:, :, 0]
    return img
