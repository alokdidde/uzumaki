"""Robot-side perception: from camera images to object positions, for any robot.

Nothing in this package reads a simulator. It takes what a real robot has, images from its depth
cameras and where those cameras are (from the robot's own joint readings and base pose), and
returns what it found. Every depth sensor is reduced to the same thing, 3D points in the room
frame, so the object finder and the grip skill do not care which robot or camera made them.

- ``uzumaki.perception.geometry``: camera intrinsics, camera poses and depth-to-points.
- ``uzumaki.perception.stereo``: depth from a rectified infrared stereo pair by image matching
  (semi-global block matching), as an active stereo camera computes it.
- ``uzumaki.perception.objects``: support surfaces and the objects standing on them, from points.

A robot description names its cameras (``StereoMount``: where it is mounted, field of view,
resolution, baseline); ``Perception`` is the swappable interface a world asks for detections.
"""

from uzumaki.perception.geometry import CameraPose, Intrinsics, points_from_depth
from uzumaki.perception.objects import Detection, PointCloudFinder, find_objects
from uzumaki.perception.stereo import StereoMount, depth_from_pair

__all__ = [
    "CameraPose",
    "Detection",
    "Intrinsics",
    "PointCloudFinder",
    "StereoMount",
    "depth_from_pair",
    "find_objects",
    "points_from_depth",
]
