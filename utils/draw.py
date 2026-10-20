import cv2
import numpy as np

from typing import List


def draw_cube(image: np.ndarray, yaw: float, pitch: float, roll: float, bbox: List[int], size: int = 150) -> None:
    """
    Plots a 3D pose cube on a given image based on yaw, pitch, and roll angles.

    All 8 vertices are computed symmetrically around the bounding box center
    so the cube stays centered on the face at any rotation.

    Args:
        image (np.array): The input image where the cube will be drawn.
        yaw (float): The yaw angle in degrees.
        pitch (float): The pitch angle in degrees.
        roll (float): The roll angle in degrees.
        bbox (List[int]): Bounding box coordinates as [x_min, y_min, x_max, y_max].
        size (float, optional): Size of the cube. Defaults to 150.
    """
    yaw_r, pitch_r, roll_r = np.radians([-yaw, pitch, roll])

    x_min, y_min, x_max, y_max = bbox
    cx = (x_min + x_max) * 0.5
    cy = (y_min + y_max) * 0.5
    h = size * 0.5

    cos_y, sin_y = np.cos(yaw_r), np.sin(yaw_r)
    cos_p, sin_p = np.cos(pitch_r), np.sin(pitch_r)
    cos_r, sin_r = np.cos(roll_r), np.sin(roll_r)

    ex = np.array([cos_y * cos_r, cos_p * sin_r + cos_r * sin_p * sin_y])
    ey = np.array([-cos_y * sin_r, cos_p * cos_r - sin_p * sin_y * sin_r])
    ez = np.array([sin_y, -cos_y * sin_p])

    center = np.array([cx, cy])

    def _pt(v: np.ndarray) -> tuple:
        return (int(v[0]), int(v[1]))

    f0 = center + h * (-ex - ey - ez)
    f1 = center + h * (+ex - ey - ez)
    f2 = center + h * (+ex + ey - ez)
    f3 = center + h * (-ex + ey - ez)
    b0 = center + h * (-ex - ey + ez)
    b1 = center + h * (+ex - ey + ez)
    b2 = center + h * (+ex + ey + ez)
    b3 = center + h * (-ex + ey + ez)

    red = (0, 0, 255)
    green = (0, 255, 0)
    blue = (255, 0, 0)

    # Front face at head (red)
    cv2.line(image, _pt(f0), _pt(f1), red, 2)
    cv2.line(image, _pt(f1), _pt(f2), red, 2)
    cv2.line(image, _pt(f2), _pt(f3), red, 2)
    cv2.line(image, _pt(f3), _pt(f0), red, 2)

    # Back face in looking direction (green)
    cv2.line(image, _pt(b0), _pt(b1), green, 2)
    cv2.line(image, _pt(b1), _pt(b2), green, 2)
    cv2.line(image, _pt(b2), _pt(b3), green, 2)
    cv2.line(image, _pt(b3), _pt(b0), green, 2)

    # Side edges (blue)
    cv2.line(image, _pt(f0), _pt(b0), blue, 2)
    cv2.line(image, _pt(f1), _pt(b1), blue, 2)
    cv2.line(image, _pt(f2), _pt(b2), blue, 2)
    cv2.line(image, _pt(f3), _pt(b3), blue, 2)


def draw_axis(image: np.ndarray, yaw: float, pitch: float, roll: float, bbox: List[int], size_ratio: float = 0.5) -> None:
    """
    Draws 3D coordinate axes on a 2D image based on yaw, pitch, and roll angles.

    Args:
        image (numpy.ndarray): The image to draw on.
        yaw (float): Yaw angle in degrees.
        pitch (float): Pitch angle in degrees.
        roll (float): Roll angle in degrees.
        bbox (List[int]): Bounding box [x_min, y_min, x_max, y_max].
        size_ratio (float, optional): Scaling factor for the axis length. Defaults to 0.5.
    """
    # Convert angles from degrees to radians
    yaw, pitch, roll = np.radians([-yaw, pitch, roll])

    # Bounding box calculations
    x_min, y_min, x_max, y_max = bbox
    tdx = int(x_min + (x_max - x_min) * 0.5)
    tdy = int(y_min + (y_max - y_min) * 0.5)

    bbox_size = min(x_max - x_min, y_max - y_min)
    size = bbox_size * size_ratio

    # Pre-compute trigonometric values
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    cos_pitch = np.cos(pitch)
    sin_pitch = np.sin(pitch)
    cos_roll = np.cos(roll)
    sin_roll = np.sin(roll)

    # X-Axis | drawn in red
    x1 = int(size * (cos_yaw * cos_roll) + tdx)
    y1 = int(size * (cos_pitch * sin_roll + cos_roll * sin_pitch * sin_yaw) + tdy)

    # Y-Axis | drawn in green
    x2 = int(size * (-cos_yaw * sin_roll) + tdx)
    y2 = int(size * (cos_pitch * cos_roll - sin_pitch * sin_yaw * sin_roll) + tdy)

    # Z-Axis | drawn in blue
    x3 = int(size * sin_yaw + tdx)
    y3 = int(size * (-cos_yaw * sin_pitch) + tdy)

    cv2.line(image, (tdx, tdy), (x1, y1), (0, 0, 255), 2)  # Red (X-axis)
    cv2.line(image, (tdx, tdy), (x2, y2), (0, 255, 0), 2)  # Green (Y-axis)
    cv2.line(image, (tdx, tdy), (x3, y3), (255, 0, 0), 2)  # Blue (Z-axis)
