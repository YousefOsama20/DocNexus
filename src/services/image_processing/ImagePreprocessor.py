import cv2
import numpy as np

@staticmethod
def grayscale(image):

    if image.ndim == 2:
        return image.copy()

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

@staticmethod
def gaussian_filter(image, kernel_size=3):

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )


@staticmethod
def median_filter(image, kernel_size=3):

    return cv2.medianBlur(
        image,
        kernel_size
    )


@staticmethod
def adaptive_threshold(gray):

    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

@staticmethod
def otsu_threshold(gray):

    threshold, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary, float(threshold)

@staticmethod
def apply_clahe(
    gray,
    clip_limit=2.0,
    tile_grid_size=(8, 8)
):

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size
    )

    return clahe.apply(gray)

