import cv2
import numpy as np


class ImageQualityAnalyzer:

    @staticmethod
    def analyze(image):

        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image
        )

        height, width = gray.shape

        blur_score = cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()

        contrast_score = gray.std()

        brightness = gray.mean()

        dynamic_range = (
            np.percentile(gray, 95)
            - np.percentile(gray, 5)
        )

        return {
            "width": width,
            "height": height,
            "blur_score": float(blur_score),
            "contrast_score": float(contrast_score),
            "brightness": float(brightness),
            "dynamic_range": float(dynamic_range),

            "is_blurry": bool(blur_score < 100),

            "is_low_contrast": bool(
                contrast_score < 40
            ),

            "is_dark": bool(brightness < 80),

            "is_low_resolution": bool(
                min(width, height) < 800
            )
        }