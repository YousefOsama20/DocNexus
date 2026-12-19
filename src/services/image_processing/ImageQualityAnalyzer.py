import cv2
import numpy as np


class ImageQualityAnalyzer:

    """Compute image quality measurements and heuristic flags for OCR preprocessing."""
    @staticmethod
    def analyze(image, blur_threshold=100.0, contrast_threshold=40.0):

        """Estimate blur, contrast, brightness, and background illumination.

        Use Laplacian variance and pixel statistics on the input. Estimate text height
        and background variation from a downsized grayscale sample.

        Args:
            image: Nonempty grayscale or BGR image.
            blur_threshold: Laplacian variance below which an image is marked blurry.
            contrast_threshold: Intensity standard deviation below which contrast is
                marked low.

        Returns:
            A dictionary of dimensions, scalar quality measurements, and flags for blur,
            low contrast, darkness, and low resolution. The text-height estimate is None
            if no components qualify.
        """
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image
        )

        height, width = gray.shape

        blur_score = cv2.Laplacian(
            gray,
            cv2.CV_32F
        ).var()

        contrast_score = gray.std()

        brightness = gray.mean()

        dynamic_range = (
            np.percentile(gray, 95)
            - np.percentile(gray, 5)
        )

        scale = min(1.0, 800 / max(width, height))
        sample_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        sample = cv2.resize(gray, sample_size, interpolation=cv2.INTER_AREA)
        _, foreground = cv2.threshold(sample, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        _, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
        sizes = [
            h / (sample.shape[0] / height)
            for _, _, w, h, area in stats[1:]
            if 3 <= h <= sample.shape[0] / 8 and area >= 4 and w <= 5 * h
        ]
        # A local closing suppresses dark text while retaining broad shadows.
        window = max(3, (min(sample.shape) // 12) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (window, window))
        background = cv2.morphologyEx(sample, cv2.MORPH_CLOSE, kernel)
        low, high = np.percentile(background, [10, 90])

        return {
            "estimated_text_height": float(np.median(sizes)) if sizes else None,
            "illumination_range": float(high - low),
            "width": width,
            "height": height,
            "blur_score": float(blur_score),
            "contrast_score": float(contrast_score),
            "brightness": float(brightness),
            "dynamic_range": float(dynamic_range),

            "is_blurry": bool(blur_score < blur_threshold),

            "is_low_contrast": bool(
                contrast_score < contrast_threshold
            ),

            "is_dark": bool(brightness < 80),

            "is_low_resolution": bool(
                min(width, height) < 800
            )
        }
        