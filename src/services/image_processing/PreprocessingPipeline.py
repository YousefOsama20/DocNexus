import cv2
import numpy as np

from models.schemas.PreprocessedImage import PreprocessedImage
from . import ImagePreprocessor as filters
from .CoordinateMapper import CoordinateMapper
from .ImageGeometry import ImageGeometry
from .ImageQualityAnalyzer import ImageQualityAnalyzer


class PreprocessingPipeline:
    """Prepare document images for OCR while tracking geometric transformations.

    Attributes:
        settings: Image quality thresholds, enabled operations, and pixel limits.
    """
    def __init__(self, settings):
        """Store the settings used to select and constrain preprocessing operations.

        Args:
            settings: Application settings for image analysis and transformations.
        """
        self.settings = settings

    def process(self, image, orientation=None, detect_perspective=True):
        """Prepare an image for OCR and track each geometric transformation.

        Args:
            image: Nonempty grayscale or BGR image.
            orientation: Optional callback returning clockwise correction in degrees.
                Only 90, 180 and 270 trigger rotation.
            detect_perspective: Whether to search for an outline when perspective
                correction is enabled.

        Returns:
            Processed pixels, inverse coordinate mapper, input quality measurements and
            operation names.

        Raises:
            ValueError: If perspective correction produces invalid dimensions or exceeds
                the pixel budget.

        Notes:
            Measure quality even when transformations are disabled. Otherwise rectify
            and rotate as configured, deskew angles of at least half a degree and choose
            adaptive thresholding or contrast enhancement from input quality. Enlarge
            small images by at most two times within the pixel budget.

        Examples:
            result = PreprocessingPipeline(settings).process(image)
            original = result.mapper.to_original([[10, 20], [30, 40]])
        """
        settings = self.settings
        quality = ImageQualityAnalyzer.analyze(
            image, settings.IMAGE_BLUR_THRESHOLD, settings.IMAGE_CONTRAST_THRESHOLD
        )
        result = PreprocessedImage(image, CoordinateMapper(), quality, [])
        if not settings.IMAGE_PREPROCESSING_ENABLED:
            return result

        gray = filters.grayscale(image)
        result.operations.append("grayscale")
        if detect_perspective and settings.IMAGE_PERSPECTIVE_CORRECTION_ENABLED:
            corners = ImageGeometry.find_document_corners(gray)
            if corners is not None:
                gray, matrix = ImageGeometry.perspective_correction(
                    gray, corners, settings.IMAGE_MAX_PIXELS
                )
                result.mapper.add_transform(matrix)
                result.operations.append("perspective")

        if orientation is not None and settings.IMAGE_ORIENTATION_DETECTION_ENABLED:
            angle = orientation(gray)
            if angle in {90, 180, 270}:
                # Tesseract OSD reports the clockwise correction.
                gray, matrix = ImageGeometry.rotate(gray, -angle)
                result.mapper.add_transform(matrix)
                result.operations.append("orientation")

        if settings.IMAGE_DESKEW_ENABLED:
            angle = ImageGeometry.estimate_skew(gray)
            if abs(angle) >= 0.5:
                rotated, matrix = ImageGeometry.rotate(gray, angle)
                if rotated.size <= settings.IMAGE_MAX_PIXELS:
                    gray = rotated
                    result.mapper.add_transform(matrix)
                    result.operations.append("deskew")

        if quality["illumination_range"] > 40 and min(gray.shape) >= 31:
            gray = filters.adaptive_threshold(gray)
            result.operations.append("adaptive_threshold")
        elif quality["is_low_contrast"]:
            gray = filters.apply_clahe(gray)
            result.operations.append("clahe")

        height, width = gray.shape
        scale = min(2, 800 / min(width, height))
        if scale > 1:
            new_width, new_height = round(width * scale), round(height * scale)
            if new_width * new_height <= settings.IMAGE_MAX_PIXELS:
                gray = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                # OpenCV aligns pixel centers during resize.
                sx, sy = new_width / width, new_height / height
                result.mapper.add_transform(np.array([
                    [sx, 0, (sx - 1) / 2],
                    [0, sy, (sy - 1) / 2],
                    [0, 0, 1],
                ]))
                result.operations.append("resize")

        result.image = gray
        return result
