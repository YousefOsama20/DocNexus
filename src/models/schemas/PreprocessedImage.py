from dataclasses import dataclass

import numpy as np

from services.image_processing.CoordinateMapper import CoordinateMapper


@dataclass
class PreprocessedImage:
    """Bundle image data and provenance for downstream OCR.

    Attributes:
        image: Image array produced by preprocessing, or the input if disabled.
        mapper: Transforms from which input coordinates can be recovered.
        quality: Quality measurements and flags for the input image.
        operations: Names of the operations applied in execution order.
    """
    image: np.ndarray
    mapper: CoordinateMapper
    quality: dict
    operations: list[str]
