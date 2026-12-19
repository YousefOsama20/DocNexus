from abc import ABC, abstractmethod

import numpy as np

from models.schemas.OCRBlock import OCRBlock


class BaseOCRProvider(ABC):
    """Define the recognition contract for interchangeable OCR backends."""
    @abstractmethod
    def recognize(self, image: np.ndarray, language: str) -> list[OCRBlock]:
        """Recognize text and return evidence in the input image's pixel coordinates.

        Args:
            image: Image array in the representation accepted by the provider.
            language: Language selection in the format supported by the provider.

        Returns:
            Recognition blocks containing text, confidence, and polygons in input
            pixels.
        """
