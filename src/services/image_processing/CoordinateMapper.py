import cv2
import numpy as np


class CoordinateMapper:

    """Track image transforms so OCR evidence can be mapped back to source pixels.

    Attributes:
        matrix: Composite 3-by-3 homogeneous matrix mapping source points to the current
            image.
    """
    def __init__(self):

        """Initialize the composite transformation to the identity."""
        self.matrix = np.eye(
            3,
            dtype=np.float64
        )

    def add_transform(self, matrix):

        """Compose a forward transform after the transforms already recorded.

        Args:
            matrix: Array-like 3-by-3 homogeneous transform from the current image to
                the next image.

        Raises:
            ValueError: If the matrix cannot be converted to floating point or does not
                have shape (3, 3).
        """
        matrix = np.asarray(
            matrix,
            dtype=np.float64
        )

        if matrix.shape != (3, 3):
            raise ValueError("Invalid transform")

        self.matrix = matrix @ self.matrix

    def to_original(self, polygon):

        """Invert the composite transform and map vertices to source coordinates.

        Args:
            polygon: Array-like sequence of x and y pairs in the transformed image.

        Returns:
            A list of two-element source coordinates in vertex order.

        Raises:
            numpy.linalg.LinAlgError: If the composite transform is singular.
            ValueError: If the polygon cannot be converted and reshaped into coordinate
                pairs.
        """
        inverse = np.linalg.inv(
            self.matrix
        )

        points = np.asarray(
            polygon,
            dtype=np.float64
        ).reshape(-1, 1, 2)

        original = cv2.perspectiveTransform(
            points,
            inverse
        )

        return original.reshape(-1, 2).tolist()