import cv2
import numpy as np


class ImageGeometry:

    """Provide geometric image operations and the transforms needed to map evidence."""
    @staticmethod
    def estimate_skew(gray):

        """Estimate small image skew from near-horizontal edge segments.

        Args:
            gray: Grayscale image suitable for OpenCV edge detection.

        Returns:
            The median segment angle in degrees, or zero if no segments fall within 15
            degrees of horizontal.
        """
        edges = cv2.Canny(gray, 50, 150)

        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=80, minLineLength=40, maxLineGap=10 )

        if lines is None:
            return 0.0

        angles = []

        for line in lines:

            x1, y1, x2, y2 = line[0]

            angle = np.degrees(
                np.arctan2(
                    y2 - y1,
                    x2 - x1
                )
            )

            angle = (angle + 90) % 180 - 90

            if abs(angle) <= 15:
                angles.append(angle)

        return (float(np.median(angles))
            if angles
            else 0.0
        )

    @staticmethod
    def rotate(image, angle):

        """Rotate an image about its center and expand the canvas to fit.

        Args:
            image: Grayscale or BGR input image.
            angle: Rotation in degrees, positive counterclockwise.

        Returns:
            The rotated image with a white border and its 3-by-3 forward transform.
        """
        h, w = image.shape[:2]

        center = ((w - 1) / 2, (h - 1) / 2)

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0
        )

        cos = abs(matrix[0, 0])
        sin = abs(matrix[0, 1])

        new_w = int(np.ceil(h * sin + w * cos - 1e-9))
        new_h = int(np.ceil(h * cos + w * sin - 1e-9))

        matrix[0, 2] += (new_w - 1) / 2 - center[0]
        matrix[1, 2] += (new_h - 1) / 2 - center[1]

        rotated = cv2.warpAffine(
            image,
            matrix,
            (new_w, new_h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255.0, 255.0, 255.0)
        )

        transform = np.vstack([
            matrix,
            [0, 0, 1]
        ])

        return rotated, transform

    @staticmethod
    def perspective_correction(image, corners, max_pixels=20_000_000):

        """Warp a document quadrilateral into a rectangular image.

        Args:
            image: Source image containing the document.
            corners: Four source pixel coordinates ordered top-left, top-right,
                bottom-right, and bottom-left.
            max_pixels: Maximum area of the output image in pixels.

        Returns:
            The rectified image and the 3-by-3 source-to-output homography.

        Raises:
            ValueError: If the corners have the wrong shape, either output dimension is
                below two pixels, or the output exceeds max_pixels.
        """
        src = np.asarray(
            corners,
            dtype=np.float32
        )

        if src.shape != (4, 2):
            raise ValueError("Four corners required")

        # Top-left, top-right,
        # bottom-right, bottom-left

        tl, tr, br, bl = src

        width = int(max(
            np.linalg.norm(tr - tl),
            np.linalg.norm(br - bl)
        ))

        height = int(max(
            np.linalg.norm(bl - tl),
            np.linalg.norm(br - tr)
        ))

        if width < 2 or height < 2:
            raise ValueError("Invalid document dimensions")

        if width * height > max_pixels:
            raise ValueError("Output image too large")

        dst = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ], dtype=np.float32)

        matrix = cv2.getPerspectiveTransform(
            src,
            dst
        )

        corrected = cv2.warpPerspective(
            image,
            matrix,
            (width, height)
        )

        return corrected, matrix

    @staticmethod
    def find_document_corners(gray):
        """Find a likely document outline in a grayscale image.

        Examine the ten largest contours on an edge map. A candidate must be convex with
        four vertices and cover 40 to 95 percent of the sampled image.

        Args:
            gray: Grayscale document photograph or scan.

        Returns:
            Four corners in source pixels, ordered around the contour starting with the
            smallest x-plus-y coordinate, or None if no candidate qualifies.
        """
        height, width = gray.shape
        scale = min(1.0, 1000 / max(height, width))
        sample_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        sample = cv2.resize(gray, sample_size, interpolation=cv2.INTER_AREA) if scale < 1 else gray
        edges = cv2.Canny(cv2.GaussianBlur(sample, (5, 5), 0), 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
            area = cv2.contourArea(contour) / sample.size
            if not 0.4 <= area <= 0.95:
                continue
            perimeter = cv2.arcLength(contour, True)
            polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            points = polygon.reshape(4, 2).astype(np.float32)
            dx, dy = (points - points.mean(axis=0)).T
            angles = np.arctan2(dy, dx)
            points = points[np.argsort(angles)]
            points = np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)
            return points * np.array([width / sample.shape[1], height / sample.shape[0]])
        return None

    @staticmethod
    def crop(image, left, top, right, bottom):
        """Crop an image and compute the origin shift for its coordinates.

        Args:
            image: Source image to crop.
            left: Inclusive left column.
            top: Inclusive top row.
            right: Exclusive right column.
            bottom: Exclusive bottom row.

        Returns:
            A copy of the cropped pixels and the 3-by-3 translation from source
            coordinates.

        Raises:
            ValueError: If the bounds are empty, inverted, or outside the image.
        """
        height, width = image.shape[:2]
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("Crop bounds must lie inside the image")
        transform = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], dtype=np.float64)
        return image[top:bottom, left:right].copy(), transform
