import math
from collections.abc import Sequence

from pydantic import ConfigDict, FiniteFloat, RootModel, model_validator
from typing_extensions import Self

Point = tuple[FiniteFloat, FiniteFloat]


class BoundingBox(RootModel[tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]]):
    """Store immutable left, top, right and bottom edges as a JSON array."""

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def check_extent(self) -> Self:
        """Require a rectangle with positive area.

        Returns:
            The validated rectangle.

        Raises:
            ValueError: If either axis is empty or reversed.
        """
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Bounding box must have positive width and height")
        return self

    @classmethod
    def from_polygon(cls, polygon: Sequence[Point]) -> Self:
        """Enclose source vertices in an axis-aligned box.

        Args:
            polygon: A sequence of finite coordinate pairs.

        Returns:
            The smallest rectangle covering all vertices.

        Raises:
            ValueError: If coordinates are invalid or span no area.
        """
        xs, ys = zip(*polygon, strict=True)
        if not all(math.isfinite(v) for axis in (xs, ys) for v in axis):
            raise ValueError("Polygon coordinates must be finite")
        return cls((min(xs), min(ys), max(xs), max(ys)))

    @property
    def width(self) -> float:
        """Return the horizontal extent in the current units."""
        return self.root[2] - self.root[0]

    @property
    def height(self) -> float:
        """Return the vertical extent in the current units."""
        return self.root[3] - self.root[1]

    @property
    def area(self) -> float:
        """Return the rectangle area in square coordinate units."""
        return self.width * self.height

    @property
    def center(self) -> Point:
        """Return the center coordinates."""
        left, top, right, bottom = self.root
        return (left + right) / 2, (top + bottom) / 2

    def intersection_area(self, other: Self) -> float:
        """Measure the common area of two boxes.

        Args:
            other: Rectangle in the same coordinate space.

        Returns:
            Intersection area, or zero for disjoint or touching edges.
        """
        left, top, right, bottom = self.root
        x0, y0, x1, y1 = other.root
        width = max(0.0, min(right, x1) - max(left, x0))
        height = max(0.0, min(bottom, y1) - max(top, y0))
        return width * height

    def coverage(self, region: Self) -> float:
        """Measure how much of this box lies inside a region.

        Args:
            region: Candidate enclosing rectangle.

        Returns:
            Fraction of this rectangle covered by the region.
        """
        return self.intersection_area(region) / self.area

    def iou(self, other: Self) -> float:
        """Compare two rectangles by intersection over union.

        Args:
            other: Rectangle in the same coordinate space.

        Returns:
            Overlap divided by the combined area.
        """
        overlap = self.intersection_area(other)
        return overlap / (self.area + other.area - overlap)

    def normalized(self, width: float, height: float) -> Self | None:
        """Scale the visible rectangle to 0–1000 while preserving source precision.

        Args:
            width: Page width in the rectangle's coordinate space.
            height: Page height in the same space.

        Returns:
            A new floating-point box, or None if entirely outside the page.

        Raises:
            ValueError: If either page dimension is invalid.
        """
        if not all(math.isfinite(side) and side > 0 for side in (width, height)):
            raise ValueError("Page dimensions must be finite and positive")
        left, top, right, bottom = self.root
        left, top = max(0, left), max(0, top)
        right, bottom = min(width, right), min(height, bottom)
        if left >= right or top >= bottom:
            return None
        return type(self)(
            (
                left / width * 1000,
                top / height * 1000,
                right / width * 1000,
                bottom / height * 1000,
            )
        )
