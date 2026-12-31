from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from models.schemas.BoundingBox import Point
from models.schemas.Layout import LayoutPage, LayoutRegion, LayoutRelationship
from services.image_processing.CoordinateMapper import CoordinateMapper


@dataclass(frozen=True)
class PageRaster:
    """Pair a temporary image with its inverse transform to page coordinates.

    Attributes:
        image: The page pixels used for detection.
        map_point: Optional conversion from original raster pixels to page units,
            such as the PDF renderer's inverse scale and rotation.
        mapper: Phase 2B transforms from the original raster to the detector image.
    """

    image: np.ndarray
    map_point: Callable[[Point], Sequence[float]] | None = None
    mapper: CoordinateMapper | None = None

    def source_polygon(self, vertices: Sequence[Point]) -> list[Point]:
        """Restore detected vertices before taking their axis-aligned bounds.

        Args:
            vertices: Detector output in raster coordinates.

        Returns:
            Vertices in the page's source frame, in the supplied order.

        Raises:
            ValueError: If the mapper does not produce coordinate pairs.
        """
        if self.mapper is not None:
            vertices = self.mapper.to_original(vertices)
        if self.map_point is not None:
            vertices = [self.map_point(vertex) for vertex in vertices]
        return [(x, y) for x, y in vertices]


@dataclass
class LayoutPrediction:
    """Carry the regions and candidate relationships detected on one record."""

    regions: list[LayoutRegion] = field(default_factory=list)
    relationships: list[LayoutRelationship] = field(default_factory=list)


class BaseLayoutProvider(ABC):
    """Define the common contract for rules and optional visual detectors."""

    @abstractmethod
    def detect(
        self, page: LayoutPage, raster: PageRaster | None = None
    ) -> LayoutPrediction:
        """Predict regions using read-only page evidence.

        Args:
            page: One prepared record with page-local block IDs.
            raster: Optional pixels and mapping back to the same source record.

        Returns:
            Provider-attributed predictions with geometry in original page units.
        """

    def analyze(self, page: LayoutPage, raster: PageRaster | None = None) -> LayoutPage:
        """Attach one provider's predictions and verify local evidence links.

        Args:
            page: Prepared input in its source coordinate frame.
            raster: Optional page rendering and inverse transform.

        Returns:
            A new page with validated regions, normalized boxes and relationships.

        Raises:
            ValueError: If a prediction has inconsistent evidence or geometry.
        """
        prediction = self.detect(page, raster)
        return LayoutPage.model_validate(
            {
                **dict(page),
                "regions": prediction.regions,
                "relationships": prediction.relationships,
            }
        )
