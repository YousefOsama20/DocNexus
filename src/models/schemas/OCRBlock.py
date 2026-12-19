from dataclasses import dataclass, field


@dataclass
class OCRBlock:
    """Represent recognized text and the region that supports it.

    Attributes:
        text: Recognized text.
        polygon: Nonempty list of two-element coordinate pairs in the current coordinate
            space.
        confidence: Provider confidence normalized to a zero-to-one scale.
        level: Recognition granularity, such as word or line.
        layout: Provider layout indices, when available.
    """
    text: str
    polygon: list[list[float]]
    confidence: float
    level: str
    layout: dict[str, int] = field(default_factory=dict)

    @property
    def bounding_box(self) -> list[float]:
        """Compute the axis-aligned extent of the evidence polygon.

        Returns:
            A list containing minimum x, minimum y, maximum x, and maximum y.

        Raises:
            ValueError: If the polygon is empty or its unpacked coordinates do not form
                two axes.
        """
        xs, ys = zip(*self.polygon)
        return [min(xs), min(ys), max(xs), max(ys)]
