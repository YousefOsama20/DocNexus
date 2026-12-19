from dataclasses import asdict, dataclass, field

from .OCRBlock import OCRBlock


@dataclass
class OCRResult:
    """Represent selected OCR output and the evidence from provider attempts.

    Attributes:
        provider: Identifier of the selected provider, or None.
        raw_text: Recognized text in estimated reading order.
        blocks: Selected recognition blocks in the target coordinate space.
        quality: Input image quality measurements and flags.
        operations: Preprocessing operations used on the selected image, or the initial
            pipeline's operations if no output is selected.
        needs_review: Whether no attempt satisfied the acceptance threshold.
        attempts: Provider attempt records with recognition evidence or an error type.
    """
    provider: str | None = None
    raw_text: str = ""
    blocks: list[OCRBlock] = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    operations: list[str] = field(default_factory=list)
    needs_review: bool = True
    attempts: list[dict] = field(default_factory=list)

    def metadata(self) -> dict:
        """Build the OCR metadata attached to a parsed document.

        Returns:
            A dictionary containing provider and review flags, serialized blocks with
            bounding boxes, image quality, operations, and attempts.
        """
        return {
            "ocr_used": self.provider is not None,
            "ocr_provider": self.provider,
            "ocr_blocks": [
                {**asdict(block), "bounding_box": block.bounding_box}
                for block in self.blocks
            ],
            "image_quality": self.quality,
            "preprocessing_operations": self.operations,
            "needs_ocr_review": self.needs_review,
            "ocr_attempts": self.attempts,
        }
