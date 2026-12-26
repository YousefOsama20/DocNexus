from PIL import Image, ImageOps, ImageSequence
import cv2
import numpy as np

from helpers.config import get_settings


class ImageLoader:
    """Decode image frames into a consistent format for document processing."""
    @classmethod
    def load(cls, file_path: str, settings=None):
        """Decode image frames lazily in display orientation.

        Args:
            file_path: Path to a Pillow-compatible image.
            settings: Optional settings for frame and pixel limits, defaulting to
                application settings.

        Yields:
            Dictionaries with one-based page_number, BGR image, width and height after
            EXIF orientation.

        Raises:
            OSError: If Pillow cannot open or decode the file.
            ValueError: If the frame count or source pixel count exceeds its configured
                limit.

        Notes:
            Composite transparent pixels over white.
        """
        settings = settings or get_settings()
        with Image.open(file_path) as image:
            for index, frame in enumerate(ImageSequence.Iterator(image), start=1):
                if index > settings.PDF_MAX_OCR_PAGES:
                    raise ValueError("Too many image pages")
                if frame.width * frame.height > settings.IMAGE_MAX_PIXELS:
                    raise ValueError("Image is too large")

                rgba = ImageOps.exif_transpose(frame).convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                background.alpha_composite(rgba)
                bgr = cv2.cvtColor(np.asarray(background), cv2.COLOR_RGBA2BGR)
                yield {
                    "page_number": index,
                    "image": bgr,
                    "width": bgr.shape[1],
                    "height": bgr.shape[0],
                }
