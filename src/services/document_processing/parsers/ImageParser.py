from PIL import Image, ImageOps, ImageSequence
import numpy as np
import cv2


class ImageLoader:

    MAX_PIXELS = 20_000_000
    MAX_PAGES = 100

    @classmethod
    def load(cls, file_path: str):

        with Image.open(file_path) as image:

            for index, frame in enumerate(
                ImageSequence.Iterator(image),
                start=1
            ):

                if index > cls.MAX_PAGES:
                    raise ValueError("Too many image pages")

                if frame.width * frame.height > cls.MAX_PIXELS:
                    raise ValueError("Image is too large")

                frame = ImageOps.exif_transpose(frame)

                rgba = frame.convert("RGBA")

                background = Image.new(
                    "RGBA",
                    rgba.size,
                    "white"
                )

                background.alpha_composite(rgba)

                rgb = np.array(
                    background.convert("RGB")
                )

                bgr = cv2.cvtColor(
                    rgb,
                    cv2.COLOR_RGB2BGR
                )

                yield {
                    "page_number": index,
                    "image": bgr,
                    "width": bgr.shape[1],
                    "height": bgr.shape[0]
                }