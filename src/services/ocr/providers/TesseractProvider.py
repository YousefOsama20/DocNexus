import csv
import io
import re
import subprocess

import cv2

from models.schemas.OCRBlock import OCRBlock
from ..BaseOCRProvider import BaseOCRProvider


class TesseractProvider(BaseOCRProvider):
    """Run recognition and orientation detection through the Tesseract executable.

    Attributes:
        settings: Executable, language data, engine mode, segmentation mode, and timeout
            settings.
    """
    def __init__(self, settings):
        """Store the command and recognition settings for subsequent calls.

        Args:
            settings: Application settings for Tesseract.
        """
        self.settings = settings

    def _run(self, image, arguments):
        """Send a PNG image to Tesseract through standard input.

        Args:
            image: Image that OpenCV can encode as PNG.
            arguments: Additional Tesseract command-line arguments passed without shell
                expansion.

        Returns:
            Standard output decoded as UTF-8.

        Raises:
            ValueError: If PNG encoding reports failure.
            OSError: If the executable cannot be started.
            subprocess.CalledProcessError: If Tesseract exits unsuccessfully.
            subprocess.TimeoutExpired: If Tesseract exceeds the configured timeout.
            UnicodeDecodeError: If standard output is invalid UTF-8.
        """
        success, png = cv2.imencode(".png", image)
        if not success:
            raise ValueError("Unable to encode OCR image")
        command = [self.settings.TESSERACT_CMD or "tesseract", "stdin", "stdout", *arguments]
        result = subprocess.run(
            command, input=png.tobytes(), capture_output=True, check=True,
            timeout=self.settings.OCR_TIMEOUT_SECONDS,
        )
        return result.stdout.decode("utf-8")

    def orientation(self, image):
        """Estimate the clockwise correction needed to make an image upright.

        Args:
            image: Input image for Tesseract orientation and script detection.

        Returns:
            The reported correction in degrees when confidence is at least 10, otherwise
            zero. Execution and subprocess failures also return zero.

        Notes:
            Orientation detection requires the Tesseract osd language data.
        """
        try:
            output = self._run(image, ["-l", "osd", "--psm", "0"])
        except (OSError, subprocess.SubprocessError):
            return 0
        match = re.search(r"^Rotate: (\d+)", output, re.MULTILINE)
        confidence = re.search(r"^Orientation confidence: ([\d.]+)", output, re.MULTILINE)
        return int(match[1]) if match and confidence and float(confidence[1]) >= 10 else 0

    def recognize(self, image, language):
        """Recognize words from Tesseract TSV output.

        Args:
            image: Grayscale or BGR input image.
            language: An en or ar code, or plus-separated codes. Ignored when
                TESSERACT_LANGUAGES is set.

        Returns:
            Word-level blocks with rectangular polygons, normalized confidence, and
            layout identifiers.

        Raises:
            KeyError: If a language code has no mapping and no language override is
                configured.
            ValueError: If PNG encoding fails or Tesseract returns invalid TSV or
                numeric fields.
            OSError: If the executable cannot be started.
            subprocess.CalledProcessError: If Tesseract exits unsuccessfully.
            subprocess.TimeoutExpired: If Tesseract exceeds the configured timeout.
        """
        codes = {"en": "eng", "ar": "ara"}
        languages = self.settings.TESSERACT_LANGUAGES or "+".join(
            codes[code] for code in language.split("+")
        )
        output = self._run(image, [
            "-l", languages, "--oem", str(self.settings.TESSERACT_OEM),
            "--psm", str(self.settings.TESSERACT_PSM), "-c", "tessedit_create_tsv=1",
        ])
        rows = csv.DictReader(io.StringIO(output), delimiter="\t", quoting=csv.QUOTE_NONE)
        if not rows.fieldnames or not {"level", "text", "conf"}.issubset(rows.fieldnames):
            raise ValueError("Tesseract did not return TSV output")

        blocks = []
        for row in rows:
            if row["level"] != "5" or not row["text"].strip():
                continue
            confidence = float(row["conf"])
            if confidence < 0:
                continue
            x, y, width, height = (int(row[key]) for key in ("left", "top", "width", "height"))
            blocks.append(OCRBlock(
                row["text"].strip(),
                [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
                confidence / 100,
                "word",
                {key: int(row[key]) for key in ("block_num", "par_num", "line_num", "word_num")},
            ))
        return blocks
