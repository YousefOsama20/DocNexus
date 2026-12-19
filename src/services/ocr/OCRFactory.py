from models.enums.OCRProviderEnum import OCRProviderEnum
from .providers.PaddleOCRProvider import PaddleOCRProvider
from .providers.TesseractProvider import TesseractProvider


class OCRFactory:
    """Construct OCR adapters from their configured provider identifiers."""
    @staticmethod
    def create(provider, settings):
        """Instantiate an OCR provider adapter.

        Args:
            provider: Identifier accepted by OCRProviderEnum.
            settings: Application settings passed to the adapter.

        Returns:
            A provider instance corresponding to the identifier.

        Raises:
            ValueError: If the provider identifier is unrecognized.
        """
        providers = {
            OCRProviderEnum.PADDLEOCR: PaddleOCRProvider,
            OCRProviderEnum.TESSERACT: TesseractProvider,
        }
        return providers[OCRProviderEnum(provider)](settings)
