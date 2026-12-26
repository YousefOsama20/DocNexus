from abc import ABC, abstractmethod

from models.schemas.Classification import Prediction


class BaseClassifier(ABC):
    """Define the provider contract for whole-document classification.

    Attributes:
        method: Provider method identifier.
        version: Rule set or model version.
    """
    method: str
    version: str

    @abstractmethod
    def predict(self, text: str) -> Prediction:
        """Classify a whole document while preserving line breaks.

        Args:
            text: Document text in reading order.

        Returns:
            Predicted type or rejection with provider-specific evidence.
        """
