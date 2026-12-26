import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from models.enums.DocumentTypeEnum import KNOWN
from models.schemas.Classification import Prediction
from services.classification.BaseClassifier import BaseClassifier


class CalibratedClassifier(BaseClassifier):
    """Calibrate model scores and reject uncertain predictions.

    Attributes:
        temperature: Divisor applied to logits before softmax.
        threshold: Minimum winning probability.
        margin: Minimum gap between the two leading probabilities.
    """

    temperature = 1.0
    threshold = 0.65
    margin = 0.15

    def logits(self, texts):
        """Compute raw class scores in a concrete provider.

        Args:
            texts: Batch of document texts.

        Returns:
            Matrix with one row per document and columns in KNOWN order.

        Raises:
            NotImplementedError: If the provider has no scoring implementation.
        """
        raise NotImplementedError

    def probabilities(self, texts):
        """Convert model scores to calibrated probabilities.

        Args:
            texts: Batch of document texts.

        Returns:
            Probability matrix in KNOWN order with each row normalized independently.
        """
        return softmax(self.logits(texts) / self.temperature, axis=1)

    def calibrate(self, validation):
        """Fit temperature and tune acceptance criteria in place.

        Args:
            validation: Held-out labeled samples with known classes for fitting and
                unknowns for rejection tuning.

        Notes:
            Minimize negative log likelihood on known labels. Then search probability
            and margin pairs on all examples, rewarding correct acceptance by one point,
            penalizing false acceptance by four and assigning zero to review.
        """
        logits = self.logits([r.text for r in validation])
        labels = np.array(
            [KNOWN.index(r.label) if r.label in KNOWN else -1 for r in validation]
        )
        idx = np.where(labels >= 0)[0]

        def loss(t):
            """Measure calibration loss on known validation labels.

            Args:
                t: Candidate temperature between 0.1 and 10.

            Returns:
                Mean negative log probability of the expected classes.
            """
            return -log_softmax(logits[idx] / t, axis=1)[
                np.arange(len(idx)), labels[idx]
            ].mean()

        self.temperature = float(
            minimize_scalar(loss, bounds=(0.1, 10), method="bounded").x
        )
        probs = softmax(logits / self.temperature, axis=1)
        best = probs.argmax(axis=1)
        top = np.sort(probs, axis=1)[:, -2:]

        def utility(pair):
            """Score a candidate rejection policy.

            Args:
                pair: Minimum probability and winning margin.

            Returns:
                Mean utility across validation documents.
            """
            threshold, margin = pair
            accepted = (top[:, 1] >= threshold) & (top[:, 1] - top[:, 0] >= margin)
            # Penalize false automation more heavily than review.
            return float(np.where(accepted, np.where(best == labels, 1, -4), 0).mean())

        self.threshold, self.margin = max(
            (
                (p, m)
                for p in (0.55, 0.65, 0.75, 0.85, 0.95, 1.0)
                for m in (0.1, 0.2, 0.3)
            ),
            key=utility,
        )

    def settings(self):
        """Export the model version and calibration parameters.

        Returns:
            Dictionary containing version, temperature, threshold and margin.
        """
        return {
            k: getattr(self, k)
            for k in ("version", "threshold", "temperature", "margin")
        }

    def predict(self, text):
        """Accept a prediction only when both confidence tests pass.

        Args:
            text: Complete document text.

        Returns:
            Prediction with known-class probabilities or an unknown result for invalid
            scores or low confidence.
        """
        probs = self.probabilities([text])[0]
        if len(probs) != len(KNOWN) or not np.isfinite(probs).all():
            return Prediction(reason="invalid_scores")
        second, first = np.argsort(probs)[-2:]
        result = Prediction(
            probabilities=dict(zip(KNOWN, map(float, probs))), reason="low_confidence"
        )
        if (
            probs[first] >= self.threshold
            and probs[first] - probs[second] >= self.margin
        ):
            result.label = KNOWN[first]
            result.reason = "model_match"
        return result
