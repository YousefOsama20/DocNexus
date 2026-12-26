import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from models.enums.DocumentTypeEnum import KNOWN
from services.classification.Confidence import CalibratedClassifier
from services.classification.TextNormalizer import normalize


class MLClassifier(CalibratedClassifier):
    """Classify documents using TF-IDF features and a supervised estimator.

    Attributes:
        pipeline: Feature union and fitted estimator.
        version: Identifier encoding the features and algorithm.
    """
    method = "tfidf"

    def __init__(self, algorithm, features):
        """Build an unfitted text classification pipeline.

        Args:
            algorithm: Estimator key, one of logreg, svm or nb.
            features: Word unigrams and bigrams (word), character n-grams (char) or
                both.

        Raises:
            KeyError: If the estimator key is unknown.
        """
        self.version = f"tfidf-{features}-{algorithm}-v1"
        estimators = {
            "logreg": LogisticRegression(max_iter=1000, random_state=42),
            "svm": LinearSVC(random_state=42),
            "nb": MultinomialNB(alpha=0.1),
        }
        vectors = {
            "word": TfidfVectorizer(
                preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True
            ),
            "char": TfidfVectorizer(
                preprocessor=normalize,
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
            ),
        }
        self.pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [(k, v) for k, v in vectors.items() if features in (k, "both")]
                    ),
                ),
                ("classifier", estimators[algorithm]),
            ]
        )

    def fit(self, train, validation):
        """Fit the estimator and calibrate the resulting scores.

        Args:
            train: Labeled examples covering all known types. Unknown samples are
                excluded.
            validation: Held-out samples for temperature and rejection tuning.

        Returns:
            The fitted classifier.

        Raises:
            ValueError: If training lacks a known class or usable vocabulary.
        """
        data = [r for r in train if r.label in KNOWN]
        self.pipeline.fit([r.text for r in data], [KNOWN.index(r.label) for r in data])
        if list(self.pipeline.classes_) != list(range(len(KNOWN))):
            raise ValueError("Training requires every known class")
        self.calibrate(validation)
        return self

    def logits(self, texts):
        """Score a batch using the fitted estimator.

        Args:
            texts: Document texts to vectorize.

        Returns:
            Decision scores or Naive Bayes log probabilities in KNOWN order.

        Notes:
            Assign zero logits to documents with no recognized features.
        """
        features = self.pipeline[0].transform(texts)
        model = self.pipeline[1]
        logits = (
            model.predict_log_proba(features)
            if isinstance(model, MultinomialNB)
            else model.decision_function(features)
        )
        # Don't let the learned intercept decide on a completely unseen vocabulary.
        logits[np.asarray(features.getnnz(axis=1)) == 0] = 0
        return logits

    def save(self, path):
        """Serialize the classifier and its calibration using compressed joblib.

        Args:
            path: Destination artifact path.

        Raises:
            OSError: If the artifact cannot be written.
        """
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path):
        # Administrator-provided local artifacts only. Never accept uploads as models.
        """Restore a classifier from a trusted joblib artifact.

        Args:
            path: Administrator-controlled model path.

        Returns:
            Deserialized classifier.

        Raises:
            TypeError: If the object is not an instance of the requested classifier.
            OSError: If the file cannot be read.

        Notes:
            Joblib loading can execute code. Never load user uploads.
        """
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError("Wrong classifier type")
        return model
