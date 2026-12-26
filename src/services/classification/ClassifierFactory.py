import os
from functools import lru_cache

from .ClassificationService import ClassificationService
from .providers.RuleClassifier import RuleClassifier


def registry(ml=None, transformer=None, rules=None):
    """Assemble a rule-first classification service with optional model fallbacks.

    Args:
        ml: Trusted local joblib artifact, if enabled.
        transformer: Local Transformer checkpoint directory, if enabled.
        rules: Optional YAML override for the bundled rules.

    Returns:
        Service with rules followed by ML and then Transformer inference.

    Raises:
        OSError: If a configured artifact cannot be read.
        ValueError: If rules or checkpoint labels are incompatible.
        TypeError: If the joblib artifact has the wrong classifier type.

    Notes:
        Only load administrator-provided joblib files because deserialization can
        execute code.
    """
    providers = [RuleClassifier(rules)]
    if ml:
        from .providers.MLClassifier import MLClassifier

        providers.append(MLClassifier.load(ml))
    if transformer:
        from .providers.TransformerClassifier import TransformerClassifier

        providers.append(TransformerClassifier.load(transformer))
    return ClassificationService(*providers)


@lru_cache(maxsize=1)
def default_service():
    """Cache the default classification service for the process.

    Returns:
        Service configured from DOCNEXUS_ML, DOCNEXUS_TRANSFORMER and DOCNEXUS_RULES.

    Notes:
        Environment changes take effect after the cache is cleared or the process
        restarts.
    """
    return registry(
        os.getenv("DOCNEXUS_ML"),
        os.getenv("DOCNEXUS_TRANSFORMER"),
        os.getenv("DOCNEXUS_RULES"),
    )
