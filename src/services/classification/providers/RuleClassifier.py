import re
from pathlib import Path

import yaml

from models.enums.DocumentTypeEnum import KNOWN
from models.schemas.Classification import Prediction
from services.classification.BaseClassifier import BaseClassifier
from services.classification.TextNormalizer import normalize


def phrases(values):
    """Compile normalized literal phrases with word boundaries.

    Args:
        values: Phrases to match, longest first after normalization.

    Returns:
        Regular expression that prevents matches inside larger words.
    """
    words = sorted(map(normalize, values), key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, words)) + r")(?!\w)")


class RuleClassifier(BaseClassifier):
    """Classify documents with weighted bilingual rules.

    Attributes:
        rules: Compiled title, field, pattern and exclusion matchers by type.
        weights: Score contributions by evidence category.
        minimum: Required winning score.
        margin: Required gap over the runner-up.
        version: Rule set identifier.
    """
    method = "rules"

    def __init__(self, path=None):
        """Load and compile a complete YAML rule set.

        Args:
            path: Optional path overriding the bundled configuration.

        Raises:
            ValueError: If the configured types differ from the known labels.
            OSError: If the configuration cannot be read.
            yaml.YAMLError: If YAML parsing fails.
            re.error: If a configured pattern is invalid.
        """
        config = yaml.safe_load(
            Path(path or Path(__file__).parent.parent.joinpath("rules.yaml")).read_text(
                encoding="utf8"
            )
        )
        if set(config["types"]) != set(KNOWN):
            raise ValueError("Expected a rule for each supported document type")
        self.version = config["version"]
        self.weights = config["weights"]
        self.minimum = config["minimum"]
        self.margin = config["margin"]
        self.rules = {}
        for label in KNOWN:
            spec = config["types"][label]
            self.rules[label] = (
                phrases(spec["titles"]),
                [phrases(f) for f in spec["fields"]],
                re.compile(spec["pattern"]),
                phrases(spec["negative"]) if spec.get("negative") else None,
            )

    def predict(self, text):
        """Score normalized headings, mentions, field groups and patterns.

        Args:
            text: Full document text with original line breaks.

        Returns:
            Prediction with weighted totals and match descriptions, or an unsupported
            result for pro forma invoices.

        Notes:
            Count each field group once. A heading takes precedence over a mention for
            the same label. Reject conflicting headings, a winner inconsistent with a
            heading or a narrow lead. Scores are weights rather than probabilities.
        """
        lines = [
            normalize(line).strip(" #:-–") for line in text.splitlines() if line.strip()
        ]
        body = " ".join(lines)
        if re.search(r"\b(?:pro ?forma invoice|فاتورة مبدئية)\b", body):
            return Prediction(reason="unsupported", evidence=["unsupported: proforma"])
        scores = {}
        evidence = []
        headings = set()
        for kind, (title, fields, pattern, negative) in self.rules.items():
            hits = []
            for i, line in enumerate(lines):
                match = title.match(line)
                if match and (
                    match.end() == len(line)
                    or title.fullmatch(line[match.end() :].strip(" /|–-"))
                    or (
                        i < 5
                        and re.fullmatch(
                            r"\s*[:#-]?\s*(?:(?:no\.?|number|رقم)\s*[:#-]?\s*)?[\w/-]*\d[\w/-]*",
                            line[match.end() :],
                        )
                    )
                ):
                    headings.add(kind)
                    hits.append(("heading", match[0]))
                    break
            if not hits and (match := title.search(body)):
                hits.append(("mention", match[0]))
            for group in fields:
                if match := group.search(body):
                    hits.append(("field", match[0]))
            if pattern.search(body):
                hits.append(("pattern", "identifier or structure"))
            if negative and (match := negative.search(body)):
                hits.append(("negative", match[0]))
            if hits:
                scores[kind] = sum(self.weights[key] for key, _ in hits)
                evidence.extend(f"{kind}.{key}: {value}" for key, value in hits)
        result = Prediction(scores=scores, evidence=evidence)
        ranked = sorted(scores, key=scores.get, reverse=True)
        if len(headings) > 1:
            result.reason = "conflicting_headings"
        elif ranked and scores[ranked[0]] >= self.minimum:
            if (headings and ranked[0] not in headings) or (
                len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < self.margin
            ):
                result.reason = "ambiguous"
            else:
                result.label = ranked[0]
                result.reason = "rule_match"
        return result
