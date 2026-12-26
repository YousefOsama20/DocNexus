from .nlp import NLPFileRequest, NLPTextRequest


class ClassificationTextRequest(NLPTextRequest):
    """Request classification of inline text using the NLP text constraints."""


class ClassificationFileRequest(NLPFileRequest):
    """Request classification of a stored upload using the NLP filename constraints."""
