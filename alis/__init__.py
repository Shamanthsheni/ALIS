"""ALIS — Automated Legal Ingredient Scrutiny.

A pipeline for element-level analysis of cheating allegations
(BNS 318 / IPC 420) in Indian High Court quashing petitions.
"""
__version__ = "1.0.0"
from .pipeline import Pipeline, AnalysisResult          # noqa: F401
from .segmenter import ReasoningSegmenter, Segmentation  # noqa: F401
from .triage import RecitalClassifier                    # noqa: F401
from .retrieval import CaseIndex                         # noqa: F401
from .extractor import IngredientExtractor, Finding      # noqa: F401
from .grounding import GroundingVerifier, Verdict        # noqa: F401
