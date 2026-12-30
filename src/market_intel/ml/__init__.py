"""SQLite ML research pipeline: feature store, labels, and shadow predictions.

Step 1 captures every candidate GBP/USD setup without changing the paper
trading strategy or safety gates. Outcomes and model scores live in separate
tables so future labels cannot leak into input features.
"""

from market_intel.ml.features import FEATURE_VERSION, extract_setup_features
from market_intel.ml.models import CandleFeature, ModelPrediction, TradeOutcome
from market_intel.ml.port import ResearchStore
from market_intel.ml.sqlite import SqliteResearchStore

__all__ = [
    "FEATURE_VERSION",
    "CandleFeature",
    "ModelPrediction",
    "ResearchStore",
    "SqliteResearchStore",
    "TradeOutcome",
    "extract_setup_features",
]
