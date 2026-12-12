"""Data pipeline stages: ingest, privacy, clean, validate, analyze."""
from .analyze import analyze, cramers_v, eta_squared
from .clean import clean
from .ingest import SUPPORTED, load_data
from .privacy import anonymize, detect_pii
from .validate import validate_data

__all__ = [
    "SUPPORTED",
    "load_data",
    "detect_pii",
    "anonymize",
    "clean",
    "validate_data",
    "analyze",
    "eta_squared",
    "cramers_v",
]
