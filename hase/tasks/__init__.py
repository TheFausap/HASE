"""Task environments for HASE experiments."""

from hase.tasks.base import LocalEvalResult, OracleEvalResult, TaskEnvironment
from hase.tasks.circle_packing import CirclePackingTask
from hase.tasks.heilbronn import HeilbronnTrianglesTask
from hase.tasks.text_classification import TextClassificationTask

__all__ = [
    "CirclePackingTask",
    "HeilbronnTrianglesTask",
    "LocalEvalResult",
    "OracleEvalResult",
    "TaskEnvironment",
    "TextClassificationTask",
]
