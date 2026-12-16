"""Offline research quality evaluation package for ResearchPilot AI."""

from evaluation.dataset import (
    EvaluationScenario,
    ScenarioExpectations,
    build_evaluation_dataset,
)
from evaluation.evaluator import (
    EvaluationMetrics,
    EvaluationSuiteReport,
    ObjectiveCheckResult,
    ResearchQualityEvaluator,
    ScenarioEvaluationResult,
)

__all__ = [
    "EvaluationMetrics",
    "EvaluationScenario",
    "EvaluationSuiteReport",
    "ObjectiveCheckResult",
    "ResearchQualityEvaluator",
    "ScenarioExpectations",
    "ScenarioEvaluationResult",
    "build_evaluation_dataset",
]
