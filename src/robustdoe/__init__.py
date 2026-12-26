"""robustdoe: experimental designs for the worst error distribution near the observed one."""

from .ball import Risk, distance, gls, robust_estimator, root, worst_case, worst_risk
from .layout import Layout, choose_radius, contrasts, inflated, moment, optimise
from .tails import group_centres, huber, worst_sd

__all__ = [
    "Layout",
    "Risk",
    "choose_radius",
    "contrasts",
    "distance",
    "gls",
    "group_centres",
    "huber",
    "inflated",
    "moment",
    "optimise",
    "robust_estimator",
    "root",
    "worst_case",
    "worst_risk",
    "worst_sd",
]
__version__ = "0.1.0"
