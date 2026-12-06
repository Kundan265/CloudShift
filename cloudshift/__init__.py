"""CloudShift: cost-, locality- and fault-aware scheduling in a simulated multi-cloud."""
from .config import load_profile
from .failures import FailureConfig, Outage
from .schedulers import STRATEGIES, make_scheduler
from .simulator import simulate
from .workload import WorkloadConfig, generate

__all__ = ["load_profile", "FailureConfig", "Outage", "STRATEGIES", "make_scheduler",
           "simulate", "WorkloadConfig", "generate"]
