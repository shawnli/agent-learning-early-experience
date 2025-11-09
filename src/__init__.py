"""
Agent Learning via Early Experience

基于Meta论文的实现
"""

from .iwm import ImplicitWorldModel, create_iwm_training_data
from .self_reflection import SelfReflection, create_sr_training_data
from .environment import (
    Environment,
    State,
    Action,
    Transition,
    WebShopEnvironment,
    TravelPlannerEnvironment,
    create_environment
)

__version__ = "0.1.0"
__author__ = "Agent Learning Research"

__all__ = [
    "ImplicitWorldModel",
    "create_iwm_training_data",
    "SelfReflection",
    "create_sr_training_data",
    "Environment",
    "State",
    "Action",
    "Transition",
    "WebShopEnvironment",
    "TravelPlannerEnvironment",
    "create_environment",
]
