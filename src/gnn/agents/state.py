from typing import Any, Dict, List, Optional, TypedDict

import numpy as np


class AgentState(TypedDict, total=False):
    """State of the LangGraph agent for one trading day."""
    date: str
    t: int
    symbols: List[str]
    scores: np.ndarray
    hard: np.ndarray
    params: Any
    kelly: Optional[Any]
    mv: Any
    regime_ok: bool
    candidates: np.ndarray
    selected: np.ndarray
    weights: np.ndarray
    logs: List[str]
    report: Dict[str, Any]
