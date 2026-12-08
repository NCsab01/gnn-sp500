"""Deterministic decision graph (LangGraph)."""
import numpy as np
from langgraph.graph import StateGraph, START, END

from .state import AgentState
from .nodes import market_regime_node, signal_node, selection_node, risk_node, supervisor_node


def build_agent_graph():
    g = StateGraph(AgentState)
    g.add_node('market_regime', market_regime_node)
    g.add_node('signal', signal_node)
    g.add_node('selection', selection_node)
    g.add_node('risk', risk_node)
    g.add_node('supervisor', supervisor_node)
    g.add_edge(START, 'market_regime')
    g.add_edge('market_regime', 'signal')
    g.add_edge('signal', 'selection')
    g.add_edge('selection', 'risk')
    g.add_edge('risk', 'supervisor')
    g.add_edge('supervisor', END)
    return g.compile()


class AgentPolicy:
    """Policy for simulate() that runs the LangGraph agent and keeps the decision logs."""

    def __init__(self, symbols, keep_logs=True):
        self.graph = build_agent_graph()
        self.symbols = list(symbols)
        self.keep_logs = keep_logs
        self.logs = {}
        self.reports = []

    def __call__(self, date, t, scores, hard, probs, mv, params, kelly=None, **_):
        out = self.graph.invoke({'date': date, 't': t, 'symbols': self.symbols, 'scores': np.asarray(scores),
                                 'hard': np.asarray(hard), 'params': params, 'kelly': kelly, 'mv': mv, 'logs': []})
        if self.keep_logs:
            self.logs[date] = out['logs']
            self.reports.append(out['report'])
        return out['weights']

    def log_of(self, date):
        return '\n'.join(self.logs.get(date, [f"(no log for {date})"]))
