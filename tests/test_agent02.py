"""Tests of the LLM multi-agent layer (agent_02)."""
import os
import re
import sys
import json
import tempfile
import unittest
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'gnn'))

from gnn_pipeline import load_market_data, config
from gnn_pipeline.predictions import available_predictions, build_panel

MODEL, OTHER = 'FastGraphSAGE_direction', 'FastGCN_direction'
_CACHE = {}


def setup():
    if 'panel' not in _CACHE:
        avail = available_predictions()
        if MODEL not in avail or OTHER not in avail:
            raise unittest.SkipTest("direction predictions not available (run the direction experiment first)")
        try:
            import langchain_core
            import langgraph
        except ImportError as e:
            raise unittest.SkipTest(f"langchain / langgraph missing: {e}")
        panel = build_panel([MODEL, OTHER])
        _CACHE['panel'] = panel
        _CACHE['md'] = load_market_data(symbols=panel.symbols, verbose=False)
    return _CACHE['panel'], _CACHE['md']


def all_tool_outputs(store, anon, t, held=None):
    from agents.llm_tools import Context, make_tools
    ctx = Context(t=t, day_k=10, held=held if held is not None else np.zeros(store.N), equity=10_000.0, peak_equity=10_500.0,
                  equity_history=[(t - 30 + k, 10_000.0) for k in range(30)])
    out = {}
    for role, tools in make_tools(store, anon, ctx).items():
        for tool in tools:
            args = {}
            if 'stock_ids' in tool.args:
                args['stock_ids'] = [anon.id(i) for i in range(6)]
            if 'weights' in tool.args:
                args['weights'] = {anon.id(0): 0.2, anon.id(1): 0.2}
            out[f"{role}.{tool.name}"] = tool.invoke(args)
    return out


def test_tools_use_no_future_data():
    """Changing the data after day t does not change any tool output at day t."""
    from agents.llm_tools import FeatureStore, Anonymizer
    panel, md = setup()
    t = md.dates.get_loc(md.dates[md.dates >= '2019-03-01'][0])
    rng = np.random.default_rng(1)

    def perturb(a):
        a = a.copy()
        a[t + 1:] = a[t + 1:] * rng.uniform(0.5, 1.5, a[t + 1:].shape)
        return a
    bench = {k: v.copy() for k, v in md.benchmarks.items()}
    for v in bench.values():
        v.iloc[t + 1:] = v.iloc[t + 1:].to_numpy() * 1.3
    md2 = replace(md, open=perturb(md.open), high=perturb(md.high), low=perturb(md.low), close=perturb(md.close),
                  volume=perturb(md.volume), close_split_adj=perturb(md.close_split_adj), benchmarks=bench)
    anon = Anonymizer(panel.symbols)
    a = all_tool_outputs(FeatureStore(md, panel, MODEL, [OTHER]), anon, t)
    b = all_tool_outputs(FeatureStore(md2, panel, MODEL, [OTHER]), anon, t)
    changed = [k for k in a if a[k] != b[k]]
    assert not changed, f"tool outputs depend on future data: {changed}"


def test_tool_outputs_are_anonymous():
    from agents.llm_tools import FeatureStore, Anonymizer
    panel, md = setup()
    t = md.dates.get_loc(md.dates[md.dates >= '2020-03-16'][0])
    held = np.zeros(len(panel.symbols))
    held[[3, 7]] = 0.2
    text = ' '.join(all_tool_outputs(FeatureStore(md, panel, MODEL, [OTHER]), Anonymizer(panel.symbols), t, held).values())
    found = [s for s in md.symbols if re.search(r'(?<![A-Za-z])' + re.escape(s) + r'(?![A-Za-z])', text)]
    assert not found, f"tickers in the tool outputs: {found}"
    assert not re.search(r'\b(19|20)\d{2}-\d{2}-\d{2}\b', text), "a calendar date in the tool outputs"
    assert not re.search(r'\b20[012]\d\b', text), "a year in the tool outputs"
    ids = Anonymizer(panel.symbols).ids
    assert len(set(ids)) == len(ids) and Anonymizer(panel.symbols).ids == ids


def test_guardrails():
    from agents.llm_tools import Anonymizer
    from agents.llm_agents import guardrails
    anon = Anonymizer([f"X{i}" for i in range(20)])
    w, notes = guardrails({anon.id(0): 0.6, anon.id(1): 30, 'S999': 0.2, anon.id(2): 'abc', anon.id(3): -0.1,
                           anon.id(4): 0.2, anon.id(5): 0.2, anon.id(6): 0.2, anon.id(7): 0.1}, anon, max_positions=5, max_weight=0.25)
    assert len(w) == 5 and max(w.values()) <= 0.25 + 1e-12 and sum(w.values()) <= 1 + 1e-12
    assert abs(sum(w.values()) - 1) < 1e-12
    assert w[0] == w[1] == max(w.values())
    assert 2 not in w and 3 not in w and 7 not in w
    assert any('unknown' in n for n in notes) and any('bad weight' in n for n in notes)
    w2, notes2 = guardrails({anon.id(0): 0.2, anon.id(9): 0.2}, anon, 5, 0.25, allowed={0})
    assert list(w2) == [0] and any('cannot add' in n for n in notes2)


def test_end_to_end_scripted_and_resume():
    """End-to-end run with the scripted LLM, then a resumed run."""
    from agents.llm_tools import FeatureStore, Anonymizer
    from agents.llm_agents import LLMPolicy, ScriptedLLM, MIN_TOOLS
    from gnn_pipeline import evaluation as EV
    from gnn_pipeline.backtest import CostModel, MarketView, simulate
    panel, md = setup()
    store = FeatureStore(md, panel, MODEL, [OTHER])
    anon, costs = Anonymizer(panel.symbols), CostModel(initial_capital=10_000)
    test = panel.days('test')[:8]
    mv = MarketView(md, panel.symbols)
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, 'decisions.jsonl')
        run = lambda llm: simulate(panel.model(MODEL)[test], panel.dates[test], mv, EV.direction_params('next_open'), costs,
                                   policy=LLMPolicy(llm, store, anon, log, costs, verbose_every=0))
        r1 = run(ScriptedLLM())
        recs = [json.loads(line) for line in open(log, encoding='utf-8')]
        assert len(recs) == len(test) and all(r['decided'] for r in recs)
        for role, a in recs[0]['agents'].items():
            assert not a['fallback'] and len(set(a['tools_called'])) >= MIN_TOOLS[role] and a['multi_tool_turns'] >= 1, (role, a)
        assert (r1.daily['n_positions'] > 0).all()
        r2 = run(None)
        assert np.allclose(r1.daily['equity'], r2.daily['equity'])


def test_llm_errors_do_not_stop_the_run():
    """Failing LLM calls are retried, then the deterministic decision is used."""
    from agents.llm_tools import FeatureStore, Anonymizer
    from agents.llm_agents import LLMPolicy, ScriptedLLM
    from gnn_pipeline import evaluation as EV
    from gnn_pipeline.backtest import CostModel, MarketView, simulate

    class Flaky:
        """Fails on every 3rd call."""
        def __init__(self, fail_every=3):
            self.n, self.every, self.inner = 0, fail_every, ScriptedLLM()

        def bind_tools(self, tools):
            outer = self

            class B:
                def invoke(self_, messages):
                    outer.n += 1
                    if outer.every and outer.n % outer.every == 0:
                        raise RuntimeError("prediction aborted, token repeat limit reached (status code: -1)")
                    return outer.inner.bind_tools(tools).invoke(messages)
            return B()

    class Dead(Flaky):
        def __init__(self):
            super().__init__(fail_every=1)

    panel, md = setup()
    store = FeatureStore(md, panel, MODEL, [OTHER])
    anon, costs = Anonymizer(panel.symbols), CostModel(initial_capital=10_000)
    test = panel.days('test')[:5]
    mv = MarketView(md, panel.symbols)
    for llm, expect_fallback in ((Flaky(), False), (Dead(), True)):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, 'decisions.jsonl')
            res = simulate(panel.model(MODEL)[test], panel.dates[test], mv, EV.direction_params('next_open'), costs,
                           policy=LLMPolicy(llm, store, anon, log, costs, verbose_every=0))
            assert len(res.daily) == len(test)
            recs = [json.loads(line) for line in open(log, encoding='utf-8')]
            errors = sum(a['errors'] for r in recs for a in r['agents'].values())
            fallbacks = sum(a['fallback'] for r in recs for a in r['agents'].values())
            assert errors > 0
            assert (fallbacks > 0) == expect_fallback, (errors, fallbacks)
            if expect_fallback:
                assert all(len(r['weights']) > 0 for r in recs)


def test_early_submit_is_rejected_with_the_missing_tools():
    """A too early submit is rejected."""
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.tools import StructuredTool
    from agents.llm_agents import run_role

    def tool_a() -> str:
        """Tool A."""
        return 'a'

    def tool_b() -> str:
        """Tool B."""
        return 'b'

    def submit_x(answer: str) -> str:
        """Submit."""
        return 'ok'
    tools = [StructuredTool.from_function(tool_a), StructuredTool.from_function(tool_b)]
    submit = StructuredTool.from_function(submit_x)
    seen = []

    class Eager:
        def bind_tools(self, ts):
            return self

        def invoke(self, messages):
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            seen.extend(str(m.content) for m in tool_msgs)
            if not tool_msgs:
                return AIMessage(content='', tool_calls=[{'name': 'submit_x', 'args': {'answer': 'x'}, 'id': 's1'}])
            if 'Rejected' in str(tool_msgs[-1].content):
                return AIMessage(content='', tool_calls=[{'name': 'tool_a', 'args': {}, 'id': 'a'}, {'name': 'tool_b', 'args': {}, 'id': 'b'}])
            return AIMessage(content='', tool_calls=[{'name': 'submit_x', 'args': {'answer': 'y'}, 'id': 's2'}])
    r = run_role(Eager(), 'market', tools, submit, 'context', lambda: {'answer': 'fallback'}, max_turns=8, min_tools=2, system='sys')
    assert r['output'] == {'answer': 'y'} and not r['fallback'] and r['rejected_submits'] == 1
    rejected = [m for m in seen if m.startswith('Rejected')][0]
    assert 'tool_a' in rejected and 'tool_b' in rejected and 'submit_x' in rejected


def test_text_answer_after_enough_tools_is_asked_to_submit():
    """A text answer after enough tools is asked to submit."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.tools import StructuredTool
    from agents.llm_agents import run_role

    def tool_a() -> str:
        """Tool A."""
        return 'a'

    def submit_x(answer: str) -> str:
        """Submit."""
        return 'ok'
    reminders = []

    class Chatty:
        def bind_tools(self, ts):
            return self

        def invoke(self, messages):
            if not any(isinstance(m, ToolMessage) for m in messages):
                return AIMessage(content='', tool_calls=[{'name': 'tool_a', 'args': {}, 'id': 'a'}])
            last = messages[-1]
            if isinstance(last, HumanMessage) and 'call the tool submit_x now' in str(last.content):
                reminders.append(last.content)
                return AIMessage(content='', tool_calls=[{'name': 'submit_x', 'args': {'answer': 'z'}, 'id': 's'}])
            return AIMessage(content='My decision: buy S001.')
    r = run_role(Chatty(), 'market', [StructuredTool.from_function(tool_a)], StructuredTool.from_function(submit_x),
                 'context', lambda: {'answer': 'fallback'}, max_turns=8, min_tools=1, system='sys')
    assert r['output'] == {'answer': 'z'} and r['text_only_turns'] == 1 and reminders


def test_weight_format_slips_are_read():
    """Malformed weights are read or rejected."""
    from agents.llm_tools import Anonymizer
    from agents.llm_agents import guardrails, coerce_weights
    anon = Anonymizer([f"X{i}" for i in range(20)])
    a, b = anon.id(0), anon.id(1)
    want = {a: 0.2, b: 0.3}
    for args in ({'weights': json.dumps(want)}, {'Weights': want}, want, {f'weight_{a}': 0.2, f'weight_{b}': 0.3},
                 {'weights': [{'id': a, 'weight': 0.2}, {'id': b, 'weight': 0.3}]}, {'weights': str(want)}):
        assert coerce_weights(args) == want, args
    assert coerce_weights({'rationale': 'x'}) is None and coerce_weights('nonsense') is None
    w, _ = guardrails(json.dumps(want), anon, 5, 0.25)
    assert w == {0: 0.2, 1: 0.25}
    for junk in ('nonsense', ['S001', 'S002'], 3.0):
        w, notes = guardrails(junk, anon, 5, 0.25)
        assert w == {} and any('unreadable' in n for n in notes)


def test_invalid_submit_is_rejected_and_corrected():
    """Unknown ids are rejected."""
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.tools import StructuredTool
    from agents.llm_agents import run_role, LLMPolicy
    from agents.llm_tools import Anonymizer

    def tool_a() -> str:
        """Tool A."""
        return 'a'

    def submit_proposal(weights: dict[str, float], rationale: str) -> str:
        """Submit."""
        return 'ok'
    anon = Anonymizer([f"X{i}" for i in range(20)])
    pol = LLMPolicy.__new__(LLMPolicy)
    pol.anon, pol.max_positions, pol.max_weight = anon, 5, 0.25
    answers = [{'weights': {'AAPL': 0.5}, 'rationale': 'r'}, {'weights': {}, 'rationale': 'r'},
               {'weights': f'{{"{anon.id(3)}": 0.2}}', 'rationale': 'r'}]
    seen = []

    class Sloppy:
        def bind_tools(self, ts):
            return self

        def invoke(self, messages):
            tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
            seen.extend(str(m.content) for m in tool_msgs[-1:])
            if not tool_msgs:
                return AIMessage(content='', tool_calls=[{'name': 'tool_a', 'args': {}, 'id': 'a'}])
            return AIMessage(content='', tool_calls=[{'name': 'submit_proposal', 'args': answers.pop(0), 'id': f's{len(answers)}'}])
    r = run_role(Sloppy(), 'pm', [StructuredTool.from_function(tool_a)], StructuredTool.from_function(submit_proposal),
                 'context', lambda: {'weights': {}}, max_turns=8, min_tools=1, system='sys', validate=pol._validator('pm', {}))
    assert r['output'] == {'weights': {anon.id(3): 0.2}, 'rationale': 'r'} and r['invalid_submits'] == 2
    assert any('unknown stock ids' in m and 'AAPL' in m for m in seen) and any('100% cash' in m for m in seen)
    v = pol._validator('risk', {'pm': {'weights': {anon.id(1): 0.2}}})
    assert v({'weights': {anon.id(2): 0.2}})[1] and v({'weights': {anon.id(1): 0.1}})[0]['weights'] == {anon.id(1): 0.1}


def test_tool_calls_written_as_text_are_executed():
    """Tool calls written as text are executed."""
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.tools import StructuredTool
    from agents.llm_agents import run_role

    def tool_a() -> str:
        """Tool A."""
        return 'a'

    def submit_overlay(exposure: float, veto_ids: list[str], rationale: str) -> str:
        """Submit."""
        return 'ok'

    class Texty:
        def bind_tools(self, ts):
            return self

        def invoke(self, messages):
            if not any(isinstance(m, ToolMessage) for m in messages):
                return AIMessage(content='<tool_call>\n{"name": "tool_a", "arguments": {}}\n</tool_call>')
            return AIMessage(content='Decision:\n```json\n{"exposure": 0.5, "veto_ids": [], "rationale": "risky"}\n```')
    r = run_role(Texty(), 'overlay', [StructuredTool.from_function(tool_a)], StructuredTool.from_function(submit_overlay),
                 'context', lambda: {'exposure': 1.0}, max_turns=4, min_tools=1, system='sys')
    assert not r['fallback'] and r['tools_called'] == ['tool_a'] and r['output']['exposure'] == 0.5
    assert r['text_parsed_calls'] == 2 and r.get('text_only_turns', 0) == 0


if __name__ == '__main__':
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith('test_') and callable(fn)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except unittest.SkipTest as e:
            skipped += 1
            print(f"SKIP  {name}: {e}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed - skipped}/{len(tests)} tests passed" + (f", {skipped} skipped" if skipped else ""))
    sys.exit(1 if failed else 0)
