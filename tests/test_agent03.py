"""Tests of the hybrid agent (agent_03)."""
import os
import sys
import json
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'gnn'))
sys.path.insert(0, os.path.join(ROOT, 'tests'))

from test_agent02 import setup, MODEL, OTHER


def make(llm=None, log=None, **kw):
    from agents.llm_tools import FeatureStore, Anonymizer
    from agents.hybrid import HybridPolicy
    from gnn_pipeline.backtest import CostModel
    panel, md = setup()
    if 'store' not in _S:
        _S['store'] = FeatureStore(md, panel, MODEL, [OTHER])
    store = _S['store']
    return HybridPolicy(llm, store, Anonymizer(panel.symbols), log, CostModel(initial_capital=10_000), verbose_every=0, **kw), panel, md


_S = {}


def run(policy, panel, md, days):
    from gnn_pipeline import evaluation as EV
    from gnn_pipeline.backtest import CostModel, MarketView, simulate
    return simulate(panel.model(MODEL)[days], panel.dates[days], MarketView(md, panel.symbols), EV.direction_params('next_open'),
                    CostModel(initial_capital=10_000), policy=policy)


class CountingLLM:
    def __init__(self):
        from agents.llm_agents import ScriptedLLM
        self.inner, self.calls = ScriptedLLM(), 0

    def bind_tools(self, tools):
        outer = self

        class B:
            def invoke(self_, messages):
                outer.calls += 1
                return outer.inner.bind_tools(tools).invoke(messages)
        return B()


def test_rules_only_equals_fixed_rule():
    """Without the LLM and the rules the hybrid equals the fixed rule."""
    from gnn_pipeline import evaluation as EV, config
    pol, panel, md = make(use_llm=False, sector_cap=False, breaker=False)
    days = panel.days('test')[:40]
    r1 = run(pol, panel, md, days)
    from gnn_pipeline.backtest import CostModel, MarketView, simulate
    hard = EV.up_calls(panel.model(MODEL)[days][..., 2], pol.store.tau[MODEL], config.UP_MAX_PER_DAY)
    r2 = simulate(panel.model(MODEL)[days], panel.dates[days], MarketView(md, panel.symbols), EV.direction_params('next_open'),
                  CostModel(initial_capital=10_000), hard=hard)
    assert np.allclose(r1.daily['equity'], r2.daily['equity'])


def test_sector_cap():
    pol, panel, md = make(use_llm=False)
    saved = pol.store.sectors
    try:
        pol.store.sectors = ['Same'] * len(saved)
        t = md.dates.get_loc(str(panel.dates[panel.days('test')[0]]))
        core, dropped = pol.core_portfolio(t)
        n_calls = min(int(pol.store.call_row(t).sum()), 5)
        assert n_calls > 2 and len(core) == 2 and len(core) + len(dropped) == n_calls
    finally:
        pol.store.sectors = saved


def test_breaker_hysteresis():
    from agents.hybrid import BREAKER_ON, BREAKER_OFF
    pol, _, _ = make(use_llm=False)
    pol.ctx.peak_equity = 100.0
    seq = [(95, False), (100 * (1 + BREAKER_ON) - 0.1, True), (88, True), (100 * (1 + BREAKER_OFF) - 0.1, True),
           (100 * (1 + BREAKER_OFF) + 0.1, False), (86, False)]
    for equity, expected in seq:
        on, _ = pol._update_breaker(equity)
        assert on == expected, (equity, on, expected)


def test_overlay_is_bounded():
    pol, panel, md = make(use_llm=False)
    core = [(3, 0.2), (7, 0.2), (9, 0.2)]
    a = pol.anon
    o = pol._validate_overlay({'exposure': 0.7, 'veto_ids': [a.id(3), a.id(50), a.id(7), a.id(9)]}, core)
    assert o['exposure'] == 0.5 and o['vetoed'] == [3, 7] and len(o['ignored_vetoes']) == 2
    assert pol._validate_overlay({'exposure': 30}, core)['exposure'] == 0.5
    assert pol._validate_overlay({'exposure': 'abc'}, core)['exposure'] == 1.0
    assert pol._validate_overlay(None, core)['exposure'] == 1.0


def test_llm_only_on_trigger_days_and_resume():
    llm = CountingLLM()
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, 'hybrid.jsonl')
        pol, panel, md = make(llm, log)
        test = panel.days('test')
        days = np.array([k for k in test if '2020-02-15' <= panel.dates[k] <= '2020-04-15'])
        r1 = run(pol, panel, md, days)
        recs = [json.loads(line) for line in open(log, encoding='utf-8')]
        esc = [r for r in recs if r['escalated']]
        assert esc and len(esc) < len(recs), (len(esc), len(recs))
        assert llm.calls == 2 * len(esc)
        for r in esc:
            a = r['agents']['overlay']
            assert not a['fallback'] and len(set(a['tools_called'])) >= 3 and a['multi_tool_turns'] >= 1
            assert r['overlay']['exposure'] in (0.0, 0.5, 1.0) and len(r['overlay']['vetoed_ids']) <= 2
            assert sum(r['weights'].values()) <= sum(r['core'].values()) + 1e-9
        for r in recs:
            if not r['escalated'] and not r['breaker_on']:
                assert abs(sum(r['weights'].values()) - sum(r['core'].values())) < 1e-6
        pol2, _, _ = make(None, log)
        r2 = run(pol2, panel, md, days)
        assert np.allclose(r1.daily['equity'], r2.daily['equity'])


def test_yearly_progress_messages():
    """One message per finished year."""
    from gnn_pipeline import notify
    sent = []
    orig = notify.send
    notify.send = lambda text: sent.append(text) or True
    try:
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, 'hybrid.jsonl')
            pol, panel, md = make(None, log, use_llm=False, notify='test run')
            days = np.array([k for k in panel.days('test') if '2019-11-01' <= panel.dates[k] <= '2021-02-15'])
            res = run(pol, panel, md, days)
            pol.finish(res.daily['equity'].iloc[-1])
            assert [m.split(' | ')[0] for m in sent] == ['test run: 2019 finished', 'test run: 2020 finished',
                                                        'test run: 2021 finished (last year)'], sent
            s = res.daily.set_index('date')['net_ret']
            r2020 = (1 + s[(s.index >= '2020-01-01') & (s.index < '2021-01-01')]).prod() - 1
            assert f"year {r2020:+.1%}" in sent[1], (sent[1], r2020)
            sent.clear()
            pol2, _, _ = make(None, log, use_llm=False, notify='test run')
            res2 = run(pol2, panel, md, days)
            pol2.finish(res2.daily['equity'].iloc[-1])
            assert sent == [], sent
    finally:
        notify.send = orig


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
            import traceback
            traceback.print_exc()
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed - skipped}/{len(tests)} tests passed" + (f", {skipped} skipped" if skipped else ""))
    sys.exit(1 if failed else 0)
