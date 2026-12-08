"""Hybrid deterministic + LLM agent (agent_03)."""
import json
import time

import numpy as np

from gnn_pipeline import config

from .llm_agents import LLMPolicy, run_role, guardrails, coerce_ids

SECTOR_MAX_STOCKS = 2
BREAKER_ON, BREAKER_OFF, BREAKER_SCALE = -0.15, -0.10, 0.5
TRIGGER_VOL_PERCENTILE = 0.90
TRIGGER_BELOW_SMA50 = -0.05
TRIGGER_TRACK_WINDOW = 60
EXPOSURE_LEVELS = (0.0, 0.5, 1.0)
MAX_VETO = 2
MIN_TOOLS_OVERLAY = 3

OVERLAY_TOOLS = ('market_overview', 'market_breadth', 'large_cap_index_trend', 'sector_overview', 'model_track_record',
                 'stock_technicals', 'position_risk', 'correlation_matrix', 'portfolio_status')

SYSTEM_OVERLAY = (
    "You are the Risk Overlay Officer of a systematic long-only equity strategy. The strategy's portfolio for today was "
    "built by fixed rules from a graph neural network's 'up' calls. You are consulted only because a warning trigger "
    "fired. You see ANONYMOUS data (stock ids like S042, no dates, no price levels): judge from the data only, never "
    "from memory. Investigate with your tools (call several, ideally in the same turn), then call submit_overlay with: "
    "exposure = 1.0 (keep the portfolio), 0.5 (halve it) or 0.0 (go to cash), veto_ids = at most {mv} stock ids of "
    "today's portfolio to drop (or an empty list), and a short rationale. Interventions have costs: the rules are "
    "usually right, so change them only when the evidence is clear. The rationale is at most two sentences."
).replace('{mv}', str(MAX_VETO))


def _submit_overlay_tool():
    from langchain_core.tools import StructuredTool

    def submit_overlay(exposure: float, veto_ids: list[str], rationale: str) -> str:
        """Submit the overlay decision: exposure (1.0, 0.5 or 0.0), veto_ids (at most 2 stock ids of today's
        portfolio, may be empty) and the rationale."""
        return 'ok'
    return StructuredTool.from_function(submit_overlay)


class HybridPolicy(LLMPolicy):
    """Policy of the hybrid agent for simulate()."""

    def __init__(self, llm, store, anon, log_path, costs, use_llm=True, sector_cap=True, breaker=True, max_turns=8,
                 verbose_every=50, notify=None):
        super().__init__(llm, store, anon, log_path, costs, max_positions=config.DIRECTION_TOP_K,
                         max_weight=1.0 / config.DIRECTION_TOP_K + 1e-9, decision_every=1, max_turns=max_turns,
                         verbose_every=verbose_every, notify=notify)
        self.use_llm, self.sector_cap, self.breaker = use_llm and llm is not None, sector_cap, breaker
        self.breaker_on = False
        tools = {t.name: t for role in self.tools.values() for t in role}
        self.overlay_tools = [tools[n] for n in OVERLAY_TOOLS]
        self.submit_overlay = _submit_overlay_tool()

    def _build_graph(self):
        return None

    def core_portfolio(self, t):
        """[(stock index, weight)] of the fixed rule, best P(up) first."""
        p, calls = self.store.probs(t), self.store.call_row(t)
        if p is None:
            return [], []
        order = [i for i in np.argsort(-np.nan_to_num(p[:, 2], nan=-1)) if calls[i]][:self.max_positions]
        kept, dropped, per_sector = [], [], {}
        for i in order:
            s = self.store.sectors[i]
            if self.sector_cap and s != 'Unknown' and per_sector.get(s, 0) >= SECTOR_MAX_STOCKS:
                dropped.append(int(i))
                continue
            per_sector[s] = per_sector.get(s, 0) + 1
            kept.append(int(i))
        return [(i, 1.0 / self.max_positions) for i in kept], dropped

    def triggers(self, t):
        st, out = self.store, []
        if np.isfinite(st.m_vol_pct[t]) and st.m_vol_pct[t] >= TRIGGER_VOL_PERCENTILE:
            out.append(f"market volatility in the top {1 - TRIGGER_VOL_PERCENTILE:.0%} of the past year")
        if np.isfinite(st.m_sma50[t]) and st.m_sma50[t] <= TRIGGER_BELOW_SMA50:
            out.append(f"market index {st.m_sma50[t]:.1%} below its 50-day average")
        tr = st.track_record(t, TRIGGER_TRACK_WINDOW)
        if tr and tr.get('net_lift_pp') is not None and tr['net_lift_pp'] < 0:
            out.append(f"the model's 'up' calls of the last {TRIGGER_TRACK_WINDOW} days had a negative net lift")
        return out

    def _update_breaker(self, equity):
        dd = equity / max(self.ctx.peak_equity, 1e-9) - 1
        if not self.breaker:
            return False, dd
        if not self.breaker_on and dd <= BREAKER_ON:
            self.breaker_on = True
        elif self.breaker_on and dd >= BREAKER_OFF:
            self.breaker_on = False
        return self.breaker_on, dd

    def __call__(self, date, t, scores=None, hard=None, probs=None, mv=None, params=None, kelly=None, held=None, equity=None, **_):
        N = self.store.N
        held = np.zeros(N) if held is None else np.asarray(held, dtype=float)
        equity = self.ctx.initial_capital if equity is None else float(equity)
        self._update_context(t, held, equity)
        self._progress(date, equity)
        self.day_k += 1
        breaker_on, dd = self._update_breaker(equity)
        if date in self.cache:
            rec = self.cache[date]
            self.records.append(rec)
            return self._weights_from_symbols(rec['weights'], held)
        t0 = time.time()
        core, sector_dropped = self.core_portfolio(t)
        w = {i: v for i, v in core}
        trig = self.triggers(t) if core else []
        overlay, agent = None, None
        if trig and self.use_llm:
            self.ctx.tool_log = []
            port = {self.anon.id(i): round(v, 3) for i, v in core}
            text = (f"Simulation day {self.day_k - 1}. Warning triggers: {'; '.join(trig)}.\n"
                    f"Deterministic portfolio: {json.dumps(port)} (the rest in cash). "
                    f"Portfolio drawdown from its peak: {dd:.1%}.\nDecide the overlay.")
            agent = run_role(self.llm, 'overlay', self.overlay_tools, self.submit_overlay, text,
                             lambda: {'exposure': 1.0, 'veto_ids': [], 'rationale': 'fallback: no change'},
                             self.max_turns, MIN_TOOLS_OVERLAY, system=SYSTEM_OVERLAY, validate=self._overlay_validator(core))
            overlay = self._validate_overlay(agent['output'], core)
            for i in overlay['vetoed']:
                w.pop(i, None)
            w = {i: v * overlay['exposure'] for i, v in w.items()}
        if breaker_on:
            w = {i: v * BREAKER_SCALE for i, v in w.items()}
        w_idx, notes = guardrails({self.anon.id(i): v for i, v in w.items() if v > 0}, self.anon, self.max_positions, self.max_weight)
        out = np.zeros(N)
        for i, v in w_idx.items():
            out[i] = v
        rec = {'date': date, 'day_k': self.day_k - 1, 'decided': True,
               'weights': {self.store.md.symbols[i]: round(float(v), 6) for i, v in w_idx.items()},
               'weights_anonymous': {self.anon.id(i): round(float(v), 6) for i, v in w_idx.items()},
               'core': {self.anon.id(i): v for i, v in core}, 'sector_dropped': [self.anon.id(i) for i in sector_dropped],
               'triggers': trig, 'escalated': bool(trig and self.use_llm), 'overlay': overlay,
               'llm_output': agent['output'] if agent else None, 'breaker_on': breaker_on, 'drawdown': round(dd, 4),
               'guardrail_notes': notes, 'agents': {'overlay': {k: v for k, v in agent.items() if k != 'output'}} if agent else {},
               'seconds': round(time.time() - t0, 1)}
        self._log(rec)
        if self.verbose_every and rec['escalated'] and sum(r.get('escalated', False) for r in self.records) % self.verbose_every == 1:
            a = rec['agents']['overlay']
            print(f"   day {rec['day_k']:5d}: escalated ({len(trig)} triggers) -> exposure {overlay['exposure']:.0%}, "
                  f"veto {len(overlay['vetoed'])} | {len(a['tools_called'])} tool calls, {a['tokens_in'] + a['tokens_out']} tokens, "
                  f"{rec['seconds']}s{' | FALLBACK' if a['fallback'] else ''}")
        return out

    def _overlay_validator(self, core):
        """Validator of the overlay answer for run_role."""
        port = sorted(self.anon.id(i) for i, _ in core)

        def validate(args):
            args = args or {}
            e = args.get('exposure')
            try:
                e = float(str(e).strip().rstrip('%')) / (100.0 if '%' in str(e) else 1.0)
            except (TypeError, ValueError):
                return None, 'exposure must be one of the numbers 1.0, 0.5 or 0.0.'
            vetoes = coerce_ids(args.get('veto_ids', []))
            if vetoes is None:
                return None, f'veto_ids must be a list (may be empty) of at most {MAX_VETO} ids of {port}.'
            bad = [s for s in vetoes if s.upper() not in port]
            if bad:
                return None, f"{bad} are not in today's portfolio; veto_ids may only contain ids of {port} (or be empty)."
            return {'exposure': e, 'veto_ids': [s.upper() for s in vetoes], 'rationale': str(args.get('rationale', ''))}, None
        return validate

    def _validate_overlay(self, output, core):
        """Snaps the exposure to EXPOSURE_LEVELS and keeps at most MAX_VETO vetoes."""
        output = output or {}
        try:
            e = float(output.get('exposure', 1.0))
        except (TypeError, ValueError):
            e = 1.0
        if e > 1.0 + 1e-9 and e <= 100:
            e /= 100.0
        exposure = min(EXPOSURE_LEVELS, key=lambda x: abs(x - e))
        in_port = {i for i, _ in core}
        vetoed, ignored = [], []
        for sid in (output.get('veto_ids') or []):
            i = self.anon.index(sid)
            if i in in_port and i not in vetoed and len(vetoed) < MAX_VETO:
                vetoed.append(i)
            else:
                ignored.append(str(sid))
        return {'exposure': exposure, 'vetoed': vetoed, 'vetoed_ids': [self.anon.id(i) for i in vetoed],
                'ignored_vetoes': ignored, 'rationale': str(output.get('rationale', ''))[:500]}
