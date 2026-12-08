"""LLM multi-agent decision layer (agent_02), run with a local Ollama model."""
import json
import os
import re
import time
from typing import TypedDict

import numpy as np

from gnn_pipeline import config

from .llm_tools import Context, make_tools

MIN_TOOLS = {'market': 2, 'signal': 3, 'pm': 2, 'risk': 2}
BRIEF = "Be concise: no long explanations; the summary, notes or rationale is at most two sentences."

SYSTEM = {
    'market': (
        "You are the Market Analyst of a long-only equity fund. You see ANONYMOUS data: stocks are ids like S042 and "
        "there are no dates or price levels. Assess today's market regime from the data only, never from memory. "
        "Use your tools: call several of them, ideally in the same turn. Then call submit_market_view. " + BRIEF),
    'signal': (
        "You are the Signal Analyst. A graph neural network predicts the next-day direction of every stock; its 'up' "
        "calls are its most confident predictions. Check the model's candidates, its recent track record, the agreement "
        "of other models and the technical profile of the candidates. Call several tools, ideally in the same turn. "
        "Then call submit_shortlist with at most {k} stock ids (best first) and short notes. Stocks are anonymous ids. " + BRIEF),
    'pm': (
        "You are the Portfolio Manager. Decide today's target portfolio (weights per stock id, the rest stays in cash) "
        "from the analysts' reports. Limits: at most {k} stocks, at most {mw:.0%} per stock, total <= 100%. Consider "
        "the current holdings (keeping a stock avoids trading costs), correlation between picks and costs. Call several "
        "tools, ideally in the same turn, then call submit_proposal. " + BRIEF),
    'risk': (
        "You are the Risk Manager with veto power. Review the Portfolio Manager's proposal: position risk, correlation, "
        "portfolio drawdown, market regime and costs. You may approve it, cut weights or remove stocks, but you cannot "
        "add new stocks. Call several tools, ideally in the same turn, then call submit_final with the final weights. " + BRIEF),
}


class AgentResult(TypedDict, total=False):
    output: dict
    tools_called: list
    turns: int
    multi_tool_turns: int
    errors: int
    fallback: bool
    tokens_in: int
    tokens_out: int


def _submit_tools(max_positions):
    from langchain_core.tools import StructuredTool

    def submit_market_view(regime: str, risk_level: str, summary: str) -> str:
        """Submit the market view: regime ('bull', 'bear' or 'sideways'), risk_level ('low', 'medium' or 'high') and a
        short summary of the evidence."""
        return 'ok'

    def submit_shortlist(stock_ids: list[str], notes: str) -> str:
        """Submit the shortlist of stock ids to buy (best first, at most the allowed number) and short notes."""
        return 'ok'

    def submit_proposal(weights: dict[str, float], rationale: str) -> str:
        """Submit the proposed target weights {stock_id: weight between 0 and 1} and the rationale."""
        return 'ok'

    def submit_final(weights: dict[str, float], rationale: str) -> str:
        """Submit the final approved target weights {stock_id: weight} and the risk rationale."""
        return 'ok'

    T = StructuredTool.from_function
    return {'market': T(submit_market_view), 'signal': T(submit_shortlist), 'pm': T(submit_proposal), 'risk': T(submit_final)}


_ID_RE = re.compile(r'(?<![A-Za-z0-9])S\d{3}(?!\d)', re.I)


def _maybe_json(x):
    """Parses a JSON-like string, anything else is returned unchanged."""
    if isinstance(x, str):
        for s in (x.strip(), x.strip().replace("'", '"')):
            try:
                return json.loads(s)
            except ValueError:
                pass
    return x


def coerce_weights(args):
    """{id: weight} from the submit arguments, tolerant to common format errors."""
    args = _maybe_json(args)
    if not isinstance(args, dict):
        return None
    w = next((_maybe_json(v) for k, v in args.items() if str(k).strip().lower() == 'weights'), None)
    if w is None:
        w = {k: v for k, v in args.items() if _ID_RE.search(str(k))} or None
    if isinstance(w, list):
        try:
            w = {d.get('id') or d.get('stock_id'): d.get('weight') for d in w}
        except AttributeError:
            return None
    if not isinstance(w, dict):
        return None
    out = {}
    for k, v in w.items():
        m = _ID_RE.search(str(k))
        out[m.group(0).upper() if m else str(k)] = v
    return out


def coerce_ids(x):
    """List of stock ids from a list, a JSON string or a comma separated string."""
    x = _maybe_json(x)
    if isinstance(x, str):
        x = [s for s in re.split(r'[,\s;]+', x) if s]
    if isinstance(x, dict):
        x = list(x)
    return [str(s).strip() for s in x] if isinstance(x, (list, tuple)) else None


def _calls_from_text(text, names, submit_name, submit_keys):
    """Tool calls written as text by the model: [(name, args)]."""
    dec, calls, i = json.JSONDecoder(), [], 0
    while (j := text.find('{', i)) >= 0:
        try:
            obj, i = dec.raw_decode(text, j)
        except ValueError:
            i = j + 1
            continue
        if not isinstance(obj, dict):
            continue
        if isinstance(obj.get('function'), dict):
            obj = obj['function']
        name = obj.get('name') or obj.get('tool')
        args = _maybe_json(obj.get('arguments', obj.get('args', obj.get('parameters', {}))))
        if name in names and isinstance(args, dict):
            calls.append((name, args))
        elif submit_keys and set(submit_keys) <= {str(k).lower() for k in obj}:
            calls.append((submit_name, {str(k).lower(): v for k, v in obj.items()}))
    return calls


def run_role(llm, role, tools, submit_tool, context_text, fallback, max_turns=8, min_tools=2, system=None, validate=None):
    """Tool-calling loop of one role until a valid submit."""
    from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage

    by_name = {t.name: t for t in tools}
    model = llm.bind_tools(tools + [submit_tool])
    messages = [SystemMessage(content=system or SYSTEM[role]), HumanMessage(content=context_text)]
    used, res = [], AgentResult(tools_called=[], turns=0, multi_tool_turns=0, errors=0, fallback=False, tokens_in=0, tokens_out=0)
    consecutive_errors = 0
    submit_keys = [k.lower() for k in getattr(submit_tool, 'args', {}) or {}]
    for turn in range(max_turns):
        try:
            ai = model.invoke(messages)
        except Exception as e:
            res['turns'] += 1
            res['errors'] += 1
            res.setdefault('error_messages', []).append(f"{type(e).__name__}: {str(e)[:200]}")
            consecutive_errors += 1
            if consecutive_errors >= 2:
                break
            messages.append(HumanMessage(content=f"Your last answer could not be processed (it repeated itself or was "
                                                 f"invalid). Answer briefly: call the tools you need, then call "
                                                 f"{submit_tool.name}."))
            continue
        consecutive_errors = 0
        res['turns'] += 1
        usage = getattr(ai, 'usage_metadata', None) or {}
        res['tokens_in'] += int(usage.get('input_tokens', 0) or 0)
        res['tokens_out'] += int(usage.get('output_tokens', 0) or 0)
        messages.append(ai)
        calls = getattr(ai, 'tool_calls', None) or []
        if not calls and str(ai.content).strip():
            parsed = _calls_from_text(str(ai.content), set(by_name) | {submit_tool.name}, submit_tool.name, submit_keys)
            if parsed:
                calls = [{'name': n, 'args': a, 'id': f"text_{turn}_{k}", 'type': 'tool_call'} for k, (n, a) in enumerate(parsed)]
                messages[-1] = AIMessage(content='', tool_calls=calls)
                res['text_parsed_calls'] = res.get('text_parsed_calls', 0) + len(calls)
        if len([c for c in calls if c['name'] != submit_tool.name]) > 1:
            res['multi_tool_turns'] += 1
        if not calls:
            res['text_only_turns'] = res.get('text_only_turns', 0) + 1
            res['last_text'] = str(ai.content)[:300]
            if len(set(used)) >= min_tools:
                messages.append(HumanMessage(content=f"You have enough information. Do not write the decision as text: call "
                                                     f"the tool {submit_tool.name} now with your decision as its arguments."))
            else:
                todo = [n for n in by_name if n not in used]
                messages.append(HumanMessage(content=f"You answered without calling a tool. Call tools now (several in one "
                                                     f"turn is fine), for example: {', '.join(todo[:3] or list(by_name)[:3])}. "
                                                     f"Then call {submit_tool.name}."))
            continue
        submitted = None
        for c in calls:
            name, args, cid = c['name'], c.get('args') or {}, c.get('id') or f"call_{turn}_{c['name']}"
            if name == submit_tool.name:
                if len(set(used)) < min_tools:
                    res['rejected_submits'] = res.get('rejected_submits', 0) + 1
                    todo = [n for n in by_name if n not in used]
                    messages.append(ToolMessage(content=(
                        f"Rejected: you have used {len(set(used))} of the {min_tools} required different analysis tools "
                        f"({', '.join(sorted(set(used))) or 'none'}). Not used yet: {', '.join(todo)}. Call "
                        f"{min_tools - len(set(used))} or more of them now, then call {submit_tool.name} again."),
                        tool_call_id=cid))
                else:
                    args, err = validate(args) if validate else (args, None)
                    if err:
                        res['invalid_submits'] = res.get('invalid_submits', 0) + 1
                        messages.append(ToolMessage(content=f"Rejected: {err} Call {submit_tool.name} again.", tool_call_id=cid))
                    else:
                        submitted = args
                        messages.append(ToolMessage(content='ok', tool_call_id=cid))
                continue
            if name not in by_name:
                res['unknown_tools'] = res.get('unknown_tools', 0) + 1
                messages.append(ToolMessage(content=f"Unknown tool {name}. Available: {sorted(by_name)}", tool_call_id=cid))
                continue
            try:
                out = by_name[name].invoke(args)
            except Exception as e:
                out = json.dumps({'error': f"{type(e).__name__}: {e}"})
            used.append(name)
            res['tools_called'].append(name)
            messages.append(ToolMessage(content=str(out), tool_call_id=cid))
        if submitted is not None:
            res['output'] = submitted
            return res
    res['output'], res['fallback'] = fallback(), True
    return res


def guardrails(weights, anon, max_positions, max_weight, allowed=None):
    """Final deterministic check of the weights: known ids, limits per stock and in total."""
    notes, out = [], {}
    parsed = coerce_weights({'weights': weights}) if weights is not None else {}
    if parsed is None:
        notes.append(f"unreadable weights {str(weights)[:80]!r}")
        parsed = {}
    for sid, v in parsed.items():
        i = anon.index(sid)
        try:
            v = float(v)
        except (TypeError, ValueError):
            notes.append(f"bad weight {sid}={v!r}")
            continue
        if i is None:
            notes.append(f"unknown id {sid}")
            continue
        if allowed is not None and i not in allowed:
            notes.append(f"{sid} not in the proposal (risk manager cannot add stocks)")
            continue
        if v > 1.0 + 1e-9 and v <= 100:
            v = v / 100.0
        if v > 0:
            out[i] = min(v, max_weight)
    if len(out) > max_positions:
        keep = sorted(out, key=out.get, reverse=True)[:max_positions]
        notes.append(f"cut to {max_positions} positions")
        out = {i: out[i] for i in keep}
    s = sum(out.values())
    if s > 1.0:
        out = {i: v / s for i, v in out.items()}
        notes.append("scaled to sum 1")
    return out, notes


class LLMPolicy:
    """Policy of the LLM multi-agent system for simulate()."""

    def __init__(self, llm, store, anon, log_path, costs, max_positions=None, max_weight=0.25, decision_every=1,
                 max_turns=8, verbose_every=25, notify=None):
        self.llm, self.store, self.anon = llm, store, anon
        self.max_positions = max_positions or config.DIRECTION_TOP_K
        self.max_weight, self.decision_every, self.max_turns = max_weight, decision_every, max_turns
        self.ctx = Context(initial_capital=costs.initial_capital, peak_equity=costs.initial_capital)
        self.tools = make_tools(store, anon, self.ctx, costs, self.max_positions, max_weight)
        self.submit = _submit_tools(self.max_positions)
        self.log_path, self.verbose_every = log_path, verbose_every
        self.cache = {}
        if log_path and os.path.exists(log_path):
            with open(log_path, encoding='utf-8') as f:
                for line in f:
                    rec = json.loads(line)
                    self.cache[rec['date']] = rec
        self.records, self.day_k = [], 0
        self.notify, self._year = notify, None
        self.graph = self._build_graph()

    def _fallback_shortlist(self):
        p, calls = self.store.probs(self.ctx.t), self.store.call_row(self.ctx.t)
        if p is None:
            return {'stock_ids': [], 'notes': 'fallback: no prediction'}
        idx = [i for i in np.argsort(-p[:, 2]) if calls[i]][:self.max_positions]
        return {'stock_ids': [self.anon.id(i) for i in idx], 'notes': 'fallback: model up calls'}

    def _validator(self, role, state):
        """validate(args) for run_role."""
        anon, empty_seen = self.anon, [False]

        def unknown(ids):
            return [s for s in ids if anon.index(s) is None]

        def confirm_empty(what):
            if empty_seen[0]:
                return None
            empty_seen[0] = True
            return (f"you submitted {what}, i.e. 100% cash. If that is really your decision, submit exactly the same "
                    f"again; otherwise submit the stocks you want.")

        def check_weights(args, allowed=None, allowed_ids=()):
            w = coerce_weights(args)
            fmt = ('weights must be an object {"S014": 0.2, "S127": 0.2} of anonymous stock ids and fractions between 0 '
                   'and 1, plus a short rationale.')
            if w is None:
                return None, f"no readable weights. {fmt}"
            bad = unknown(w)
            if bad:
                return None, (f"unknown stock ids {bad[:5]}: use only the anonymous ids (like S042) from your tools"
                              + (f"; allowed here: {sorted(allowed_ids)}." if allowed_ids else '.') + f" {fmt}")
            try:
                w = {s.upper(): float(v) for s, v in w.items()}
            except (TypeError, ValueError):
                return None, f"the weights are not numbers. {fmt}"
            if allowed is not None:
                extra = [s for s in w if anon.index(s) not in allowed and w[s] > 0]
                if extra:
                    return None, (f"{extra} are not in the proposal; you can only keep, reduce or drop the proposed "
                                  f"stocks {sorted(allowed_ids)}.")
            w = {s: v for s, v in w.items() if v > 0}
            if not w and (err := confirm_empty('no stocks')):
                return None, err
            rationale = next((v for k, v in args.items() if str(k).lower() == 'rationale'), '') if isinstance(args, dict) else ''
            return {'weights': w, 'rationale': str(rationale)}, None

        if role == 'signal':
            def validate(args):
                ids = coerce_ids((args or {}).get('stock_ids'))
                if ids is None:
                    return None, 'stock_ids must be a list of anonymous stock ids like ["S014", "S127"].'
                bad = unknown(ids)
                if bad:
                    return None, f"unknown stock ids {bad[:5]}: use only the anonymous ids (like S042) from model_candidates."
                if not ids and (err := confirm_empty('an empty shortlist')):
                    return None, err
                return {'stock_ids': [s.upper() for s in ids][:self.max_positions], 'notes': str((args or {}).get('notes', ''))}, None
        elif role == 'pm':
            def validate(args):
                return check_weights(args)
        elif role == 'risk':
            prop = guardrails((state.get('pm') or {}).get('weights'), anon, self.max_positions, self.max_weight)[0]
            allowed, allowed_ids = set(prop), {anon.id(i) for i in prop}

            def validate(args):
                return check_weights(args, allowed, allowed_ids)
        else:
            validate = None
        return validate

    def _build_graph(self):
        from langgraph.graph import StateGraph, START, END

        class S(TypedDict, total=False):
            context: str
            market: dict
            signal: dict
            pm: dict
            risk: dict
            results: dict

        k, mw = self.max_positions, self.max_weight
        SYSTEM['signal'] = SYSTEM['signal'].replace('{k}', str(k))
        SYSTEM['pm'] = SYSTEM['pm'].replace('{k}', str(k)).replace('{mw:.0%}', f"{mw:.0%}")

        def node(role, make_context, fallback):
            def f(state):
                text = make_context(state)
                r = run_role(self.llm, role, self.tools[role], self.submit[role], text, fallback, self.max_turns, MIN_TOOLS[role],
                             validate=self._validator(role, state))
                results = dict(state.get('results') or {})
                results[role] = {k_: v for k_, v in r.items() if k_ != 'output'}
                return {role: r['output'], 'results': results}
            return f

        day = lambda s: s['context']
        g = StateGraph(S)
        g.add_node('market_analyst', node('market', lambda s: f"{day(s)}\nAssess the market regime today.",
                                          lambda: {'regime': 'sideways', 'risk_level': 'medium', 'summary': 'fallback'}))
        g.add_node('signal_analyst', node('signal', lambda s: f"{day(s)}\nMarket analyst: {json.dumps(s.get('market'))}\n"
                                                             f"Build today's shortlist.", self._fallback_shortlist))
        g.add_node('portfolio_manager', node('pm', lambda s: f"{day(s)}\nMarket analyst: {json.dumps(s.get('market'))}\n"
                                                            f"Signal analyst: {json.dumps(s.get('signal'))}\nDecide the target weights.",
                                             lambda: {'weights': {sid: round(1.0 / self.max_positions, 4) for sid in self._fallback_shortlist()['stock_ids']},
                                                      'rationale': 'fallback: equal weights on the model up calls'}))
        g.add_node('risk_manager', node('risk', lambda s: f"{day(s)}\nMarket analyst: {json.dumps(s.get('market'))}\n"
                                                         f"Proposal: {json.dumps(s.get('pm'))}\nReview it and submit the final weights.",
                                        lambda: None))
        g.add_edge(START, 'market_analyst')
        g.add_edge('market_analyst', 'signal_analyst')
        g.add_edge('signal_analyst', 'portfolio_manager')
        g.add_edge('portfolio_manager', 'risk_manager')
        g.add_edge('risk_manager', END)
        return g.compile()

    def _update_context(self, t, held, equity):
        c = self.ctx
        prev = c.held if c.held is not None else np.zeros(self.store.N)
        for i in np.where((held > 1e-9) & (prev <= 1e-9))[0]:
            c.entry[int(i)] = (t, self.store.md.close[t, i])
        for i in list(c.entry):
            if held[i] <= 1e-9:
                c.entry.pop(i)
        c.t, c.day_k, c.held, c.equity = t, self.day_k, held, equity
        c.peak_equity = max(c.peak_equity, equity)
        c.equity_history.append((t, equity))

    def __call__(self, date, t, scores=None, hard=None, probs=None, mv=None, params=None, kelly=None, held=None, equity=None, **_):
        N = self.store.N
        held = np.zeros(N) if held is None else np.asarray(held, dtype=float)
        equity = self.ctx.initial_capital if equity is None else float(equity)
        self._update_context(t, held, equity)
        self._progress(date, equity)
        self.day_k += 1
        if date in self.cache:
            rec = self.cache[date]
            self.records.append(rec)
            return self._weights_from_symbols(rec['weights'], held) if rec['decided'] else held
        if (self.day_k - 1) % self.decision_every != 0:
            rec = {'date': date, 'day_k': self.day_k - 1, 'decided': False, 'weights': {}}
            self._log(rec)
            return held
        t0 = time.time()
        self.ctx.tool_log = []
        ctx_text = (f"Simulation day {self.day_k - 1}. Decision at today's close; trades are executed by the system. "
                    f"Portfolio: {len(np.where(held > 1e-9)[0])} positions, {held.sum():.0%} invested.")
        state = self.graph.invoke({'context': ctx_text})
        final = state.get('risk') if state.get('risk') is not None else state.get('pm')
        pm_idx = set(guardrails((state.get('pm') or {}).get('weights'), self.anon, self.max_positions, self.max_weight)[0])
        w_idx, notes = guardrails((final or {}).get('weights'), self.anon, self.max_positions, self.max_weight, allowed=pm_idx)
        w = np.zeros(N)
        for i, v in w_idx.items():
            w[i] = v
        results = state.get('results', {})
        rec = {'date': date, 'day_k': self.day_k - 1, 'decided': True,
               'weights': {self.store.md.symbols[i]: round(float(v), 6) for i, v in w_idx.items()},
               'weights_anonymous': {self.anon.id(i): round(float(v), 6) for i, v in w_idx.items()},
               'market': state.get('market'), 'shortlist': state.get('signal'), 'proposal': state.get('pm'), 'final': final,
               'guardrail_notes': notes, 'agents': results, 'seconds': round(time.time() - t0, 1)}
        self._log(rec)
        if self.verbose_every and len([r for r in self.records if r.get('decided')]) % self.verbose_every == 1:
            tok = sum(a.get('tokens_in', 0) + a.get('tokens_out', 0) for a in results.values())
            print(f"   day {rec['day_k']:5d}: {len(w_idx)} positions, {w.sum():.0%} invested | "
                  f"{sum(len(a.get('tools_called', [])) for a in results.values())} tool calls, {tok} tokens, {rec['seconds']}s | "
                  f"fallbacks: {[k for k, a in results.items() if a.get('fallback')]}")
        return w

    def _progress(self, date, equity):
        """Reports the previous calendar year when the year changes."""
        y = str(date)[:4]
        if self._year is None:
            self._year, self._year_equity, self._year_t0, self._first_equity = y, equity, time.time(), equity
            self._year_k = len(self.records)
        elif y != self._year:
            self._send_year(equity)
            self._year, self._year_equity, self._year_t0, self._year_k = y, equity, time.time(), len(self.records)

    def _send_year(self, equity, final=False):
        if not self.notify or self._year is None:
            return
        recs = [r for r in self.records[self._year_k:] if r.get('decided')]
        new = sum(1 for r in self.records[self._year_k:] if r.get('date') not in self.cache)
        if not new:
            return
        fb = sum(1 for r in recs for a in (r.get('agents') or {}).values() if a.get('fallback'))
        llm = sum(1 for r in recs if r.get('agents'))
        from gnn_pipeline import notify
        notify.send(f"{self.notify}: {self._year} {'finished (last year)' if final else 'finished'} | year "
                    f"{equity / self._year_equity - 1:+.1%} | equity ${equity:,.0f} ({equity / self._first_equity - 1:+.0%} "
                    f"since start) | {len(recs)} decisions, {llm} with LLM, {fb} fallbacks | "
                    f"{(time.time() - self._year_t0) / 60:.0f} min")

    def finish(self, equity):
        """Reports the last, partial year."""
        self._send_year(float(equity), final=True)

    def _weights_from_symbols(self, weights, held):
        w = np.zeros(self.store.N)
        pos = {s: i for i, s in enumerate(self.store.md.symbols)}
        for s, v in weights.items():
            if s in pos:
                w[pos[s]] = v
        return w

    def _log(self, rec):
        self.records.append(rec)
        if self.log_path:
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, default=str) + '\n')


class ScriptedLLM:
    """Deterministic stand-in for the chat model, used in tests without Ollama."""

    def __init__(self):
        self.tools = []

    def bind_tools(self, tools):
        b = ScriptedLLM()
        b.tools = tools
        return b

    def invoke(self, messages):
        from langchain_core.messages import AIMessage, ToolMessage
        names = [t.name for t in self.tools]
        submit = names[-1]
        analysis = names[:-1]
        done = [m for m in messages if isinstance(m, ToolMessage)]
        usage = {'input_tokens': sum(len(str(m.content)) for m in messages) // 4, 'output_tokens': 30, 'total_tokens': 0}
        if not done:
            calls = []
            for n in analysis[:3]:
                args = {}
                schema = next(t for t in self.tools if t.name == n).args
                if 'stock_ids' in schema:
                    args['stock_ids'] = self._ids(messages)[:5] or ['S001', 'S002']
                if 'weights' in schema:
                    args['weights'] = {}
                calls.append({'name': n, 'args': args, 'id': f'c{len(calls)}'})
            return AIMessage(content='', tool_calls=calls, usage_metadata=usage)
        ids = self._ids(messages)
        if submit == 'submit_overlay':
            args = {'exposure': 0.5, 'veto_ids': ids[:1], 'rationale': 'scripted: halve exposure, veto the first stock'}
        elif submit == 'submit_market_view':
            args = {'regime': 'bull', 'risk_level': 'medium', 'summary': 'scripted'}
        elif submit == 'submit_shortlist':
            args = {'stock_ids': ids[:5], 'notes': 'scripted: up calls'}
        else:
            args = {'weights': {s: 0.2 for s in ids[:5]}, 'rationale': 'scripted: equal weights'}
        return AIMessage(content='', tool_calls=[{'name': submit, 'args': args, 'id': 'submit'}], usage_metadata=usage)

    @staticmethod
    def _ids(messages):
        """Ids of the latest 'up' calls, else the ids of the previous proposal."""
        import re
        for m in reversed(messages):
            text = str(getattr(m, 'content', ''))
            if '"candidates"' in text:
                data = json.loads(text)
                return [c['id'] for c in data['candidates'] if c['is_up_call']]
        for m in messages:
            text = str(getattr(m, 'content', ''))
            if 'Signal analyst:' in text or 'Proposal:' in text or 'Deterministic portfolio:' in text:
                return re.findall(r'S\d{3}', text)
        return []


def make_ollama_llm(model=None, base_url=None, temperature=None, seed=config.SEED, num_ctx=8192, num_predict=None):
    """ChatOllama model, the Ollama server must be running."""
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model or os.environ.get('OLLAMA_MODEL', 'qwen2.5:14b'),
                      base_url=base_url or os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434'),
                      temperature=float(os.environ.get('OLLAMA_TEMPERATURE', 0.0) if temperature is None else temperature),
                      seed=int(os.environ.get('OLLAMA_SEED', seed)), num_ctx=num_ctx,
                      num_predict=int(num_predict or os.environ.get('OLLAMA_NUM_PREDICT', 768)),
                      repeat_penalty=float(os.environ.get('OLLAMA_REPEAT_PENALTY', 1.15)), repeat_last_n=256)
