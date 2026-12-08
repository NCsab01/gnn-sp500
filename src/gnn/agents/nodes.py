"""The five nodes of the deterministic agent."""
import numpy as np

from gnn_pipeline.backtest import regime_on, eligible, rank_candidates, size_positions, vol_scale


def market_regime_node(state):
    """Market regime filter."""
    p = state['params']
    ok = bool(regime_on(state['mv'], p, state['t']))
    if p.regime_filter:
        msg = (f"[Regime] {p.regime_symbol} >= SMA{p.regime_window}: trading allowed" if ok
               else f"[Regime] {p.regime_symbol} < SMA{p.regime_window}: 100% cash today")
    else:
        msg = "[Regime] filter off"
    return {'regime_ok': ok, 'logs': state.get('logs', []) + [msg]}


def signal_node(state):
    """Eligible stocks from the model signal."""
    p = state['params']
    if not state['regime_ok']:
        return {'candidates': np.array([], dtype=int)}
    mask = eligible(state['scores'], p, state['hard'])
    cand = np.where(mask)[0]
    filters = []
    if p.require_class is not None:
        filters.append(f"class == {p.require_class}")
    if p.min_score is not None:
        filters.append(f"score >= {p.min_score}")
    msg = f"[Signal] {len(cand)}/{len(mask)} eligible" + (f" ({', '.join(filters)})" if filters else "")
    return {'candidates': cand, 'logs': state['logs'] + [msg]}


def selection_node(state):
    """Top-K selection."""
    if len(state['candidates']) == 0:
        return {'selected': np.array([], dtype=int), 'logs': state['logs'] + ["[Selection] nothing to buy"]}
    chosen = rank_candidates(state['scores'], state['params'], state['hard'],
                             sectors=getattr(state['mv'], 'sectors', None))
    names = ', '.join(f"{state['symbols'][i]} ({state['scores'][i]:+.3f})" for i in chosen)
    return {'selected': chosen, 'logs': state['logs'] + [f"[Selection] top-{len(chosen)}: {names}"]}


def risk_node(state):
    """Position sizing and volatility targeting."""
    p = state['params']
    w = size_positions(state['selected'], state['scores'], p, len(state['scores']), state.get('kelly'))
    w, scale = vol_scale(w, state['mv'], state['t'], p)
    if p.sizing == 'kelly' and len(state['selected']):
        k = state['kelly']
        probs = k.prob_row(state['scores'])[state['selected']]
        detail = f"Kelly x{p.kelly_fraction} (P(r>0) {probs.min():.3f}-{probs.max():.3f}, b={k.b:.2f})"
    else:
        detail = 'per-slot (1/top_k each, rest cash)' if p.allocation == 'per_slot' else 'equal weights'
    if p.vol_target:
        detail += f", volatility target {p.vol_target:.0%}: x{scale:.2f}"
    msg = f"[Risk] {detail}: invested {w.sum():.0%}, cash {1 - w.sum():.0%}"
    return {'weights': w, 'logs': state['logs'] + [msg]}


def supervisor_node(state):
    """Final checks of the target weights."""
    w = state['weights']
    if w.sum() > 1 + 1e-6 or (w < -1e-12).any():
        raise ValueError(f"{state['date']}: invalid weights (sum {w.sum():.4f})")
    held = {state['symbols'][i]: round(float(w[i]), 4) for i in np.where(w > 0)[0]}
    return {'report': {'date': state['date'], 'regime_ok': state['regime_ok'], 'positions': held,
                       'invested': float(w.sum())},
            'logs': state['logs'] + [f"[Supervisor] {state['date']}: {len(held)} positions, {w.sum():.0%} invested"]}
