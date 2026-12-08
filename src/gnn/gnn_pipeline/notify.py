"""Optional Telegram progress messages."""
import os
import sys
import json
import glob
import ssl
import urllib.parse
import urllib.request
from datetime import datetime

from . import config


def _ctx():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def enabled():
    return bool(os.environ.get('TELEGRAM_BOT_TOKEN') and os.environ.get('TELEGRAM_CHAT_ID'))


def send(text):
    """Sends `text` to the configured chat."""
    if not enabled():
        return False
    try:
        url = f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage"
        data = urllib.parse.urlencode({'chat_id': os.environ['TELEGRAM_CHAT_ID'], 'text': text[:4000]}).encode()
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10, context=_ctx()) as r:
            return r.status == 200
    except Exception:
        return False


def chat_ids():
    """Chat ids of the latest messages to the bot."""
    url = f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/getUpdates"
    with urllib.request.urlopen(url, timeout=10, context=_ctx()) as r:
        res = json.loads(r.read().decode()).get('result', [])
    return sorted({(u['message']['chat']['id'], u['message']['chat'].get('first_name', '')) for u in res if 'message' in u})


def status_text():
    """Progress of the walk-forward runs and the HPO studies."""
    from .trainer import PREDICTION_DIR
    lines = [f"Status {datetime.now():%Y-%m-%d %H:%M} ({os.uname().nodename if hasattr(os, 'uname') else ''})"]
    runs = sorted(glob.glob(os.path.join(PREDICTION_DIR, 'pit_folds', '*')), key=os.path.getmtime)
    for d in runs[-8:]:
        metas = sorted(glob.glob(os.path.join(d, '*.json')))
        if not metas:
            continue
        last = json.load(open(metas[-1], encoding='utf-8'))
        done = os.path.exists(os.path.join(PREDICTION_DIR, f"{os.path.basename(d)}_summary.json"))
        age = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(metas[-1]))).total_seconds() / 3600
        lines.append(f"• {os.path.basename(d)}: {len(metas)} years done, last {last['test_year']} "
                     f"(val {last.get('val_score', float('nan')):+.3f}, {last['universe']['used']} stocks)"
                     + (" finished" if done else f", last fold {age:.1f} h ago"))
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        from .hpo import HPO_DIR
        dbs = sorted(glob.glob(os.path.join(HPO_DIR, '*pit*.db')), key=os.path.getmtime)[-3:]
        for db in dbs:
            name = os.path.splitext(os.path.basename(db))[0]
            st = optuna.load_study(study_name=name, storage=f"sqlite:///{db}")
            comp = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
            best = max((t.value for t in comp), default=float('nan'))
            lines.append(f"• HPO {name}: {len(st.trials)} trials ({len(comp)} complete), best {best:+.4f}")
    except Exception as e:
        lines.append(f"(HPO status unavailable: {type(e).__name__})")
    return '\n'.join(lines)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if cmd == 'chat-id':
        print(chat_ids() or "No messages yet: send any message to your bot in Telegram, then run this again.")
    elif cmd == 'test':
        print('sent' if send("Test message from the training server") else 'NOT sent (check TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)')
    elif cmd == 'status':
        text = status_text()
        print(text)
        send(text)
    else:
        send(' '.join(sys.argv[1:]))
