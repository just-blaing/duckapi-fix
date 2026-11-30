import json
import threading
import time
from pathlib import Path

path = Path(__file__).resolve().parent / "stats.json"
lock = threading.Lock()
days = {}
try:
    days = json.loads(path.read_text(encoding="utf-8"))
except (OSError, ValueError):
    days = {}


def est(chars):
    return (chars + 3) // 4


def add(chars_in, chars_out):
    day = time.strftime("%Y-%m-%d")
    with lock:
        cur = days.setdefault(day, {"in": 0, "out": 0, "req": 0})
        cur["in"] += est(chars_in)
        cur["out"] += est(chars_out)
        cur["req"] += 1
        for old in sorted(days)[:-90]:
            del days[old]
        try:
            path.write_text(json.dumps(days), encoding="utf-8")
        except OSError:
            pass


def last(n):
    out = []
    now = time.time()
    for i in range(n - 1, -1, -1):
        day = time.strftime("%Y-%m-%d", time.localtime(now - i * 86400))
        cur = days.get(day, {})
        out.append({"day": day, "in": cur.get("in", 0), "out": cur.get("out", 0), "req": cur.get("req", 0)})
    return out
