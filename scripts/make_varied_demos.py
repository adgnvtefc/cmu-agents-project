"""Record synthetic demos that vary like a person's (recorder/humanlike.py) for every (persona, task).

Stand-in for human demos until real ones exist: same outcomes as the oracle, but wording, field
order, keyboard/mouse use, navigation path and timing differ between demos and between personas.
Deterministic given --seed, so any machine regenerates the same set.

  uv run python -m scripts.make_varied_demos [--out data/varied] [--personas alice bob carol]
                                             [--splits train test dev] [--seed 0]
A take with a failed check or a stale frame is discarded and redone at a slower pace.
"""

import argparse
import asyncio
import contextlib
import io
import json
from pathlib import Path

import httpx
from playwright.async_api import async_playwright

from apps.personas import PERSONAS
from apps.tasks import task_ids
from recorder.humanlike import make_varied_driver
from recorder.record import ROOT, record_one


def kept(out: Path, persona: str, tid: str) -> bool:
    return any(json.loads(m.read_text()).get("accepted") for m in (out / persona / tid).glob("*/meta.json"))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "varied"))
    ap.add_argument("--personas", nargs="+", default=list(PERSONAS))
    ap.add_argument("--splits", nargs="+", default=["train", "test", "dev"])
    ap.add_argument("--tasks", nargs="+", default=None, help="only these task ids")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default="http://127.0.0.1:8917")
    args = ap.parse_args()
    out = Path(args.out)
    todo = args.tasks or [t for s in args.splits for t in task_ids(s)]
    bad = 0
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        for persona in args.personas:
            for tid in todo:
                if kept(out, persona, tid):
                    continue
                ok = False
                for attempt, slow in enumerate((1.0, 1.4, 2.0)):
                    httpx.post(f"{args.base}/__reset", json={"persona": persona, "task_id": tid}).raise_for_status()
                    state = httpx.get(f"{args.base}/__before").json()
                    drv = make_varied_driver(persona, tid, state, seed=args.seed, slow=slow)
                    buf = io.StringIO()
                    err = ""
                    try:
                        with contextlib.redirect_stdout(buf):
                            ok = await record_one(browser, args.base, persona, tid, driver=drv, out_root=out,
                                                  source="synthetic_varied")
                    except Exception as e:  # noqa: BLE001  (a driver step failed; nothing usable was saved)
                        err = repr(e)[:160]
                    last = max((out / persona / tid).glob("*/meta.json"), default=None)
                    meta = json.loads(last.read_text()) if last else {}
                    stale = meta.get("n_stale", 0)
                    if ok and stale:  # passed the check but a frame is stale: do not keep it
                        meta["accepted"] = False
                        last.write_text(json.dumps(meta, indent=1))
                        ok = False
                    note = "" if ok else (err or f"check={meta.get('check', {}).get('notes')} prefs={meta.get('check', {}).get('prefs')} stale={stale}")
                    print(f"{'ok  ' if ok else 'redo'} {persona:5s} {tid:17s} take {attempt + 1} steps={meta.get('n_steps')} {note}", flush=True)
                    if ok:
                        break
                bad += not ok
                if not ok:
                    print(f"GAVE UP {persona} {tid}", flush=True)
        await browser.close()
    print(f"\ndone, gave up on {bad}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
