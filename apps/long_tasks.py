"""Long-trajectory tasks (Experiment 3): several atomic sub-tasks chained into one instruction.

Each long template is its own "skill" (e.g. long_mixed), so the per-(user, skill) pipeline
(demos → C1 context / C2 skill file / C3 LoRA → eval) works unchanged. A long task is a list of
sub-goals, each one an atomic spec of an existing skill (send_email, file_email, calendar,
organize_files); persona preferences apply inside every sub-goal, so one episode has many
preference-critical points spread over 30–60 steps.

Task id: f"{template}_{k}". Instances 0-4 train, 5-7 test, 8-9 dev (same convention as tasks.py).
Train instances draw their sub-goals from the atomic TRAIN + DEV pools, test instances from the
atomic TEST + DEV pools, so a LoRA trained on atomic train demos ("C3-short") meets new entities.
Calendar sub-goals always carry the explicit date (STATUS.md decision 4).
"""

import datetime as dt
import re

from .personas import email
from .tasks import CALENDAR, DEV_IDX, FILE_EMAIL, RECEIPTS, SEND_EMAIL, TEST_IDX, TRAIN_IDX

# template -> ordered list of sub-goal skills
TEMPLATES = {
    "long_receipts": ["organize_files"] * 4,
    "long_inbox": ["file_email"] * 4 + ["send_email"],
    "long_meetings": ["calendar"] * 3,
    "long_followup": ["send_email", "calendar", "send_email"],
    "long_mixed": ["file_email", "organize_files", "calendar", "organize_files", "send_email"],
    "long_finance": ["file_email", "file_email", "organize_files", "organize_files", "send_email"],
}
LONG_SKILLS = list(TEMPLATES)
LONG_TRAIN, LONG_TEST, LONG_DEV = range(0, 5), range(5, 8), range(8, 10)

POOL_SIZE = {"send_email": len(SEND_EMAIL), "file_email": len(FILE_EMAIL),
             "calendar": len(CALENDAR), "organize_files": len(RECEIPTS)}
# In long_inbox / long_finance, the closing email reports to Finance (Leo); other templates use the pool.
FINANCE_NOTE = ("leo.martins", "Let Leo Martins know I've filed this week's finance emails and receipts.", "filed")


def _pool(split: str, skill: str) -> list[int]:
    main = TRAIN_IDX if split == "train" else TEST_IDX
    return list(main) + list(DEV_IDX)


def _date_phrase(date: str) -> str:
    d = dt.date.fromisoformat(date)
    return f"{d.strftime('%A')}, {d.strftime('%b')} {d.day}"


def _calendar_instruction(k: int) -> str:
    _, instr, date, _, _ = CALENDAR[k]
    phrase = "on " + _date_phrase(date)
    out, n = re.subn(r"(next |on )?(Monday|Tuesday|Wednesday|Thursday|Friday) (morning|afternoon)",
                     lambda m: f"{phrase}, in the {m.group(3)},", instr, count=1)
    return out.replace(",, ", ", ").replace(", to ", " to ").replace(", about ", " about ").replace(", for ", " for ")


def _sub(skill: str, k: int, j: int) -> dict:
    """Atomic sub-goal j built from atomic pool entry k. Setup keys are prefixed with s{j}_."""
    if skill == "send_email":
        to, instr, token = SEND_EMAIL[k]
        return {"skill": skill, "src": k, "instruction": instr, "setup": [],
                "target": {"to": email(to), "token": token}}
    if skill == "file_email":
        instr, target, distractor = FILE_EMAIL[k]
        return {"skill": skill, "src": k, "instruction": instr,
                "setup": [{"op": "add_email", "key": f"s{j}_target", "email": target},
                          {"op": "add_email", "key": f"s{j}_distractor", "email": distractor}],
                "target": {"key": f"s{j}_target"}}
    if skill == "calendar":
        who, _, date, part, kw = CALENDAR[k]
        return {"skill": skill, "src": k, "instruction": _calendar_instruction(k), "setup": [],
                "target": {"attendee": email(who), "date": date, "part": part, "keyword": kw}}
    if skill == "organize_files":
        vendor, date, amount, fname = RECEIPTS[k]
        return {"skill": skill, "src": k, "instruction": f"File the {vendor} receipt that's in my Downloads.",
                "setup": [{"op": "add_file", "key": f"s{j}_target",
                           "file": (fname, "/Downloads", f"Receipt — {vendor} — {date} — {amount}", "2026-11-16")}],
                "target": {"key": f"s{j}_target", "vendor": vendor, "date": date}}
    raise KeyError(skill)


def _entity(skill: str, k: int) -> str:
    """What must not repeat inside one long task (an ambiguous vendor, or two items for one person)."""
    if skill == "organize_files":
        return "vendor:" + RECEIPTS[k][0]
    if skill == "send_email":
        return "to:" + SEND_EMAIL[k][0]
    if skill == "calendar":
        return "meet:" + CALENDAR[k][0]
    if skill == "file_email":
        return "vendor:" + FILE_EMAIL[k][1][1]  # sender name, e.g. "Lyft" (clashes with a Lyft receipt)
    return f"{skill}:{k}"


def _pick(template: str, k: int) -> list[dict]:
    """Deterministic, collision-free choice of pool entries for instance k."""
    split = "train" if k in LONG_TRAIN else ("test" if k in LONG_TEST else "dev")
    used: set[str] = set()
    subs = []
    t_idx = LONG_SKILLS.index(template)
    for j, skill in enumerate(TEMPLATES[template]):
        if skill == "send_email" and template in ("long_inbox", "long_finance"):
            to, instr, token = FINANCE_NOTE
            used.add("to:" + to)
            subs.append({"skill": skill, "src": -1, "instruction": instr, "setup": [],
                         "target": {"to": email(to), "token": token}})
            continue
        pool = _pool(split, skill)
        # rotate through the pool; step 3 spreads instances, offset by template so they differ
        i = (k * 3 + j * 5 + t_idx * 7)
        while _entity(skill, pool[i % len(pool)]) in used:
            i += 1
        src = pool[i % len(pool)]
        used.add(_entity(skill, src))
        subs.append(_sub(skill, src, j))
    # receipts with the same downloaded filename would be ambiguous in the Drive list
    names = [s["setup"][0]["file"][0] for s in subs if s["skill"] == "organize_files"]
    assert len(names) == len(set(names)), (template, k, names)
    return subs


def is_long(task_id: str) -> bool:
    return task_id.rsplit("_", 1)[0] in TEMPLATES


def long_task_ids(split: str | None = None, templates=None) -> list[str]:
    idx = {"train": LONG_TRAIN, "test": LONG_TEST, "dev": LONG_DEV, None: range(10)}[split]
    return [f"{t}_{k}" for t in (templates or LONG_SKILLS) for k in idx]


def get_long_task(task_id: str) -> dict:
    template, k = task_id.rsplit("_", 1)
    k = int(k)
    split = "train" if k in LONG_TRAIN else ("test" if k in LONG_TEST else "dev")
    subs = _pick(template, k)
    lines = ["Please take care of the following:"] + [f"{j + 1}. {s['instruction']}" for j, s in enumerate(subs)]
    return {"id": task_id, "skill": template, "split": split, "instruction": "\n".join(lines),
            "setup": [op for s in subs for op in s["setup"]], "target": {}, "subgoals": subs}
