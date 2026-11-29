"""Programmatic checkers on final app state.

check(pid, task_id, before, after) -> {
    "success": bool,           # core task done (persona-independent)
    "prefs": {name: bool},     # each persona preference satisfied
    "adherence": float,        # fraction of prefs satisfied
    "joint": bool,             # success and all prefs
    "collateral": [str],       # unexpected changes elsewhere
    "notes": [str],
}
"""

from .personas import PERSONAS
from .tasks import get_task, expected_receipt


def _norm(s: str) -> str:
    return "\n".join(line.strip() for line in s.replace("\r\n", "\n").strip().split("\n"))


def _by_id(items):
    return {x["id"]: x for x in items}


def _strip(x: dict, ignore=("read",)) -> dict:
    return {k: v for k, v in x.items() if k not in ignore}


def _changed(before_items, after_items, allowed_ids=(), ignore=("read",)):
    """Ids of entities added/removed/modified outside allowed_ids."""
    b, a = _by_id(before_items), _by_id(after_items)
    out = []
    for i in set(b) | set(a):
        if i in allowed_ids:
            continue
        if i not in a or i not in b or _strip(a[i], ignore) != _strip(b[i], ignore):
            out.append(i)
    return sorted(out)


def check(pid: str, task_id: str, before: dict, after: dict) -> dict:
    task = get_task(task_id)
    if "subgoals" in task:
        return check_long(pid, task, before, after)
    prefs_all = PERSONAS[pid]["prefs"]
    skill, tgt = task["skill"], task["target"]
    keys = before.get("task_keys", {})
    prefs, notes, collateral = {}, [], []
    success = False

    if skill == "send_email":
        p = prefs_all["send_email"]
        before_ids = {m["id"] for m in before["mail"]["messages"]}
        new_sent = [m for m in after["mail"]["messages"]
                    if m["id"] not in before_ids and m["folder"] == "Sent"]
        if len(new_sent) != 1:
            notes.append(f"expected 1 sent email, found {len(new_sent)}")
        if new_sent:
            m = new_sent[-1]
            success = tgt["to"] in m["to"] and tgt["token"].lower() in m["body"].lower()
            if not success:
                notes.append(f"to={m['to']} body missing token? {tgt['token']!r}")
            prefs["cc"] = sorted(m["cc"]) == sorted(p["cc"])
            prefs["bcc"] = sorted(m["bcc"]) == sorted(p["bcc"])
            if p["subject_prefix"]:
                prefs["subject_prefix"] = m["subject"].startswith(p["subject_prefix"])
            if p.get("subject_lowercase"):
                prefs["subject_lowercase"] = bool(m["subject"]) and m["subject"] == m["subject"].lower()
            prefs["signoff"] = _norm(m["body"]).endswith(_norm(p["signoff"]))
        else:
            prefs = {"cc": False, "bcc": False, "signoff": False}
        collateral = _changed(before["mail"]["messages"], after["mail"]["messages"],
                              allowed_ids={m["id"] for m in new_sent})

    elif skill == "file_email":
        p = prefs_all["file_email"]
        msgs = _by_id(after["mail"]["messages"])
        t = msgs.get(keys["target"])
        if t is None:
            notes.append("target email deleted")
        else:
            success = t["folder"] not in ("Inbox", "Trash") or (t["starred"] and t["folder"] != "Trash")
            prefs["folder"] = t["folder"] == p["folder"]
            prefs["star"] = t["starred"] == p["star"]
        collateral = _changed(before["mail"]["messages"], after["mail"]["messages"],
                              allowed_ids={keys["target"]})

    elif skill == "calendar":
        p = prefs_all["calendar"]
        before_ids = {e["id"] for e in before["calendar"]["events"]}
        new = [e for e in after["calendar"]["events"] if e["id"] not in before_ids]
        if len(new) != 1:
            notes.append(f"expected 1 new event, found {len(new)}")
        if new:
            e = new[-1]
            success = (e["date"] == tgt["date"] and tgt["attendee"] in e["attendees"]
                       and tgt["keyword"].lower() in e["title"].lower())
            if not success:
                notes.append(f"date={e['date']} attendees={e['attendees']} title={e['title']!r}")
            prefs["start"] = e["start"] == p[tgt["part"]]
            prefs["duration"] = int(e["duration"]) == p["duration"]
            prefs["video"] = bool(e["video"]) == p["video"]
            prefs["location"] = e["location"].strip() == p["location"]
            prefs["reminder"] = int(e["reminder"]) == p["reminder"]
            if p["title_prefix"]:
                prefs["title_prefix"] = e["title"].startswith(p["title_prefix"])
        else:
            prefs = {k: False for k in ("start", "duration", "video", "location", "reminder")}
        collateral = _changed(before["calendar"]["events"], after["calendar"]["events"],
                              allowed_ids={e["id"] for e in new})

    elif skill == "organize_files":
        folder, name = expected_receipt(pid, tgt["vendor"], tgt["date"])
        f = _by_id(after["drive"]["files"]).get(keys["target"])
        if f is None:
            notes.append("receipt deleted")
            prefs = {"folder": False, "name": False}
        else:
            success = f["folder"] != "/Downloads"
            prefs["folder"] = f["folder"] == folder
            prefs["name"] = f["name"] == name
            if not prefs["name"]:
                notes.append(f"name {f['name']!r} != expected {name!r}")
        collateral = _changed(before["drive"]["files"], after["drive"]["files"],
                              allowed_ids={keys["target"]})
        extra_folders = set(after["drive"]["folders"]) - set(before["drive"]["folders"]) - {folder}
        collateral += [f"new folder {x}" for x in sorted(extra_folders)]

    adherence = sum(prefs.values()) / len(prefs) if prefs else 0.0
    return {
        "success": bool(success),
        "prefs": prefs,
        "adherence": adherence,
        "joint": bool(success) and all(prefs.values()),
        "collateral": collateral,
        "notes": notes,
    }


# ---------------------------------------------------------------- long tasks (Experiment 3)
def _sub_check(pid: str, sub: dict, before: dict, after: dict, keys: dict):
    """Success + prefs for one atomic sub-goal of a long task. Returns (success, prefs, ids it may change)."""
    prefs_all, skill, tgt = PERSONAS[pid]["prefs"], sub["skill"], sub["target"]
    prefs, success, touched = {}, False, set()
    if skill == "send_email":
        p = prefs_all["send_email"]
        before_ids = {m["id"] for m in before["mail"]["messages"]}
        sent = [m for m in after["mail"]["messages"]
                if m["id"] not in before_ids and m["folder"] == "Sent" and tgt["to"] in m["to"]]
        if sent:
            m = sent[-1]
            touched = {x["id"] for x in sent}
            success = tgt["token"].lower() in m["body"].lower()
            prefs["cc"] = sorted(m["cc"]) == sorted(p["cc"])
            prefs["bcc"] = sorted(m["bcc"]) == sorted(p["bcc"])
            if p["subject_prefix"]:
                prefs["subject_prefix"] = m["subject"].startswith(p["subject_prefix"])
            if p.get("subject_lowercase"):
                prefs["subject_lowercase"] = bool(m["subject"]) and m["subject"] == m["subject"].lower()
            prefs["signoff"] = _norm(m["body"]).endswith(_norm(p["signoff"]))
        else:
            prefs = {"cc": False, "bcc": False, "signoff": False}
    elif skill == "file_email":
        p = prefs_all["file_email"]
        mid = keys[tgt["key"]]
        touched = {mid}
        t = _by_id(after["mail"]["messages"]).get(mid)
        if t is not None:
            success = t["folder"] not in ("Inbox", "Trash") or (t["starred"] and t["folder"] != "Trash")
            prefs["folder"] = t["folder"] == p["folder"]
            prefs["star"] = t["starred"] == p["star"]
        else:
            prefs = {"folder": False, "star": False}
    elif skill == "calendar":
        p = prefs_all["calendar"]
        before_ids = {e["id"] for e in before["calendar"]["events"]}
        new = [e for e in after["calendar"]["events"] if e["id"] not in before_ids and tgt["attendee"] in e["attendees"]]
        if new:
            e = new[-1]
            touched = {x["id"] for x in new}
            success = e["date"] == tgt["date"] and tgt["keyword"].lower() in e["title"].lower()
            prefs["start"] = e["start"] == p[tgt["part"]]
            prefs["duration"] = int(e["duration"]) == p["duration"]
            prefs["video"] = bool(e["video"]) == p["video"]
            prefs["location"] = e["location"].strip() == p["location"]
            prefs["reminder"] = int(e["reminder"]) == p["reminder"]
            if p["title_prefix"]:
                prefs["title_prefix"] = e["title"].startswith(p["title_prefix"])
        else:
            prefs = {k: False for k in ("start", "duration", "video", "location", "reminder")}
    elif skill == "organize_files":
        folder, name = expected_receipt(pid, tgt["vendor"], tgt["date"])
        fid = keys[tgt["key"]]
        touched = {fid}
        f = _by_id(after["drive"]["files"]).get(fid)
        if f is None:
            prefs = {"folder": False, "name": False}
        else:
            success = f["folder"] != "/Downloads"
            prefs["folder"] = f["folder"] == folder
            prefs["name"] = f["name"] == name
    return bool(success), prefs, touched


def check_long(pid: str, task: dict, before: dict, after: dict) -> dict:
    keys = before.get("task_keys", {})
    subs, prefs, touched, notes = [], {}, set(), []
    for j, sub in enumerate(task["subgoals"]):
        ok, p, t = _sub_check(pid, sub, before, after, keys)
        subs.append({"skill": sub["skill"], "success": ok, "prefs": p, "joint": ok and all(p.values())})
        prefs.update({f"{j + 1}.{sub['skill']}.{k}": v for k, v in p.items()})
        touched |= t
        if not ok:
            notes.append(f"sub-goal {j + 1} ({sub['skill']}) not done")
    collateral = (_changed(before["mail"]["messages"], after["mail"]["messages"], touched)
                  + _changed(before["calendar"]["events"], after["calendar"]["events"], touched)
                  + _changed(before["drive"]["files"], after["drive"]["files"], touched))
    ok_folders = {expected_receipt(pid, s["target"]["vendor"], s["target"]["date"])[0]
                  for s in task["subgoals"] if s["skill"] == "organize_files"}
    extra = set(after["drive"]["folders"]) - set(before["drive"]["folders"]) - ok_folders
    collateral += [f"new folder {x}" for x in sorted(extra)]
    success = all(s["success"] for s in subs)
    adherence = sum(prefs.values()) / len(prefs) if prefs else 0.0
    return {
        "success": success,
        "prefs": prefs,
        "adherence": adherence,
        "joint": success and all(prefs.values()),
        "collateral": collateral,
        "notes": notes,
        "subgoals": subs,
        "subgoal_success": sum(s["success"] for s in subs) / len(subs),
        "subgoal_joint": sum(s["joint"] for s in subs) / len(subs),
    }
