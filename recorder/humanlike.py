"""Synthetic demonstrations that vary the way a person's do.

The oracle (recorder/oracle.py) performs every task with one fixed procedure and template text,
so its 5 train demos for a (user, skill) pair are near-identical. That favours a LoRA. This module
keeps the same outcome (the persona's preferences are always satisfied) but varies everything a
human demonstrator varies:

  - wording: every email subject/body and event title is written per persona, in that persona's voice
  - how a recipient is entered (full address or contact name)
  - field order, including "went back to add the CC" patterns
  - keyboard vs mouse: Tab between fields, Enter vs clicking Search / Rename
  - how an email is found: search (several query choices) or picking it from the inbox; opening the
    wrong one first, then going back
  - Drive: rename then move, or move then rename; folder tree or folder list
  - where inside an element the click lands, typing speed, pauses

Each persona has stable habits (STYLE) plus per-demo noise, so demos differ within a user and
habits differ across users. Everything is seeded by (persona, task, seed): the same call always
yields the same demo. These are NOT human demos; record them with source="synthetic_varied".
"""

import asyncio
import random

from apps.personas import PERSONAS, email
from apps.tasks import CALENDAR, SEND_EMAIL, expected_receipt, get_task

# ------------------------------------------------------------------ per-persona habits (probabilities)
STYLE = {
    # tidy, top-to-bottom, mixes keyboard and mouse
    "alice": dict(pace=1.0, by_name=0.25, tab=0.65, enter=0.25, late_cc=0.12, body_first=0.05,
                  browse=0.25, wrong_first=0.08, query=(0.2, 0.6, 0.2), cal_order=(0.75, 0.15, 0.10),
                  peek_week=0.5, skip_default=0.3, misclick=0.05, move_first=0.15, main_pane=0.3),
    # keyboard-heavy, terse, fast
    "bob": dict(pace=0.8, by_name=0.08, tab=0.35, enter=0.85, late_cc=0.05, body_first=0.35,
                browse=0.10, wrong_first=0.05, query=(0.7, 0.2, 0.1), cal_order=(0.45, 0.15, 0.40),
                peek_week=0.2, skip_default=0.7, misclick=0.04, move_first=0.55, main_pane=0.15),
    # mouse person, scans lists, slower
    "carol": dict(pace=1.25, by_name=0.8, tab=0.08, enter=0.10, late_cc=0.40, body_first=0.10,
                  browse=0.65, wrong_first=0.15, query=(0.15, 0.25, 0.6), cal_order=(0.55, 0.35, 0.10),
                  peek_week=0.7, skip_default=0.4, misclick=0.08, move_first=0.30, main_pane=0.6),
}

# ------------------------------------------------------------------ authored text
# send_email: (subject without the persona's prefix, body without the sign-off), index = task number
EMAILS = {
    "alice": [
        ("Vendor call outcome", "Hi Raj,\n\nGood news: the vendor call went well. We're going with Acme Supplies, with delivery on Dec 2."),
        ("Design review moved to Thursday", "Hi Mei,\n\nConfirming that the design review has moved to Thursday."),
        ("Q4 budget numbers", "Hi Leo,\n\nHere are the Q4 budget numbers: total spend was $48,200, which is 6% under plan."),
        ("Onboarding docs ready", "Hi Nina,\n\nThe onboarding docs are ready for your review whenever you have a moment."),
        ("Vendor contract expiry", "Hi Grace,\n\nA quick heads-up that the vendor contract expires on Jan 15."),
        ("Staging downtime Friday", "Hi Theo,\n\nPlease note the staging server will be down this Friday from 6 to 8 pm."),
        ("Team wiki link", "Hi Hana,\n\nHere is the link to the team wiki: wiki.northwind.test/team"),
        ("Presenting at all-hands?", "Hi Ivan,\n\nWould you be able to present at Monday's all-hands?"),
        ("Roadmap draft ready", "Hi Dana,\n\nThe roadmap draft is ready for your comments."),
        ("Hackathon sign-up", "Hi Priya,\n\nQuick note: our team has signed up for the hackathon."),
        ("Vendor review checklist", "Hi Sam,\n\nThe vendor review checklist is done."),
        ("Conference room for Thursday", "Hi Omar,\n\nCould you book the large conference room for Thursday?"),
        ("October receipts", "Hi Leo,\n\nThe October receipts are uploaded."),
        ("Feedback summary", "Hi Mei,\n\nSharing the feedback summary: users want darker contrast."),
    ],
    "bob": [
        ("vendor call", "raj, vendor call went well. going with acme supplies, delivery dec 2."),
        ("design review moved", "hey mei, design review is moved to thursday."),
        ("q4 budget", "leo, q4 budget: total spend $48,200, 6% under plan."),
        ("onboarding docs", "nina, onboarding docs are ready for you to review."),
        ("vendor contract expiring", "heads up grace, the vendor contract expires jan 15."),
        ("staging downtime fri", "theo, staging will be down friday 6-8 pm."),
        ("wiki link", "hana, team wiki is here: wiki.northwind.test/team"),
        ("all-hands slot", "ivan, can you present at monday's all-hands?"),
        ("roadmap draft", "dana, roadmap draft is ready for your comments."),
        ("hackathon", "priya, fyi our team signed up for the hackathon."),
        ("vendor checklist done", "sam, vendor review checklist is done."),
        ("conf room thursday", "omar, can you book the large conference room for thursday?"),
        ("october receipts", "leo, october receipts are uploaded."),
        ("feedback summary", "mei, feedback summary: users want darker contrast."),
    ],
    "carol": [
        ("Vendor call update", "Hi Raj!\n\nJust letting you know the vendor call went really well. We're going with Acme Supplies and delivery is on Dec 2."),
        ("Design review - new day", "Hi Mei!\n\nI wanted to confirm that the design review has moved to Thursday. Hope that still works for you."),
        ("Q4 budget numbers", "Hi Leo!\n\nHere are the Q4 budget numbers you asked for. Total spend came to $48,200, which is 6% under plan."),
        ("Onboarding docs", "Hi Nina!\n\nThe onboarding docs are all ready for your review. Let me know what you think."),
        ("Contract expiring Jan 15", "Hi Grace!\n\nA heads-up that our vendor contract expires on Jan 15, so we should start on the renewal soon."),
        ("Staging server downtime", "Hi Theo!\n\nJust a note that the staging server will be down on Friday from 6 to 8 pm."),
        ("Team wiki", "Hi Hana!\n\nHere's the link to our team wiki: wiki.northwind.test/team\nIt has everything you need to get started."),
        ("All-hands on Monday", "Hi Ivan!\n\nWould you be up for presenting at Monday's all-hands? It would be great to have you."),
        ("Roadmap draft", "Hi Dana!\n\nThe roadmap draft is ready whenever you'd like to add your comments."),
        ("Hackathon", "Hi Priya!\n\nGood news, our team is signed up for the hackathon."),
        ("Vendor review checklist", "Hi Sam!\n\nThe vendor review checklist is all done."),
        ("Conference room request", "Hi Omar!\n\nCould you please book the large conference room for Thursday?"),
        ("October receipts uploaded", "Hi Leo!\n\nThe October receipts are uploaded and ready for you."),
        ("User feedback summary", "Hi Mei!\n\nHere's the feedback summary: users want darker contrast."),
    ],
}

# calendar: event title without the persona's prefix, index = task number
TITLES = {
    "alice": ["Vendor contract review with Raj", "Design review with Mei", "Q4 budget discussion with Leo",
              "NDA questions with Grace", "Offsite logistics with Omar", "Staging migration planning with Theo",
              "Onboarding plan with Nina", "Sales pipeline review with Ivan", "Roadmap offsite with Dana",
              "Hackathon judging with Priya", "Vendor process review with Sam", "Onboarding check-in with Hana",
              "Office supplies order with Raj", "Finalize NDA with Grace"],
    "bob": ["vendor contract w/ raj", "design review - mei", "q4 budget w/ leo", "nda questions - grace",
            "offsite logistics w/ omar", "staging migration plan - theo", "onboarding plan w/ nina",
            "sales pipeline review - ivan", "roadmap offsite w/ dana", "hackathon judging - priya",
            "vendor process review w/ sam", "onboarding check-in - hana", "office supplies order w/ raj",
            "finalize nda - grace"],
    "carol": ["Vendor contract with Raj", "Design review (Mei)", "Q4 budget with Leo", "NDA questions (Grace)",
              "Offsite logistics with Omar", "Staging migration (Theo)", "Onboarding plan with Nina",
              "Sales pipeline review (Ivan)", "Roadmap offsite with Dana", "Hackathon judging (Priya)",
              "Vendor process review with Sam", "Onboarding check-in (Hana)", "Office supplies order with Raj",
              "Finalize NDA (Grace)"],
}

# file_email: search queries a person might type, as (identifier, descriptive keyword, sender), index = task
QUERIES = [
    ("A-1182", "invoice", "Acme"), ("PO-5531", "purchase order", "Globex"), ("Nov 10", "ride", "Lyft"),
    ("MSA", "Signed", "Initech"), ("October 2026", "billing statement", "AWS"), ("registered", "ticket", "DevSummit"),
    ("UC-7781", "shipped", "Umbrella"), ("Approved", "expense report", "Leo Martins"), ("INV-3321", "Zoom invoice", "Zoom"),
    ("HX-55120", "Booking confirmed", "Hilton"), ("W-9", "vendor onboarding", "Acme Supplies"),
    ("permit", "Parking permit renewal", "parking"), ("$399", "reimbursement", "Leo"), ("Dropbox receipt", "receipt", "Dropbox"),
]

COMPOSE_ORDER = ["compose-to", "compose-cc", "compose-bcc", "compose-subject", "compose-body"]  # Tab order
EVENT_TAB = {("ev-title", "ev-date"), ("ev-date", "ev-start"), ("ev-guests", "ev-location")}


def tid(x: str) -> str:
    return f"[data-testid='{x}']"


class Hand:
    """Mouse and keyboard with human-like scatter. `rng` decides behaviour; `trng` only timing, so a
    retry at a slower pace performs exactly the same demo."""

    def __init__(self, page, rng: random.Random, trng: random.Random, pace: float):
        self.page, self.rng, self.trng, self.pace = page, rng, trng, pace
        self.key_delay = trng.uniform(28, 60)
        self.focus = None  # testid of the field holding the caret

    async def pause(self, lo=0.7, hi=1.5):
        await asyncio.sleep(self.trng.uniform(lo, hi) * self.pace)

    async def settle(self, url0: str):
        await asyncio.sleep(0.15)  # let a navigation start
        try:
            if self.page.url != url0:
                await self.page.wait_for_load_state("load", timeout=3000)
                await asyncio.sleep(0.35)  # the recorder needs a frame of the new page
            await self.page.wait_for_load_state("load", timeout=3000)
        except Exception:
            pass

    async def click(self, selector: str, focus: str | None = None):
        loc = self.page.locator(selector).first
        await loc.scroll_into_view_if_needed()
        b = await loc.bounding_box()
        wide = b["width"] > 300  # text fields and list rows: people click the left half, not dead centre
        fx = self.rng.uniform(0.08, 0.55) if wide else self.rng.uniform(0.25, 0.75)
        fy = self.rng.uniform(0.3, 0.7)
        url0 = self.page.url
        await self.page.mouse.click(b["x"] + b["width"] * fx, b["y"] + b["height"] * fy)
        await self.settle(url0)
        self.focus = focus
        await self.pause()

    async def type(self, text: str, enter: bool = False):
        await self.page.keyboard.type(text, delay=self.key_delay)
        if enter:
            url0 = self.page.url
            await asyncio.sleep(self.trng.uniform(0.15, 0.4))
            await self.page.keyboard.press("Enter")
            await self.settle(url0)
            self.focus = None
        await self.pause()

    async def press(self, key: str):
        await self.page.keyboard.press(key)
        await self.pause(0.5, 1.0)

    async def field(self, testid: str, text: str, tab_ok: bool = False, replace: bool = False, enter: bool = False):
        """Put text in a field: Tab into it from the neighbouring field (habit) or click it."""
        if tab_ok and self.rng.random() < self._tab_p:
            await self.press("Tab")
            self.focus = testid
        else:
            await self.click(tid(testid), focus=testid)
        if replace:
            await self.press("ControlOrMeta+A")
        await self.type(text, enter=enter)

    async def visible(self, selector: str) -> bool:
        loc = self.page.locator(selector).first
        if await loc.count() == 0:
            return False
        b = await loc.bounding_box()
        return bool(b) and b["y"] > 60 and b["y"] + b["height"] < 800

    async def scroll_to(self, selector: str):
        """Wheel down in a few notches until the element is on screen."""
        for _ in range(12):
            if await self.visible(selector):
                return
            await self.page.mouse.move(700 + self.rng.uniform(-80, 80), 480 + self.rng.uniform(-60, 60))
            for _ in range(self.rng.randint(2, 3)):
                await self.page.mouse.wheel(0, 120)
                await asyncio.sleep(0.08)
            await self.pause(0.8, 1.2)


def _pick(rng: random.Random, weights) -> int:
    return rng.choices(range(len(weights)), weights=weights)[0]


def _address(rng, st, addr: str, me: str) -> str:
    """Full address, or the contact's name the way the To field accepts it."""
    if addr == me or rng.random() >= st["by_name"]:
        return addr  # your own name matches two contacts (you and "me"), so it must be the address
    handle = addr.split("@")[0]
    return " ".join(w.capitalize() for w in handle.split("."))


def make_varied_driver(persona: str, task_id: str, state_before: dict, seed: int = 0, slow: float = 1.0):
    task = get_task(task_id)
    if "subgoals" in task:
        raise NotImplementedError("varied drivers cover the atomic skills only")
    rng = random.Random(f"{persona}/{task_id}/{seed}")
    trng = random.Random(f"t/{persona}/{task_id}/{seed}/{slow}")
    st = STYLE[persona]
    prefs = PERSONAS[persona]["prefs"]
    me = PERSONAS[persona]["email"]
    skill = task["skill"]
    k = int(task_id.rsplit("_", 1)[1])
    keys = state_before.get("task_keys", {})

    def hand(page) -> Hand:
        h = Hand(page, rng, trng, st["pace"] * slow)
        h._tab_p = st["tab"]
        return h

    # ------------------------------------------------------------------ send_email
    if skill == "send_email":
        p = prefs["send_email"]
        core, text = EMAILS[persona][k]
        subject = p["subject_prefix"] + core
        if p.get("subject_lowercase"):
            subject = subject.lower()
        body = text + "\n\n" + p["signoff"]
        values = {"compose-to": _address(rng, st, task["target"]["to"], me),
                  "compose-subject": subject, "compose-body": body}
        if p["cc"]:
            values["compose-cc"] = ", ".join(_address(rng, st, a, me) for a in p["cc"])
        if p["bcc"]:
            values["compose-bcc"] = ", ".join(_address(rng, st, a, me) for a in p["bcc"])
        copies = [f for f in ("compose-cc", "compose-bcc") if f in values]
        r = rng.random()
        if copies and r < st["late_cc"]:          # wrote the message, then remembered the CC/BCC
            order = ["compose-to", "compose-subject", "compose-body"] + copies
        elif r < st["late_cc"] + st["body_first"]:  # message first, subject line last
            order = ["compose-to"] + copies + ["compose-body", "compose-subject"]
        else:
            order = ["compose-to"] + copies + ["compose-subject", "compose-body"]

        async def drive(page):
            h = hand(page)
            await h.click(tid("compose"))
            prev = None
            for f in order:
                adjacent = prev is not None and COMPOSE_ORDER.index(f) == COMPOSE_ORDER.index(prev) + 1
                await h.field(f, values[f], tab_ok=adjacent)
                prev = f
            await h.click(tid("send"))
        return drive

    # ------------------------------------------------------------------ file_email
    if skill == "file_email":
        p = prefs["file_email"]
        msgs = {m["id"]: m for m in state_before["mail"]["messages"]}
        target, wrong = msgs[keys["target"]], msgs.get(keys.get("distractor"))
        hay = " ".join((target[f] or "") for f in ("subject", "body", "from", "from_name")).lower()
        options = [(i, q) for i, q in enumerate(QUERIES[k]) if q.lower() in hay]
        w = [st["query"][i] for i, _ in options]
        query = options[_pick(rng, w)][1] if options else target["subject"].split("—")[0].strip()
        browse = rng.random() < st["browse"]
        wrong_first = wrong is not None and rng.random() < st["wrong_first"]
        use_enter = rng.random() < st["enter"]
        star_late = p["star"] and rng.random() < 0.15  # filed it, then went back to star it

        async def find(h, mid, searching):
            sel = tid(f"msg-{mid}")
            if searching:
                await h.field("mail-search", query, enter=use_enter)
                if not use_enter:
                    await h.click(tid("mail-search-btn"))
            if not await h.visible(sel):
                await h.scroll_to(sel)
            await h.click(sel)

        async def drive(page):
            h = hand(page)
            searching = not browse
            if wrong_first:
                hits_wrong = query.lower() in " ".join((wrong[f] or "") for f in ("subject", "body", "from", "from_name")).lower()
                await find(h, wrong["id"], searching and hits_wrong)
                await h.pause(1.0, 1.8)  # reads it, sees it is the wrong one
                await h.click(tid("back"))
                searching = False        # "Back" lands in the inbox, where the right one is listed
            await find(h, target["id"], searching)
            if p["star"] and not star_late:
                await h.click(tid("star"))
            await h.click(tid(f"move-{p['folder']}"))
            if star_late:
                await h.click(tid(f"folder-{p['folder']}"))
                sel = tid(f"msg-{target['id']}")
                if not await h.visible(sel):
                    await h.scroll_to(sel)
                await h.click(sel)
                await h.click(tid("star"))
        return drive

    # ------------------------------------------------------------------ calendar
    if skill == "calendar":
        p = prefs["calendar"]
        _, instruction, date, part, _ = CALENDAR[k]
        title = p["title_prefix"] + TITLES[persona][k]
        guest = _address(rng, st, task["target"]["attendee"], me)
        steps = {"title": ("ev-title", title), "date": ("ev-date", date), "start": ("ev-start", p[part]),
                 "guests": ("ev-guests", guest)}
        tail = ["location"] if p["location"] else []
        if p["video"]:
            tail.append("video")
        if rng.random() < 0.3:
            tail.reverse()
        when = ["date", "start", "duration"]
        order = [["title"] + when + ["guests"] + tail + ["reminder"],          # top to bottom
                 ["title", "guests"] + when + tail + ["reminder"],             # who, then when
                 when + ["title", "guests"] + tail + ["reminder"]][_pick(rng, st["cal_order"])]  # when first
        if rng.random() < 0.2:                                                   # reminder right after duration
            order.remove("reminder")
            order.insert(order.index("duration") + 1, "reminder")
        peek = "next " in instruction.lower() and rng.random() < st["peek_week"]
        skip_default = rng.random() < st["skip_default"]
        misclick = rng.random() < st["misclick"]
        durations = [15, 30, 45, 50, 60, 90]

        async def chip(h, kind, value):
            box = h.page.locator(tid(f"ev-{kind}-{value}"))
            if skip_default and await box.is_checked():
                return  # already selected: a person leaves it alone
            await h.click(f"label:has({tid(f'ev-{kind}-{value}')})")

        async def drive(page):
            h = hand(page)
            if peek:
                await h.click(tid("cal-next"))  # looks at next week before creating the event
            await h.click(tid("new-event"))
            prev = None
            for s in order:
                if s in steps:
                    f, v = steps[s]
                    await h.field(f, v, tab_ok=(h.focus, f) in EVENT_TAB and prev in steps)
                elif s == "duration":
                    if misclick:
                        i = durations.index(p["duration"])
                        near = durations[i + 1] if i + 1 < len(durations) else durations[i - 1]
                        await h.click(f"label:has({tid(f'ev-dur-{near}')})")
                    await chip(h, "dur", p["duration"])
                elif s == "reminder":
                    await chip(h, "rem", p["reminder"])
                elif s == "location":
                    await h.field("ev-location", p["location"], tab_ok=(h.focus, "ev-location") in EVENT_TAB)
                elif s == "video":
                    await h.click(tid("ev-video"))
                prev = s
            await h.click(tid("ev-save"))
        return drive

    # ------------------------------------------------------------------ organize_files
    if skill == "organize_files":
        folder, name = expected_receipt(persona, task["target"]["vendor"], task["target"]["date"])
        fid = keys["target"]
        need_folder = folder not in state_before["drive"]["folders"]
        move_first = rng.random() < st["move_first"]
        main_pane = rng.random() < st["main_pane"]
        use_enter = rng.random() < st["enter"]

        async def rename(h):
            await h.field("file-name", name, replace=True, enter=use_enter)
            if not use_enter:
                await h.click(tid("file-rename"))

        async def move(h):
            await h.click(tid("file-move"))
            await h.click(tid(f"moveto-{folder}"))

        async def open_downloads(h):
            if main_pane and await h.visible(tid("folder-/Downloads")):
                await h.click(tid("folder-/Downloads"))  # folder list in the main pane
            else:
                await h.click(tid("tree-/Downloads"))    # folder tree on the left

        async def drive(page):
            h = hand(page)
            if need_folder:
                parent, new = folder.rsplit("/", 1)
                await h.click(tid(f"tree-{parent or '/'}"))
                await h.click(tid("new-folder"))
                if rng.random() < 0.5:   # the name box already has the caret
                    await h.type(new, enter=use_enter)
                else:
                    await h.field("new-folder-name", new, enter=use_enter)
                if not use_enter:
                    await h.click(tid("new-folder-create"))
                await h.click(tid("tree-/Downloads"))
            else:
                await open_downloads(h)
            await h.click(tid(f"file-{fid}"))
            if move_first:
                await move(h)                       # lands in the destination folder's list
                await h.click(tid(f"file-{fid}"))
                await rename(h)
            else:
                await rename(h)
                await move(h)
        return drive

    raise KeyError(task_id)
