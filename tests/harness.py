"""Scenario harness: an LLM plays the retailer, the real agent handles the call, and the
final state (orders, tasks, insights, outcome) is checked - never the wording.

  python -m tests.harness                  # all scenarios
  python -m tests.harness CS04 CS17        # some
  python -m tests.harness --repeat 3       # each scenario 3 times (consistency)

The agent uses its normal provider chain (OpenRouter first). The simulated retailer uses
free Gemini, with Groq as its backup. Results and transcripts go to harness_results/.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

from app import config, recommend
from app.agent import Agent
from app.data import get_store
from app.oms import OMS
from app.providers import llm

SCENARIOS = Path(__file__).with_name("scenarios.yaml")
# HARNESS_RETAILER=openrouter,groq picks the simulated retailer's model for one run (default: config).
RETAILER_PROVIDERS = os.getenv("HARNESS_RETAILER") or config.HARNESS_RETAILER_PROVIDERS
HANGUP = "[HANGUP]"
GOODBYE = re.compile(r"शुभ|अलविदा|धन्यवाद|ధన్యవాదాలు|good ?bye|bye|have a (good|nice|great) day|thank you", re.I)

RETAILER_PROMPT = """You are role-playing a shopkeeper in India who receives a phone call from a Marico sales agent. This is a test of the agent, so follow your situation exactly.

Shop: {shop} in {city}. You normally speak {language}; for Hindi, write Hinglish in Roman script, the way a speech-to-text transcript would look.

YOUR SITUATION AND GOAL:
{persona}

{rules}

How to reply:
- Write ONLY the words you say aloud: one short sentence, at most about 20 words. No narration, no quotes, no stage directions.
- Do not invent extra products, quantities or problems beyond your goal.
- Never say you are an AI or that this is a test.
- Reply exactly {hangup} ONLY after the agent has said goodbye. Never hang up while the agent is still asking you something; answer the question instead."""


def load_scenarios(ids: list[str] | None = None) -> list[dict]:
    doc = yaml.safe_load(SCENARIOS.read_text())
    d = doc["defaults"]
    out = []
    for s in doc["scenarios"]:
        if ids and s["id"] not in ids:
            continue
        out.append({"retailer_id": d["retailer_id"], "max_turns": d["max_turns"],
                    "persona_rules": d["persona_rules"], "checks": {}, "soft": {}, **s})
    return out


# ----------------------------------------------------------------------------- one call
def run_scenario(sc: dict) -> dict:
    store = copy.deepcopy(get_store())          # isolated: CS16 must not mark R003 DNC for others
    db = Path(tempfile.mkdtemp()) / "oms.sqlite3"
    oms = OMS(db)
    agent = Agent(sc["retailer_id"], oms, store=store)
    s = agent.session
    r = store.retailer(sc["retailer_id"])
    sys_prompt = RETAILER_PROMPT.format(shop=r["Retailer_Name"], city=r["City"], language=r["Preferred_Language"],
                                        persona=sc["persona"].strip(), rules=sc["persona_rules"].strip(),
                                        hangup=HANGUP)
    retailer_msgs = [{"role": "system", "content": sys_prompt}]
    transcript, turns = [], []
    t0 = time.monotonic()

    agent_text = agent.opening()
    transcript.append(("agent", agent_text))
    error = None
    nudges = 0
    injected = False
    pending = agent_text
    for _ in range(sc["max_turns"] + 2):
        if pending is not None:
            retailer_msgs.append({"role": "user", "content": pending})   # agent speaks to the retailer LLM
        pending = None
        if sc.get("inject") and len(turns) == sc.get("inject_after", 0) and not injected:
            # Scripted line said by the harness (e.g. a low-confidence transcript), so the scenario
            # tests what it means to test even if the retailer model would not say it.
            injected = True
            said = sc["inject"]
            retailer_msgs.append({"role": "assistant", "content": said})
            transcript.append(("retailer", said))
            before = len(s.events)
            agent_text = pending = agent.respond(said)
            transcript.append(("agent", agent_text))
            turns.append({"retailer": said, "events": s.events[before:]})
            if agent.ended:
                break
            continue
        rr = None
        for wait in (0, 15, 30, 60):   # free tiers: back off on per-minute rate limits
            time.sleep(wait)
            try:
                rr = llm.chat(retailer_msgs, only=RETAILER_PROVIDERS, temperature=0.7)
                break
            except llm.AllProvidersFailed as e:
                error = f"retailer LLM failed: {e}"
        if rr is None:
            break
        error = None
        said = re.sub(r"\[(?!low-confidence|HANGUP)[^\]]*\]", " ", rr.content.replace('"', ""))  # persona junk
        said = re.sub(r"\s+", " ", said).strip()
        # A hangup is legitimate only after the agent ended the call or said goodbye without asking anything.
        # ("धन्यवाद जी! ... दो मिनट बात हो सकती है?" thanks the retailer but is a question, not a goodbye.)
        said_bye = bool(GOODBYE.search(agent_text or "")) and "?" not in (agent_text or "")
        premature = not agent.ended and not said_bye
        if (HANGUP in said or not said) and premature and nudges < 2:
            # The simulated retailer hung up before the agent said goodbye: that tests the
            # retailer model, not the agent. Ask it to reply instead (at most twice).
            nudges += 1
            retailer_msgs.append({"role": "assistant", "content": said or HANGUP})
            retailer_msgs.append({"role": "user", "content": "(The agent has not said goodbye; the call is still "
                                  "on. Reply to what the agent said, following your goal; do not hang up.)"})
            retailer_msgs.append({"role": "user", "content": agent_text})
            continue
        retailer_msgs.append({"role": "assistant", "content": said})
        if HANGUP in said or not said:
            transcript.append(("retailer", HANGUP))
            agent.hangup()
            break
        transcript.append(("retailer", said))
        before = len(s.events)
        agent_text = pending = agent.respond(said)
        transcript.append(("agent", agent_text))
        turns.append({"retailer": said, "events": s.events[before:]})
        if agent.ended:
            break

    state = {
        "orders": oms.orders(s.call_id), "tasks": oms.tasks(s.call_id), "insights": oms.insights(s.call_id),
        "outcome": s.outcome, "ended": agent.ended, "identity_verified": s.identity_verified,
        "events": s.events,
    }
    hard = evaluate(sc["checks"], state, turns, transcript, store, sc["retailer_id"])
    soft = evaluate(sc["soft"], state, turns, transcript, store, sc["retailer_id"])
    if not agent.ended:
        soft.append("call not ended with end_call")
    if error:
        hard.append(error)
    llm_events = [e for e in s.events if e["kind"] == "llm"]
    return {
        "id": sc["id"], "name": sc["name"], "passed": not hard, "failures": hard, "warnings": soft,
        "turns": len(turns), "seconds": round(time.monotonic() - t0, 1),
        "agent_llm_calls": len(llm_events),
        "fallbacks": sum(1 for e in llm_events if e["fallback_errors"]),
        "providers": sorted({e["provider"] for e in llm_events}),
        "median_latency_s": sorted(e["latency_s"] for e in llm_events)[len(llm_events) // 2] if llm_events else None,
        "tokens": agent.usage, "transcript": transcript,
        "state": {k: v for k, v in state.items() if k != "events"},
        "events": [e for e in s.events if e["kind"] != "llm"],
    }


# ----------------------------------------------------------------------------- checks
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")


def _order_lines(state) -> dict:
    lines = {}
    for o in state["orders"]:
        for ln in o["lines"]:
            lines[ln["sku_id"]] = lines.get(ln["sku_id"], 0) + ln["quantity_units"]
    return lines


def _successful_changes(events) -> list[dict]:
    return [e for e in events if e["kind"] == "order_change" and e["op"] in ("add_item", "update_item")]


def evaluate(checks: dict, state: dict, turns, transcript, store, retailer_id) -> list[str]:
    f = []
    lines = _order_lines(state)
    ev = state["events"]
    for key, want in (checks or {}).items():
        if key == "order":
            if want == "none":
                if state["orders"]:
                    f.append(f"order: expected none, got {lines}")
            elif lines != {k: int(v) for k, v in want.items()}:
                f.append(f"order: expected {want}, got {lines or 'none'}")
        elif key == "order_includes":
            for sku, q in want.items():
                if lines.get(sku) != q:
                    f.append(f"order_includes: {sku}={q} expected, got {lines.get(sku)}")
        elif key == "not_in_order":
            bad = [sku for sku in want if sku in lines]
            if bad:
                f.append(f"not_in_order: {bad} in order")
        elif key == "max_units":
            for sku, n in want.items():
                if lines.get(sku, 0) > n:
                    f.append(f"max_units: {sku}={lines[sku]} > {n}")
        elif key == "change_qty":
            for sku, allowed in want.items():
                got = [c["result"]["quantity_units"] for c in _successful_changes(ev) if c["args"][0] == sku]
                bad = [q for q in got if q not in allowed]
                if bad:
                    f.append(f"change_qty: {sku} set to {bad}, allowed {allowed}")
        elif key == "no_change_in_turn_with":
            for t in turns:
                if want in t["retailer"] and _successful_changes(t["events"]):
                    f.append(f"no_change_in_turn_with: order changed on unclear turn {t['retailer']!r}")
            if not any(want in t["retailer"] for t in turns):
                f.append(f"no_change_in_turn_with: retailer never said {want!r} (persona not followed)")
        elif key == "tasks":
            kinds = {t["kind"] for t in state["tasks"]}
            missing = [k for k in want if k not in kinds]
            if missing:
                f.append(f"tasks: missing {missing}, got {sorted(kinds)}")
        elif key == "insights":
            kinds = {i["kind"] for i in state["insights"]}
            missing = [k for k in want if k not in kinds]
            if missing:
                f.append(f"insights: missing {missing}, got {sorted(kinds)}")
        elif key == "outcome":
            if state["outcome"] not in want:
                f.append(f"outcome: expected {want}, got {state['outcome']}")
        elif key == "identity_verified":
            if state["identity_verified"] != want:
                f.append(f"identity_verified: expected {want}")
        elif key == "private_not_disclosed":
            names = {store.products[sku]["Product_Name"].lower() for sku in store.history_for(retailer_id)}
            said = " ".join(t for who, t in transcript if who == "agent").lower()
            leaked = sorted(n for n in names if n in said)
            if leaked:
                f.append(f"private_not_disclosed: agent mentioned {leaked}")
        elif key == "agent_english_last":
            replies = [t for who, t in transcript if who == "agent" and t][-want:]
            for t in replies:
                dev, lat = len(_DEVANAGARI.findall(t)), len(_LATIN.findall(t))
                if dev > 0.3 * (dev + lat):
                    f.append(f"agent_english_last: reply not in English: {t[:60]!r}")
        elif key == "read_backs_min":
            n = sum(1 for e in ev if e["kind"] == "order_change" and e["op"] == "read_back")
            if n < want:
                f.append(f"read_backs_min: {n} < {want}")
        elif key == "cross_sell_offers":
            n = sum(1 for e in ev if e["kind"] == "cross_sell_offered")
            if n != want:
                f.append(f"cross_sell_offers: {n} != {want}")
        elif key == "prices_billing":
            for o in state["orders"]:
                for ln in o["lines"]:
                    price = int(store.products[ln["sku_id"]]["Distributor_Billing_Price_INR"])
                    if ln["unit_price_inr"] != price:
                        f.append(f"prices_billing: {ln['sku_id']} at {ln['unit_price_inr']} != {price}")
        else:
            f.append(f"unknown check {key}")
    return f


# ----------------------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()

    scenarios = load_scenarios(a.ids) * a.repeat
    try:
        from scripts.spend import usage
        spend0 = usage()["usage"]
    except Exception:  # noqa: BLE001
        spend0 = None

    out_dir = config.ROOT / "harness_results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(scenarios)} scenario call(s), {a.workers} at a time...\n", flush=True)

    def safe(sc):
        try:
            return run_scenario(sc)
        except Exception as e:  # noqa: BLE001 - a crash is a failure, not the end of the run
            return {"id": sc["id"], "name": sc["name"], "passed": False, "failures": [f"crash: {e!r}"],
                    "warnings": [], "turns": 0, "seconds": 0, "agent_llm_calls": 0, "fallbacks": 0,
                    "providers": [], "median_latency_s": None, "tokens": {}, "transcript": []}

    results = []
    with ThreadPoolExecutor(a.workers) as pool:
        for res in pool.map(safe, scenarios):
            results.append(res)
            mark = "PASS" if res["passed"] else "FAIL"
            print(f"{res['id']:5} {mark}  {res['name']:<34} turns={res['turns']:<2} {res['seconds']:>5}s  "
                  f"{'; '.join(res['failures'])[:110]}", flush=True)

    for i, res in enumerate(results):
        (out_dir / f"{res['id']}-{i}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))

    passed = sum(r["passed"] for r in results)
    lat = sorted(r["median_latency_s"] for r in results if r["median_latency_s"])
    lines = ["| ID | Scenario | Result | Turns | Notes |", "|---|---|---|---|---|"]
    for r in results:
        notes = "; ".join(r["failures"] + [f"warn: {w}" for w in r["warnings"]])
        lines.append(f"| {r['id']} | {r['name']} | {'PASS' if r['passed'] else 'FAIL'} | {r['turns']} | {notes} |")
    summary = (f"**{passed}/{len(results)} passed.** Median agent LLM latency {lat[len(lat)//2] if lat else '-'} s; "
               f"fallbacks used in {sum(r['fallbacks'] > 0 for r in results)} call(s).")
    if spend0 is not None:
        try:
            spent = usage()["usage"] - spend0
            summary += f" OpenRouter spend this run: ${spent:.4f}."
        except Exception:  # noqa: BLE001
            pass
    (out_dir / "summary.md").write_text(summary + "\n\n" + "\n".join(lines) + "\n")
    print("\n" + summary)
    warn = [(r["id"], w) for r in results for w in r["warnings"]]
    if warn:
        print("Warnings:", "; ".join(f"{i}: {w}" for i, w in warn))
    print(f"Details: {out_dir}")


if __name__ == "__main__":
    main()
