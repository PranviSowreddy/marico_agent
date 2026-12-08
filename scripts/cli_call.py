"""Text-mode call: you play the retailer, the agent replies. M2 check before voice.

  python -m scripts.cli_call R003            # normal call
  python -m scripts.cli_call R003 --debug    # also show tool calls and results
  python -m scripts.cli_call R001            # Do-Not-Call retailer: call is refused
  python -m scripts.cli_call R003 --provider groq,gemini   # free providers only
Type /quit to hang up.
"""
import argparse
import json
import os

from app.agent import Agent
from app.tools import CallBlocked

DIM, CYAN, YELLOW, RESET = "\033[2m", "\033[36m", "\033[33m", "\033[0m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("retailer_id")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--provider", help="comma list of providers to use, e.g. groq,gemini (free). "
                    "Default: full chain from config, starting with paid OpenRouter")
    a = ap.parse_args()
    if a.provider:
        os.environ["LLM_ONLY"] = a.provider

    try:
        agent = Agent(a.retailer_id.upper())
    except CallBlocked as e:
        print(f"{YELLOW}CALL NOT PLACED: {e}{RESET}")
        return

    def show(ev):
        if ev["kind"] == "tool" and a.debug:
            res = json.dumps(ev["result"], ensure_ascii=False, default=str)
            print(f"{DIM}  -> {ev['name']}({ev['arguments']}) = {res[:400]}{RESET}")
        elif ev["kind"] == "llm" and (a.debug or ev["errors"]):
            print(f"{DIM}  [{ev['provider']} {ev['latency_s']}s] {'; '.join(ev['errors'])}{RESET}")
    agent.on_event = show

    s = agent.session
    print(f"{DIM}Calling {s.retailer_id} ({s.language}) - call {s.call_id}. /quit to hang up.{RESET}")
    print(f"{CYAN}Agent:{RESET} {agent.opening()}")
    while not agent.ended:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            text = "/quit"
        if text == "/quit":
            break
        if text:
            print(f"{CYAN}Agent:{RESET} {agent.respond(text)}")

    print(f"\n{DIM}--- outcome: {s.outcome} | tokens: {agent.usage}{RESET}")
    for o in s.oms.orders(s.call_id):
        print(json.dumps(o, ensure_ascii=False, indent=2, default=str))
    for t in s.oms.tasks(s.call_id):
        print(f"task: {t}")
    for i in s.oms.insights(s.call_id):
        print(f"insight: {i}")


if __name__ == "__main__":
    main()
