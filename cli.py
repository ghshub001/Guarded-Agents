"""Run the guarded agent from the terminal.

    python cli.py "Clean up old files in tmp/ and email me a report" --user alice --role admin
"""

import argparse

from agent import Agent
from guard import Guard, User, build_source
from tools import Sandbox


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("--user", default="alice")
    p.add_argument("--role", default="admin", choices=["admin", "trial"])
    args = p.parse_args()

    source = build_source()
    if source.is_mock:
        print("⚠️  FLAGSMITH_ENVIRONMENT_KEY not set: using OFFLINE MOCK flags.\n")

    agent = Agent(Guard(source), Sandbox())
    state = agent.start(args.task, User(args.user, args.role))

    approval = None
    while True:
        try:
            state = agent.advance(state, approval)
        except RuntimeError as e:
            raise SystemExit(f"\n❌ {e}")
        approval = None
        if state.awaiting:
            a = state.awaiting
            print(f"\n🛑 Approval needed: {a['name']}({a['input']})\n   {a['reason']}")
            approval = input("   Approve? [y/N] ").strip().lower().startswith("y")
            continue
        break

    print("\n--- Conversation ---")
    for role, text in state.transcript:
        print(f"[{role}] {text}")
    print("\n--- Audit log ---")
    for e in agent.log:
        print(f"{e['time']}  {e['outcome']:<18} {e['tool']:<12} {e['reason']}")


if __name__ == "__main__":
    main()
