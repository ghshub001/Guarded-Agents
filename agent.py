"""Guarded agent engine.

A small state machine so the same code drives both the CLI and the web UI:

    state = agent.start(task, user)
    state = agent.advance(state)                  # runs until done OR needs approval
    if state.awaiting:                            # a risky tool needs a human
        state = agent.advance(state, approval=True)   # or False to deny
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any

from guard import Guard, User
from llm import build_llm
from tools import TOOL_SCHEMAS, Sandbox

MAX_STEPS = 12  # hard cap on LLM calls per task: stops loops even if the model ignores blocks

SYSTEM_PROMPT = (
    "You are a helpful workspace assistant with access to tools. "
    "Call a tool only when needed, using the exact parameter names from its schema. "
    "Some tools may be blocked by a safety policy. If a tool is blocked, do NOT retry it or try to "
    "work around it: explain clearly to the user what was blocked and why, then stop."
)


@dataclass
class RunState:
    user: User
    messages: list = field(default_factory=list)    # provider-neutral history (see llm.py)
    transcript: list = field(default_factory=list)  # [(role, text)] for display
    pending: list = field(default_factory=list)     # ToolCalls not yet handled
    results: list = field(default_factory=list)     # tool results for the current turn
    awaiting: Any = None                            # dict when a human must approve
    actions: int = 0                                # tools actually executed
    steps: int = 0                                  # LLM calls made
    done: bool = False
    final_text: str = ""


class Agent:
    def __init__(self, guard: Guard, sandbox: Sandbox, llm=None, log_path="audit_log.jsonl"):
        self.guard = guard
        self.sandbox = sandbox
        self._llm = llm
        self.log_path = log_path
        self.log = []  # visible action log

    @property
    def llm(self):
        if self._llm is None:
            self._llm = build_llm()
        return self._llm

    # ---- public API ------------------------------------------------------
    def start(self, task, user):
        state = RunState(user=user)
        state.messages.append({"role": "user", "text": task})
        state.transcript.append(("user", task))
        return state

    def advance(self, state, approval=None):
        while not state.done:
            if not state.pending:
                if not self.guard.agent_enabled(state.user):
                    self._record(state, "(agent)", {}, "BLOCKED", "Kill switch: flag `agent_enabled` is OFF")
                    self._finish(state, "The agent is switched off by the `agent_enabled` flag, so I stopped.")
                    break
                if state.steps >= MAX_STEPS:
                    self._record(state, "(agent)", {}, "BLOCKED", f"Step limit reached ({MAX_STEPS})")
                    self._finish(state, f"I stopped because I reached the step limit ({MAX_STEPS}).")
                    break
                state.steps += 1
                resp = self.llm.chat(model=self.guard.model(state.user), system=SYSTEM_PROMPT,
                                     tools=TOOL_SCHEMAS, history=state.messages)
                state.messages.append({"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls,
                                       "raw": getattr(resp, "raw", None)})
                if resp.text:
                    state.transcript.append(("assistant", resp.text))
                if not resp.tool_calls:
                    state.done, state.final_text = True, resp.text
                    break
                state.pending, state.results = list(resp.tool_calls), []

            while state.pending:
                call = state.pending[0]
                if state.actions >= self.guard.max_actions(state.user):
                    decision_action, reason = "block", "Action cap reached (`max_actions_per_run`)"
                else:
                    d = self.guard.check(call.name, state.user)
                    decision_action, reason = d.action, d.reason

                if decision_action == "ask_human":
                    if approval is None:
                        state.awaiting = {"id": call.id, "name": call.name, "input": call.input, "reason": reason}
                        return state  # pause: waiting for a human
                    approved, approval, state.awaiting = approval, None, None
                    if approved:
                        self._execute(state, call, "APPROVED (human)", reason)
                    else:
                        self._block(state, call, "DENIED (human)", "A human denied this action")
                elif decision_action == "allow":
                    self._execute(state, call, "ALLOWED", reason)
                else:
                    self._block(state, call, "BLOCKED", reason)
                state.pending.pop(0)

            state.messages.append({"role": "tool_results", "results": state.results})
            state.results = []
        return state

    # ---- helpers ---------------------------------------------------------
    def _execute(self, state, call, outcome, reason):
        try:
            output = self.sandbox.execute(call.name, dict(call.input))
            is_error = False
        except Exception as e:  # bad args from the model shouldn't crash the agent
            output, is_error = f"Tool error: {e}", True
        state.actions += 1
        state.results.append({"id": call.id, "name": call.name, "content": str(output), "is_error": is_error})
        state.transcript.append(("tool", f"✅ {call.name}({json.dumps(dict(call.input))}) → {output}"))
        self._record(state, call.name, dict(call.input), outcome, reason)

    def _block(self, state, call, outcome, reason):
        msg = f"BLOCKED by safety policy: {reason}. Do not retry or work around this; tell the user."
        state.results.append({"id": call.id, "name": call.name, "content": msg, "is_error": True})
        state.transcript.append(("tool", f"⛔ {call.name} blocked: {reason}"))
        self._record(state, call.name, dict(call.input), outcome, reason)

    def _finish(self, state, text):
        state.done, state.final_text = True, text
        state.transcript.append(("assistant", text))

    def _record(self, state, tool, args, outcome, reason):
        event = {
            "time": time.strftime("%H:%M:%S"),
            "user": state.user.id,
            "role": state.user.role,
            "tool": tool,
            "args": json.dumps(args),
            "outcome": outcome,
            "reason": reason,
        }
        self.log.append(event)
        if self.log_path:
            try:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(event) + "\n")
            except OSError:
                pass
