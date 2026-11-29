"""Stateless core for the web API (Vercel runs short-lived functions that remember nothing).

Each response carries a signed `state` token holding the whole run (conversation, sandbox files, log,
pending approval). The browser sends it back to continue. The HMAC signature stops anyone editing it,
for example to forge an approval for an action the agent never requested.

No web framework in here, so it is easy to test offline.
"""

import base64
import hashlib
import hmac
import json
import os

from agent import Agent, RunState
from guard import Guard, User
from llm import ToolCall
from tools import Sandbox

VALID_ROLES = {"admin", "trial"}
FLAG_CACHE_SECONDS = 5  # one request reuses a single Flagsmith fetch; a new request always re-fetches


# ---------------------------------------------------------------- signing
def _secret():
    return (os.getenv("STATE_SECRET") or "insecure-dev-secret-change-me").encode()


def signing_is_secure():
    return bool(os.getenv("STATE_SECRET"))


def _b64e(b):
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _b64d(s):
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def sign(payload):
    body = _b64e(json.dumps(payload, separators=(",", ":")).encode())
    sig = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify(token):
    try:
        body, sig = token.rsplit(".", 1)
    except (ValueError, AttributeError):
        raise ValueError("Malformed state token")
    expected = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise ValueError("Invalid state token (signature mismatch)")
    return json.loads(_b64d(body))


# ---------------------------------------------------------------- (de)serialising a run
def _call_to_dict(c):
    return {"id": c.id, "name": c.name, "input": c.input}


def _call_from_dict(d):
    return ToolCall(d["id"], d["name"], d["input"])


def dump(state, agent):
    messages = []
    for m in state.messages:
        m = dict(m)
        if "tool_calls" in m:
            m["tool_calls"] = [_call_to_dict(c) for c in m["tool_calls"]]
        messages.append(m)
    return {
        "user": {"id": state.user.id, "role": state.user.role},
        "messages": messages,
        "transcript": [list(t) for t in state.transcript],
        "pending": [_call_to_dict(c) for c in state.pending],
        "results": state.results,
        "awaiting": state.awaiting,
        "actions": state.actions,
        "steps": state.steps,
        "done": state.done,
        "final_text": state.final_text,
        "log": agent.log,
        "files": agent.sandbox.files,
        "outbox": agent.sandbox.outbox,
    }


def load(d):
    state = RunState(user=User(d["user"]["id"], d["user"]["role"]))
    for m in d["messages"]:
        m = dict(m)
        if "tool_calls" in m:
            m["tool_calls"] = [_call_from_dict(c) for c in m["tool_calls"]]
        state.messages.append(m)
    state.transcript = [tuple(t) for t in d["transcript"]]
    state.pending = [_call_from_dict(c) for c in d["pending"]]
    state.results = d["results"]
    state.awaiting = d["awaiting"]
    state.actions, state.steps = d["actions"], d["steps"]
    state.done, state.final_text = d["done"], d["final_text"]
    return state, d["files"], d["outbox"], d["log"]


# ---------------------------------------------------------------- running
def _make_agent(source, llm, files=None, outbox=None, log=None):
    sandbox = Sandbox()
    if files is not None:
        sandbox.files, sandbox.outbox = dict(files), list(outbox or [])
    agent = Agent(Guard(source, cache_ttl=FLAG_CACHE_SECONDS), sandbox, llm=llm, log_path=None)
    if log:
        agent.log = list(log)
    return agent


def _advance(agent, state, approval):
    error = None
    try:
        agent.advance(state, approval)
    except RuntimeError as e:  # LLM/API problems: bad key, rate limit, network
        error = str(e)
    payload = dump(state, agent)
    return {
        "state": sign(payload),
        "transcript": payload["transcript"],
        "log": payload["log"],
        "files": sorted(payload["files"]),
        "outbox": payload["outbox"],
        "awaiting": payload["awaiting"],
        "done": state.done,
        "error": error,
    }


def run_task(task, user_id, role, source, llm=None):
    """Start a fresh run (fresh sandbox) and go until it finishes or needs approval."""
    if role not in VALID_ROLES:
        raise ValueError("role must be 'admin' or 'trial'")
    agent = _make_agent(source, llm)
    state = agent.start(task, User(user_id, role))
    return _advance(agent, state, None)


def resume(token, approve, source, llm=None):
    """Continue a paused run after a human approved or denied the pending action."""
    state, files, outbox, log = load(verify(token))
    if not state.awaiting:
        raise ValueError("Nothing is waiting for approval")
    agent = _make_agent(source, llm, files, outbox, log)
    return _advance(agent, state, bool(approve))


def flag_snapshot(user_id, role, source):
    if role not in VALID_ROLES:
        raise ValueError("role must be 'admin' or 'trial'")
    snap = Guard(source).snapshot(User(user_id, role))
    return [{"name": n, "enabled": e, "value": v} for n, (e, v) in snap.items()]
