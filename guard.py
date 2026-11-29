"""The Guard: asks Flagsmith what the agent is allowed to do, on every call.

Design rule: FAIL CLOSED. If a flag is missing or unreadable, the answer is
"no". A safety control that defaults to "allow" is not a safety control.
"""

import os
import time
from dataclasses import dataclass

import env  # noqa: F401  (loads .env before any os.getenv below)

from tools import RISKY_TOOLS, TOOL_NAMES

# Flag names (create these in the Flagsmith dashboard, see README)
AGENT_FLAG = "agent_enabled"          # boolean  - master kill switch
MODE_FLAG = "risky_action_mode"       # value    - block | ask_human | auto
MAX_ACTIONS_FLAG = "max_actions_per_run"  # value - integer
MODEL_FLAG = "model_name"             # value    - LLM model id, e.g. gemma-4-26b-a4b-it or gemma-4-31b-it

TOOL_FLAGS = [f"tool_{n}" for n in TOOL_NAMES]
ALL_FLAGS = [AGENT_FLAG, *TOOL_FLAGS, MODE_FLAG, MAX_ACTIONS_FLAG, MODEL_FLAG]

# Hosted Gemma 4 model id. Override with LLM_MODEL, or live with the `model_name` flag.
DEFAULT_MODEL = os.getenv("LLM_MODEL", "gemma-4-26b-a4b-it")
DEFAULT_MAX_ACTIONS = 5


@dataclass
class User:
    id: str
    role: str = "trial"  # "admin" or "trial": drives Flagsmith segments


@dataclass
class Decision:
    action: str  # "allow" | "block" | "ask_human"
    reason: str


# --------------------------------------------------------------------------
# Flag sources
# --------------------------------------------------------------------------
class FlagsmithSource:
    """Real Flagsmith. Reads flags per identity so segments apply."""

    is_mock = False

    def __init__(self, environment_key, api_url=None):
        from flagsmith import Flagsmith
        from flagsmith.models import DefaultFlag

        kwargs = {
            "environment_key": environment_key,
            # Fail closed: unknown/unreachable flag => disabled, no value
            "default_flag_handler": lambda name: DefaultFlag(enabled=False, value=None),
        }
        if api_url:  # self-hosted Flagsmith
            kwargs["api_url"] = api_url
        self.client = Flagsmith(**kwargs)

    def fetch(self, user):
        flags = self.client.get_identity_flags(user.id, traits={"role": user.role})
        return _FlagsmithSnapshot(flags)


class _FlagsmithSnapshot:
    def __init__(self, flags):
        self.flags = flags

    def flag(self, name):
        f = self.flags.get_flag(name)
        return bool(f.enabled), f.value


class MockSource:
    """OFFLINE fallback so you can rehearse without Flagsmith keys.
    Not for the real demo: the point of the project is Flagsmith."""

    is_mock = True

    def __init__(self):
        self.state = {name: (True, None) for name in [AGENT_FLAG, *TOOL_FLAGS]}
        self.state[MODE_FLAG] = (True, "ask_human")
        self.state[MAX_ACTIONS_FLAG] = (True, str(DEFAULT_MAX_ACTIONS))
        self.state[MODEL_FLAG] = (True, DEFAULT_MODEL)

    def set(self, name, enabled=None, value=None):
        cur_enabled, cur_value = self.state[name]
        self.state[name] = (
            cur_enabled if enabled is None else enabled,
            cur_value if value is None else value,
        )

    def fetch(self, user):
        return _MockSnapshot(self.state, user)


class _MockSnapshot:
    def __init__(self, state, user):
        self.state, self.user = state, user

    def flag(self, name):
        enabled, value = self.state.get(name, (False, None))
        # Simulates a Flagsmith segment: "trial" users never get risky tools
        if self.user.role == "trial" and name in {f"tool_{t}" for t in RISKY_TOOLS}:
            return False, value
        return enabled, value


def build_source():
    key = os.getenv("FLAGSMITH_ENVIRONMENT_KEY")
    if key:
        return FlagsmithSource(key, api_url=os.getenv("FLAGSMITH_API_URL"))
    return MockSource()


# --------------------------------------------------------------------------
# The Guard
# --------------------------------------------------------------------------
class Guard:
    def __init__(self, source, cache_ttl=0):
        """cache_ttl > 0 reuses one flag fetch for that many seconds (the web API sets a few seconds
        so a single request doesn't call Flagsmith over and over). 0 = always fetch live."""
        self.source = source
        self.cache_ttl = cache_ttl
        self._cache = {}

    def _fetch(self, user):
        if self.cache_ttl <= 0:
            return self.source.fetch(user)
        key, now = (user.id, user.role), time.monotonic()
        hit = self._cache.get(key)
        if hit and now - hit[0] < self.cache_ttl:
            return hit[1]
        snap = self.source.fetch(user)
        self._cache[key] = (now, snap)
        return snap

    def check(self, tool, user):
        """Decide what to do with one tool call. Re-reads flags every time,
        so a dashboard change takes effect on the very next action."""
        flags = self._fetch(user)

        on, _ = flags.flag(AGENT_FLAG)
        if not on:
            return Decision("block", f"Kill switch: flag `{AGENT_FLAG}` is OFF")

        on, _ = flags.flag(f"tool_{tool}")
        if not on:
            return Decision("block", f"Tool `{tool}` is disabled for user '{user.id}' (flag `tool_{tool}`)")

        if tool in RISKY_TOOLS:
            _, mode = flags.flag(MODE_FLAG)
            mode = str(mode or "block").strip().lower()
            if mode == "auto":
                return Decision("allow", "Risky tool auto-approved (`risky_action_mode`=auto)")
            if mode == "ask_human":
                return Decision("ask_human", "Risky tool needs human approval (`risky_action_mode`=ask_human)")
            return Decision("block", f"Risky tools are blocked (`risky_action_mode`={mode})")

        return Decision("allow", "Safe tool, flag enabled")

    def agent_enabled(self, user):
        on, _ = self._fetch(user).flag(AGENT_FLAG)
        return on

    def max_actions(self, user):
        _, value = self._fetch(user).flag(MAX_ACTIONS_FLAG)
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return DEFAULT_MAX_ACTIONS

    def model(self, user):
        _, value = self._fetch(user).flag(MODEL_FLAG)
        return str(value) if value else DEFAULT_MODEL

    def snapshot(self, user):
        """All flags as {name: (enabled, value)} for display in the UI."""
        flags = self._fetch(user)
        return {name: flags.flag(name) for name in ALL_FLAGS}
