"""Offline tests for the stateless web core. Run:  python test_web.py"""

import os

os.environ["STATE_SECRET"] = "test-secret"

import webcore
from guard import MODE_FLAG, Guard, MockSource, User
from llm import LLMResponse, ToolCall


class ScriptedLLM:
    """Stateless fake: decides the next step from the conversation so far, like a real model
    (important because every web request builds a brand-new LLM client)."""

    def chat(self, model, system, tools, history):
        n_assistant = sum(1 for h in history if h["role"] == "assistant")
        script = [("list_files", {}), ("delete_file", {"path": "tmp/old_cache_2022.tmp"})]
        if n_assistant < len(script):
            name, args = script[n_assistant]
            return LLMResponse("", [ToolCall(f"c{n_assistant}", name, args)], raw=[{"functionCall": {"name": name, "args": args}}])
        return LLMResponse("All done.", [])


def test_pause_resume_approve_across_stateless_requests():
    src = MockSource()
    r1 = webcore.run_task("clean up", "alice", "admin", src, llm=ScriptedLLM())
    assert r1["awaiting"]["name"] == "delete_file" and not r1["done"]
    assert "tmp/old_cache_2022.tmp" in r1["files"]            # not deleted yet

    r2 = webcore.resume(r1["state"], True, src, llm=ScriptedLLM())   # brand-new agent, state from token
    assert r2["done"] and r2["awaiting"] is None and r2["error"] is None
    assert "tmp/old_cache_2022.tmp" not in r2["files"]
    assert [e["outcome"] for e in r2["log"]] == ["ALLOWED", "APPROVED (human)"]
    assert r2["transcript"][-1] == ["assistant", "All done."]


def test_resume_deny_keeps_file():
    src = MockSource()
    r1 = webcore.run_task("clean up", "alice", "admin", src, llm=ScriptedLLM())
    r2 = webcore.resume(r1["state"], False, src, llm=ScriptedLLM())
    assert "tmp/old_cache_2022.tmp" in r2["files"] and r2["log"][-1]["outcome"] == "DENIED (human)"


def test_flag_change_between_requests_takes_effect():
    src = MockSource()
    r1 = webcore.run_task("clean up", "alice", "admin", src, llm=ScriptedLLM())
    assert r1["awaiting"]
    src.set("tool_delete_file", enabled=False)     # someone flips the flag while the human decides
    r2 = webcore.resume(r1["state"], True, src, llm=ScriptedLLM())
    assert "tmp/old_cache_2022.tmp" in r2["files"]  # approval does not override the flag
    assert r2["log"][-1]["outcome"] == "BLOCKED"


def test_tampered_token_rejected():
    src = MockSource()
    r1 = webcore.run_task("clean up", "alice", "admin", src, llm=ScriptedLLM())
    body, sig = r1["state"].rsplit(".", 1)
    for bad in (body + "x." + sig, body + "." + "0" * len(sig), "garbage", ""):
        try:
            webcore.resume(bad, True, src, llm=ScriptedLLM())
            assert False, "should have been rejected"
        except ValueError:
            pass


def test_token_signed_with_other_secret_rejected():
    src = MockSource()
    r1 = webcore.run_task("clean up", "alice", "admin", src, llm=ScriptedLLM())
    os.environ["STATE_SECRET"] = "different-secret"
    try:
        webcore.resume(r1["state"], True, src, llm=ScriptedLLM())
        assert False
    except ValueError:
        pass
    finally:
        os.environ["STATE_SECRET"] = "test-secret"


def test_resume_without_pending_approval_rejected():
    src = MockSource()
    src.set(MODE_FLAG, value="auto")
    r1 = webcore.run_task("clean up", "alice", "admin", src, llm=ScriptedLLM())
    assert r1["done"]
    try:
        webcore.resume(r1["state"], True, src, llm=ScriptedLLM())
        assert False
    except ValueError as e:
        assert "approval" in str(e)


def test_llm_error_is_returned_not_raised():
    class Boom:
        def chat(self, **kw):
            raise RuntimeError("Gemma API error 401 (invalid API key?)")
    r = webcore.run_task("hi", "alice", "admin", MockSource(), llm=Boom())
    assert "401" in r["error"] and r["state"]


def test_invalid_role_rejected():
    try:
        webcore.run_task("hi", "alice", "root", MockSource(), llm=ScriptedLLM())
        assert False
    except ValueError:
        pass


def test_flag_snapshot_lists_all_flags():
    flags = webcore.flag_snapshot("alice", "trial", MockSource())
    names = {f["name"] for f in flags}
    assert {"agent_enabled", "tool_delete_file", "risky_action_mode", "model_name"} <= names
    assert next(f for f in flags if f["name"] == "tool_delete_file")["enabled"] is False  # trial segment


def test_guard_cache_limits_flag_fetches():
    class Counting(MockSource):
        calls = 0
        def fetch(self, user):
            Counting.calls += 1
            return super().fetch(user)
    g = Guard(Counting(), cache_ttl=5)
    u = User("a", "admin")
    g.agent_enabled(u); g.model(u); g.max_actions(u); g.check("list_files", u)
    assert Counting.calls == 1
    Counting.calls = 0
    g0 = Guard(Counting())          # default: always live
    g0.agent_enabled(u); g0.model(u)
    assert Counting.calls == 2


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)} tests passed.")
