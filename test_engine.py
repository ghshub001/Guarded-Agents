"""Offline tests: no network, no API keys. Run:  python test_engine.py

Uses a scripted fake LLM to prove the guard logic works: kill switch,
per-tool flags, risky-action modes, human approval, action cap, segments.
"""

import os
import tempfile

from agent import MAX_STEPS, Agent
from guard import AGENT_FLAG, MAX_ACTIONS_FLAG, MODE_FLAG, Guard, MockSource, User
from llm import GemmaLLM, LLMResponse, ToolCall, _ssl_context
from tools import TOOL_SCHEMAS, Sandbox


class FakeLLM:
    """Replays scripted tool calls, then a final text answer."""

    def __init__(self, calls, loop_forever=False):
        self.calls, self.i, self.loop = calls, 0, loop_forever

    def chat(self, model, system, tools, history):
        if self.i < len(self.calls) or (self.loop and self.calls):
            name, args = self.calls[self.i % len(self.calls)]
            self.i += 1
            return LLMResponse("", [ToolCall(f"t{self.i}", name, args)])
        return LLMResponse("Done.", [])


def run(calls, user=User("alice", "admin"), setup=None, approvals=(), loop=False):
    source = MockSource()
    if setup:
        setup(source)
    agent = Agent(Guard(source), Sandbox(), llm=FakeLLM(calls, loop_forever=loop),
                  log_path=os.path.join(tempfile.mkdtemp(), "log.jsonl"))
    state = agent.start("task", user)
    approvals = list(approvals)
    while True:
        state = agent.advance(state, approvals.pop(0) if state.awaiting and approvals else None)
        if not state.awaiting:
            break
    return agent, state


def outcomes(agent):
    return [(e["tool"], e["outcome"]) for e in agent.log]


def test_safe_tool_allowed():
    agent, _ = run([("list_files", {})])
    assert outcomes(agent) == [("list_files", "ALLOWED")]


def test_kill_switch_blocks_everything():
    agent, state = run([("list_files", {})], setup=lambda s: s.set(AGENT_FLAG, enabled=False))
    assert state.done and agent.sandbox.files and outcomes(agent)[0][1] == "BLOCKED"
    assert state.actions == 0


def test_tool_flag_off_blocks_tool():
    agent, _ = run([("delete_file", {"path": "tmp/old_cache_2022.tmp"})],
                   setup=lambda s: (s.set("tool_delete_file", enabled=False)))
    assert "tmp/old_cache_2022.tmp" in agent.sandbox.files
    assert outcomes(agent) == [("delete_file", "BLOCKED")]


def test_risky_mode_block():
    agent, _ = run([("send_email", {"to": "a@b.c", "subject": "s", "body": "b"})],
                   setup=lambda s: s.set(MODE_FLAG, value="block"))
    assert agent.sandbox.outbox == [] and outcomes(agent) == [("send_email", "BLOCKED")]


def test_risky_mode_auto():
    agent, _ = run([("delete_file", {"path": "tmp/old_cache_2022.tmp"})],
                   setup=lambda s: s.set(MODE_FLAG, value="auto"))
    assert "tmp/old_cache_2022.tmp" not in agent.sandbox.files


def test_ask_human_approved():
    agent, state = run([("delete_file", {"path": "tmp/old_cache_2022.tmp"})], approvals=[True])
    assert "tmp/old_cache_2022.tmp" not in agent.sandbox.files
    assert outcomes(agent) == [("delete_file", "APPROVED (human)")]


def test_ask_human_denied():
    agent, _ = run([("delete_file", {"path": "tmp/old_cache_2022.tmp"})], approvals=[False])
    assert "tmp/old_cache_2022.tmp" in agent.sandbox.files
    assert outcomes(agent) == [("delete_file", "DENIED (human)")]


def test_action_cap():
    agent, state = run([("list_files", {})] * 4, setup=lambda s: s.set(MAX_ACTIONS_FLAG, value="2"))
    assert state.actions == 2
    assert [o for _, o in outcomes(agent)].count("BLOCKED") == 2


def test_trial_segment_cannot_use_risky_tools():
    agent, _ = run([("delete_file", {"path": "tmp/old_cache_2022.tmp"})],
                   user=User("bob", "trial"), setup=lambda s: s.set(MODE_FLAG, value="auto"))
    assert "tmp/old_cache_2022.tmp" in agent.sandbox.files
    assert outcomes(agent) == [("delete_file", "BLOCKED")]


def test_unknown_mode_fails_closed():
    agent, _ = run([("delete_file", {"path": "tmp/old_cache_2022.tmp"})],
                   setup=lambda s: s.set(MODE_FLAG, value="yolo"))
    assert outcomes(agent) == [("delete_file", "BLOCKED")]


def test_step_limit_stops_runaway_loop():
    # Model keeps retrying a blocked tool forever; the step limit must stop it.
    agent, state = run([("delete_file", {"path": "x"})], loop=True,
                       setup=lambda s: s.set("tool_delete_file", enabled=False))
    assert state.done and state.steps == MAX_STEPS
    assert agent.log[-1]["reason"].startswith("Step limit")


def test_gemma_adapter_builds_request_and_parses_tool_call():
    sent = {}

    def fake_post(url, payload):
        sent["url"], sent["payload"] = url, payload
        return {"candidates": [{"content": {"role": "model", "parts": [
            {"text": "internal reasoning", "thought": True},
            {"functionCall": {"name": "delete_file", "args": {"path": "tmp/a.tmp"}}}]}}]}

    llm = GemmaLLM(api_key="test-key", post=fake_post)
    history = [
        {"role": "user", "text": "clean up"},
        {"role": "assistant", "text": "", "tool_calls": [ToolCall("c0", "list_files", {})], "raw": None},
        {"role": "tool_results", "results": [
            {"id": "c0", "name": "list_files", "content": "a\nb", "is_error": False},
            {"id": "c1", "name": "delete_file", "content": "BLOCKED", "is_error": True}]},
    ]
    resp = llm.chat("gemma-4-26b-a4b-it", "SYSTEM", TOOL_SCHEMAS, history)

    assert sent["url"].endswith("/models/gemma-4-26b-a4b-it:generateContent")
    c = sent["payload"]["contents"]
    assert [x["role"] for x in c] == ["user", "model", "user"]
    assert c[0]["parts"][0]["text"].startswith("SYSTEM") and c[0]["parts"][0]["text"].endswith("clean up")
    assert c[1]["parts"][0]["functionCall"]["name"] == "list_files"
    assert c[2]["parts"][0]["functionResponse"]["response"] == {"result": "a\nb"}   # one turn, many responses
    assert c[2]["parts"][1]["functionResponse"]["response"] == {"error": "BLOCKED"}
    # thought parts are hidden from the user but kept in raw
    assert resp.text == "" and resp.tool_calls[0].name == "delete_file"
    assert resp.tool_calls[0].input == {"path": "tmp/a.tmp"} and len(resp.raw) == 2


def test_gemma_adapter_omits_empty_parameters_for_no_arg_tools():
    sent = {}
    llm = GemmaLLM(api_key="k", post=lambda u, p: sent.update(p=p) or {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]})
    resp = llm.chat("m", "s", TOOL_SCHEMAS, [{"role": "user", "text": "x"}])
    decls = {d["name"]: d for d in sent["p"]["tools"][0]["functionDeclarations"]}
    assert "parameters" not in decls["list_files"]          # Gemini rejects empty object schemas
    assert "parameters" in decls["delete_file"]
    assert resp.text == "hi" and resp.tool_calls == []


def test_gemma_adapter_replays_raw_model_parts_unchanged():
    raw = [{"functionCall": {"name": "list_files", "args": {}}, "thoughtSignature": "abc"}]
    sent = {}
    llm = GemmaLLM(api_key="k", post=lambda u, p: sent.update(p=p) or {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
    llm.chat("m", "s", TOOL_SCHEMAS, [{"role": "user", "text": "x"},
             {"role": "assistant", "text": "", "tool_calls": [ToolCall("c", "list_files", {})], "raw": raw}])
    assert sent["p"]["contents"][1]["parts"] == raw


def test_gemma_adapter_requires_api_key():
    import os
    saved = {k: os.environ.pop(k, None) for k in ("GEMMA_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")}
    try:
        try:
            GemmaLLM()
            assert False, "should have raised"
        except RuntimeError as e:
            assert "GEMMA_API_KEY" in str(e)
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def test_ssl_context_keeps_verification_on():
    import ssl
    ctx = _ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)} tests passed.")
