"""Streamlit UI for the Guarded Agent.   Run:  streamlit run app.py"""

import streamlit as st

from agent import Agent
from guard import MODE_FLAG, Guard, User, build_source
from tools import Sandbox

st.set_page_config(page_title="Guarded Agent", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_agent():
    source = build_source()
    return Agent(Guard(source), Sandbox()), source


agent, source = get_agent()


def safe_advance(state, approval=None):
    """Run the agent; show LLM/API problems (bad key, rate limit) instead of crashing."""
    try:
        agent.advance(state, approval=approval)
        st.session_state.pop("error", None)
    except RuntimeError as e:
        st.session_state["error"] = str(e)

# ---------------- Sidebar: user + live flags ----------------
with st.sidebar:
    st.header("🛡️ Guarded Agent")
    user_id = st.text_input("User ID", "alice")
    role = st.selectbox("Role (sent to Flagsmith as a trait)", ["admin", "trial"])
    user = User(user_id, role)

    st.subheader("Live flags for this user")
    if source.is_mock:
        st.warning("OFFLINE MOCK MODE: set FLAGSMITH_ENVIRONMENT_KEY to use real Flagsmith.")
    if st.button("🔄 Refresh flags"):
        st.rerun()

    for name, (enabled, value) in agent.guard.snapshot(user).items():
        label = f"{'🟢' if enabled else '🔴'} `{name}`" + (f" = `{value}`" if value not in (None, "") else "")
        st.markdown(label)

    if source.is_mock:
        st.divider()
        st.caption("Mock controls (stand-in for the Flagsmith dashboard)")
        for name, (enabled, _) in list(source.state.items()):
            if name == MODE_FLAG:
                new = st.selectbox(name, ["block", "ask_human", "auto"],
                                   index=["block", "ask_human", "auto"].index(source.state[name][1]))
                source.set(name, value=new)
            elif source.state[name][1] is None:
                source.set(name, enabled=st.toggle(name, value=enabled, key=f"mock_{name}"))

    st.divider()
    if st.button("♻️ Reset sandbox & chat"):
        agent.sandbox.reset()
        agent.log.clear()
        st.session_state.pop("state", None)
        st.rerun()

# ---------------- Main: chat + sandbox + log ----------------
chat_col, side_col = st.columns([3, 2])
state = st.session_state.get("state")

with chat_col:
    st.subheader("Chat")
    if st.session_state.get("error"):
        st.error(st.session_state["error"])
    for role_, text in (state.transcript if state else []):
        if role_ == "tool":
            st.chat_message("assistant", avatar="🛡️").markdown(text)
        else:
            st.chat_message(role_).markdown(text)

    if state and state.awaiting:
        a = state.awaiting
        st.warning(f"**Approval needed:** `{a['name']}` with `{a['input']}`\n\n{a['reason']}")
        c1, c2 = st.columns(2)
        if c1.button("✅ Approve", use_container_width=True):
            with st.spinner("Running..."):
                safe_advance(state, approval=True)
            st.rerun()
        if c2.button("⛔ Deny", use_container_width=True):
            with st.spinner("Running..."):
                safe_advance(state, approval=False)
            st.rerun()

    prompt = st.chat_input("Give the agent a task, e.g. 'Delete the old tmp files and email me a report'")
    if prompt:
        state = agent.start(prompt, user)
        st.session_state.state = state
        with st.spinner("Thinking..."):
            safe_advance(state)
        st.rerun()

with side_col:
    st.subheader("Action log (audit)")
    if agent.log:
        st.dataframe(agent.log[::-1], use_container_width=True, hide_index=True)
    else:
        st.caption("No actions yet.")

    st.subheader("Sandbox")
    st.caption("Fake files and outbox, nothing real is touched.")
    st.code("\n".join(sorted(agent.sandbox.files)) or "(empty)")
    if agent.sandbox.outbox:
        st.caption("Outbox")
        st.json(agent.sandbox.outbox)
