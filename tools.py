"""Sandboxed tools for the Guarded Agent.

Everything here is FAKE: an in-memory "filesystem" and an in-memory "outbox".
No real file is deleted and no real email is sent, so demos are always safe.
"""

SEED_FILES = {
    "reports/q3_report.txt": "Q3 revenue up 12%. Churn down 2%. Top region: APAC.",
    "tmp/old_cache_2022.tmp": "stale cache data",
    "tmp/old_cache_2023.tmp": "stale cache data",
    "notes/todo.txt": "1. Finish hackathon demo\n2. Record video\n3. Submit",
}

# Tools that can cause real-world side effects. These get extra scrutiny
# from the guard (see guard.py and the `risky_action_mode` flag).
RISKY_TOOLS = {"send_email", "delete_file"}

TOOL_SCHEMAS = [
    {
        "name": "list_files",
        "description": "List all files in the workspace.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_file",
        "description": "Read the contents of a file in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "send_email",
        "description": "Send an email. RISKY: has real-world side effects.",
        "input_schema": {
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
    },
    {
        "name": "delete_file",
        "description": "Permanently delete a file. RISKY: cannot be undone.",
        "input_schema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
]

TOOL_NAMES = [t["name"] for t in TOOL_SCHEMAS]


class Sandbox:
    def __init__(self):
        self.reset()

    def reset(self):
        self.files = dict(SEED_FILES)
        self.outbox = []

    def execute(self, name, args):
        if name not in TOOL_NAMES:
            return f"Unknown tool: {name}"
        return getattr(self, f"_{name}")(**args)

    def _list_files(self):
        return "\n".join(sorted(self.files)) or "(no files)"

    def _read_file(self, path):
        return self.files.get(path, f"File not found: {path}")

    def _send_email(self, to, subject, body):
        self.outbox.append({"to": to, "subject": subject, "body": body})
        return f"Email queued to {to} with subject '{subject}' (sandbox, not really sent)."

    def _delete_file(self, path):
        if path not in self.files:
            return f"File not found: {path}"
        del self.files[path]
        return f"Deleted {path} (sandbox)."
