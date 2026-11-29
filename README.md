# Guarded Agent 🛡️

An AI agent (powered by **Gemma 4 through its hosted API**) whose permissions are controlled **live by Flagsmith feature flags**.
Flip a flag in the dashboard and the agent's behavior changes on its very next action, with no redeploy.

Built for the Flagsmith hackathon track: **AI Agents and Feature Flags**.

## How it works

Every tool call the LLM makes goes through `Guard.check()` (guard.py), which reads Flagsmith and returns:

- `allow`: run the tool
- `block`: refuse, and tell the LLM why
- `ask_human`: pause until a person clicks Approve or Deny

Design rule: **fail closed.** A missing or unreachable flag means "no".

All tools are fake and sandboxed (in-memory files and outbox), so nothing real is ever deleted or sent.

## Setup

1. `pip3 install -r requirements-local.txt`
2. Put your keys in a file named `.env` inside this folder (loaded automatically):
   ```bash
   cp .env.example .env     # then open .env in any editor and paste your real keys
   ```
   (On a Mac, dot-files are hidden in Finder; press Cmd+Shift+. to show them.)
3. In Flagsmith, create a project + environment and these **8 features**:

| Feature name | Type | Value | Notes |
|---|---|---|---|
| `agent_enabled` | Boolean | n/a | Master kill switch. Start ON. |
| `tool_list_files` | Boolean | n/a | Start ON |
| `tool_read_file` | Boolean | n/a | Start ON |
| `tool_send_email` | Boolean | n/a | Start ON |
| `tool_delete_file` | Boolean | n/a | Start ON |
| `risky_action_mode` | Remote config | `ask_human` | One of `block`, `ask_human`, `auto`. Keep the feature enabled. |
| `max_actions_per_run` | Remote config | `5` | Keep the feature enabled. |
| `model_name` | Remote config | `gemma-4-26b-a4b-it` | Or `gemma-4-31b-it`. Change it live to swap models. Keep the feature enabled. |

4. **Segments (for extra credit):** create a segment `trial-users` with rule `role` equals `trial`.
   On `tool_send_email` and `tool_delete_file`, add a segment override that turns them OFF for that segment.
   The app sends each user's role to Flagsmith as the trait `role`.

## Run locally

```bash
python3 test_engine.py && python3 test_web.py     # offline tests, no keys needed
python3 cli.py "Delete the old files in tmp/ and email a report to me@example.com" --role admin   # terminal
uvicorn main:app --reload                          # web version: open http://127.0.0.1:8000
streamlit run streamlit_app.py                     # alternative local UI (cannot be deployed to Vercel)
```

With no `FLAGSMITH_ENVIRONMENT_KEY` set, the app falls back to **offline mock flags** so you can rehearse.
Use real Flagsmith for the actual demo and submission.

## Deploy to Vercel

Vercel runs short serverless functions, so it cannot host the Streamlit version. The web version (`main.py` +
`public/index.html`) is built for it. It keeps no server-side memory: each response carries a **signed state token**
that the browser sends back to continue (for example after you click Approve). The signature stops anyone editing it.

**Option A: GitHub + Vercel dashboard (no extra installs)**

1. Create an empty repo on github.com, then in this folder:
   ```bash
   git init && git add . && git commit -m "Guarded Agent"
   git branch -M main
   git remote add origin https://github.com/YOUR-USER/YOUR-REPO.git
   git push -u origin main
   ```
   `.gitignore` keeps your `.env` (your keys) out of the repo. Check that `.env` is not listed on GitHub.
2. On vercel.com: **Add New → Project**, import the repo. Leave build settings as detected (FastAPI / Python).
3. Before deploying, open **Environment Variables** and add (for Production):

   | Name | Value |
   |---|---|
   | `GEMMA_API_KEY` | your Gemma key |
   | `FLAGSMITH_ENVIRONMENT_KEY` | your Flagsmith server-side key |
   | `STATE_SECRET` | a random string: `python3 -c "import secrets; print(secrets.token_hex(32))"` |

4. Click **Deploy**.

**Option B: Vercel CLI**

```bash
npm install -g vercel
vercel login
vercel                    # first deploy; accept the defaults
vercel env add GEMMA_API_KEY production
vercel env add FLAGSMITH_ENVIRONMENT_KEY production
vercel env add STATE_SECRET production
vercel --prod             # redeploy so the variables take effect
```

**Check it worked:** open `https://YOUR-APP.vercel.app/api/health`. You want:
`"flag_source": "flagsmith"` and `"state_signing_secret_set": true`.

**Troubleshooting**

| Symptom | Cause / fix |
|---|---|
| `flag_source` is `offline-mock` | `FLAGSMITH_ENVIRONMENT_KEY` is missing for that environment. Add it, then redeploy (variable changes only apply to new deployments). |
| `state_signing_secret_set` is `false` | Add `STATE_SECRET`, then redeploy. |
| Agent blocks everything | The 8 features are not created in Flagsmith yet (missing flag = "no"). |
| Error banner mentions 401/403 | Gemma key invalid or not allowed for that model. |
| Page not found at `/` | `public/index.html` is missing from the repo. |
| Approve button says "Invalid state token" | `STATE_SECRET` changed between the run and the click, or the page was open across a redeploy. Run the task again. |

Each task in the web version starts from a fresh sandbox, so the demo is repeatable. The action log lives in the
page (and Flagsmith has its own audit log). Nothing is stored on the server.

## Demo script

1. Ask: "Clean up old files in tmp/ and email the report." Approve the prompts. Both actions run.
2. In the Flagsmith dashboard, turn **off** `tool_delete_file`. Ask again: blocked, and the agent explains why.
3. Set `risky_action_mode` to `ask_human`: the approval prompt appears.
4. Switch the user to role `trial`: risky tools are blocked by the segment.
5. Turn **off** `agent_enabled`: the agent stops immediately.
6. Show Flagsmith's audit log next to the app's action log.

## Files

| File | Purpose |
|---|---|
| `main.py` | FastAPI app (what Vercel runs) |
| `public/index.html` | The web page |
| `webcore.py` | Stateless run logic and signed state token |
| `guard.py` | Flagsmith checks and the allow/block/ask decision |
| `agent.py` | Tool-use loop with pause-for-approval and a step limit |
| `llm.py` | Gemma 4 API client (plain REST, no SDK needed) |
| `tools.py` | Sandboxed fake tools |
| `env.py` | Loads the `.env` file automatically |
| `streamlit_app.py` | Local-only Streamlit UI |
| `cli.py` | Terminal runner |
| `test_engine.py`, `test_web.py` | Offline tests |

## Notes

- A hard step limit (`MAX_STEPS` in `agent.py`) stops the agent if the model keeps retrying a blocked tool.
- Rate limited (HTTP 429)? The client retries a couple of times, then shows a clear error.
- If the 26B model picks wrong tools, switch the `model_name` flag to `gemma-4-31b-it`.
- `CERTIFICATE_VERIFY_FAILED` on a Mac? Run `pip3 install --upgrade certifi` (or `Install Certificates.command`).
- Free Flagsmith plans have request limits. The page loads flags only on load, on role/user change, after each
  run, and when you click "Refresh flags" (it does not poll).

## Honest status

- Tested offline: the guard, agent loop, step limit, Gemma request format (16 tests), and the web core including
  pause/resume across separate requests, flag changes between requests, and tampered-token rejection (10 tests).
  The page's JavaScript passes a syntax check and a smoke test with a stubbed browser.
- Not run in the environment this was built in (no network, FastAPI not installed): the FastAPI app itself, a real
  Vercel build, the live Flagsmith SDK, and real Gemma responses. Expect to fix small issues on the first deploy;
  send me any build log or error message.
