from anthropic import Anthropic
import requests
import os
from dotenv import load_dotenv

load_dotenv()

# ── GitHub Integration via Claude Tool Use ─────────────────────────────────
# OpenAI approach: built-in {"type": "mcp"} remote MCP server via API
# Claude approach: define GitHub REST API calls as custom tools, then let
#                  Claude decide when to call them — same agentic behaviour,
#                  different plumbing.
#
# HOW CLAUDE TOOL USE WORKS:
#   1. You define tools with a JSON schema (name, description, input_schema)
#   2. Claude returns a "tool_use" block when it wants to call a tool
#   3. Your code executes the real function and returns the result
#   4. Claude reads the result and continues reasoning
#   5. Repeat until Claude returns stop_reason = "end_turn"
#
# This explicit agentic loop is the standard pattern for ALL Claude tool use.
# ───────────────────────────────────────────────────────────────────────────

GITHUB_PAT = os.getenv("GITHUB_PAT")

client = Anthropic()

# ── Tool definitions ───────────────────────────────────────────────────────
tools = [
    {
        "name": "list_github_repos",
        "description": (
            "List public repositories for a GitHub user. "
            "Returns repo name, description, primary language, and star count."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": "The GitHub username to look up."
                }
            },
            "required": ["username"]
        }
    }
]

# ── Tool implementation ────────────────────────────────────────────────────
def list_github_repos(username: str) -> str:
    headers = {
        "Authorization": f"Bearer {GITHUB_PAT}",
        "Accept": "application/vnd.github.v3+json"
    }
    resp = requests.get(
        f"https://api.github.com/users/{username}/repos",
        headers=headers,
        params={"sort": "updated", "per_page": 10}
    )
    repos = resp.json()

    if isinstance(repos, dict) and "message" in repos:
        return f"GitHub API error: {repos['message']}"

    lines = []
    for r in repos:
        desc = r.get("description") or "No description"
        lang = r.get("language") or "Unknown"
        stars = r.get("stargazers_count", 0)
        lines.append(f"- {r['name']} [{lang}] ⭐{stars}: {desc}")

    return "\n".join(lines) if lines else "No public repositories found."

# ── Agentic loop ───────────────────────────────────────────────────────────
messages = [
    {
        "role": "user",
        "content": "List public repositories for the user 'farhan-fk' with their descriptions. Output as a short plain-text list."
    }
]

while True:
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1000,
        tools=tools,
        messages=messages
    )

    if response.stop_reason == "end_turn":
        for block in response.content:
            if hasattr(block, "text"):
                print(block.text)
        break

    if response.stop_reason == "tool_use":
        # Append Claude's response (including tool_use blocks) to history
        messages.append({"role": "assistant", "content": response.content})

        # Execute each tool Claude requested
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"Claude is calling tool: {block.name}({block.input})")

                if block.name == "list_github_repos":
                    result = list_github_repos(**block.input)
                else:
                    result = f"Unknown tool: {block.name}"

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        # Return tool results back to Claude
        messages.append({"role": "user", "content": tool_results})
