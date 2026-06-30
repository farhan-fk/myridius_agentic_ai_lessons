from anthropic import Anthropic
import requests
import os
from dotenv import load_dotenv

load_dotenv()

# ── GitHub Repository Audit — Two-Step Claude Workflow ────────────────────
# This exercise extends mcp_eight.py by adding a second Claude call that
# turns raw repo data into an actionable engineering manager report.
#
# Two tools are defined:
#   list_github_repos  → paginated repo list with health signals
#   get_repo_details   → README existence + open issue count for one repo
#
# AGENTIC LOOP REMINDER:
#   Claude decides WHICH tool to call and WHEN.
#   Your code just executes the function and hands back the result.
# ───────────────────────────────────────────────────────────────────────────

GITHUB_PAT = os.getenv("GITHUB_PAT")
client = Anthropic()

headers = {
    "Authorization": f"Bearer {GITHUB_PAT}",
    "Accept": "application/vnd.github.v3+json"
}

# ── Tool definitions ───────────────────────────────────────────────────────
tools = [
    {
        "name": "list_github_repos",
        "description": "List public repositories for a GitHub user including language, stars, and last push date.",
        "input_schema": {
            "type": "object",
            "properties": {
                "username": {"type": "string", "description": "GitHub username."}
            },
            "required": ["username"]
        }
    },
    {
        "name": "get_repo_details",
        "description": "Get details for a specific repo: does it have a README, how many open issues, last commit date.",
        "input_schema": {
            "type": "object",
            "properties": {
                "username": {"type": "string", "description": "GitHub username."},
                "repo_name": {"type": "string", "description": "Repository name."}
            },
            "required": ["username", "repo_name"]
        }
    }
]

# ── Tool implementations ───────────────────────────────────────────────────
def list_github_repos(username: str) -> str:
    resp = requests.get(
        f"https://api.github.com/users/{username}/repos",
        headers=headers,
        params={"sort": "pushed", "per_page": 10}
    )
    repos = resp.json()

    if isinstance(repos, dict) and "message" in repos:
        return f"GitHub API error: {repos['message']}"

    lines = []
    for r in repos:
        lang = r.get("language") or "Unknown"
        pushed = r.get("pushed_at", "Unknown")[:10]
        issues = r.get("open_issues_count", 0)
        lines.append(
            f"- {r['name']} [{lang}] | Last push: {pushed} | Open issues: {issues}"
        )
    return "\n".join(lines) if lines else "No repos found."


def get_repo_details(username: str, repo_name: str) -> str:
    repo_resp = requests.get(
        f"https://api.github.com/repos/{username}/{repo_name}",
        headers=headers
    )
    repo = repo_resp.json()

    readme_resp = requests.get(
        f"https://api.github.com/repos/{username}/{repo_name}/readme",
        headers=headers
    )
    has_readme = readme_resp.status_code == 200

    return (
        f"Repo: {repo_name}\n"
        f"  Has README: {'Yes' if has_readme else 'No'}\n"
        f"  Open issues: {repo.get('open_issues_count', 0)}\n"
        f"  Language: {repo.get('language', 'Unknown')}\n"
        f"  Last push: {repo.get('pushed_at', 'Unknown')[:10]}"
    )


# ── Tool dispatcher ────────────────────────────────────────────────────────
def run_tool(name: str, tool_input: dict) -> str:
    if name == "list_github_repos":
        return list_github_repos(**tool_input)
    elif name == "get_repo_details":
        return get_repo_details(**tool_input)
    return f"Unknown tool: {name}"


# ── Step 1: Agentic scan via Claude + GitHub tools ────────────────────────
print("=" * 60)
print("STEP 1: Scanning Farhan's repositories")
print("=" * 60)

messages = [
    {
        "role": "user",
        "content": (
            "List repositories for 'farhan-fk'. "
            "For each repo check: Does it have a README? Last commit date? "
            "Number of open issues? Primary programming language? "
            "Format as a structured list."
        )
    }
]

while True:
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1200,
        tools=tools,
        messages=messages
    )

    if response.stop_reason == "end_turn":
        repo_info = ""
        for block in response.content:
            if hasattr(block, "text"):
                repo_info = block.text  # .text needed — injected into next prompt string
                print("\nRepository Scan Results:")
                print(repo_info)
        break

    if response.stop_reason == "tool_use":
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  > Calling: {block.name}({block.input})")
                result = run_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })
        messages.append({"role": "user", "content": tool_results})

# ── Step 2: Claude generates the manager report (no tools needed) ─────────
print("\n" + "=" * 60)
print("STEP 2: Generating improvement recommendations")
print("=" * 60)

recommendations = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=1000,
    system="Be concise, actionable, and prioritise by business impact.",
    messages=[
        {
            "role": "user",
            "content": f"""Based on this repository scan of Farhan's GitHub:

{repo_info}

Generate an actionable report for the engineering manager:

1. **Critical Issues** — Repos that need immediate attention (no README, old commits, many issues)
2. **Documentation Gaps** — Which repos need better documentation
3. **Maintenance Priority** — Ranking of repos by urgency (1–10)
4. **Quick Wins** — Easy improvements we can do this week
5. **Action Items** — Specific tasks with owners

Format as a professional email."""
        }
    ]
)

print("\nManager Report:")
print(recommendations.content)
