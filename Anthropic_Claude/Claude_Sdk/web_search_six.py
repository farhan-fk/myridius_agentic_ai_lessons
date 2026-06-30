from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# ── Web Search with Claude's built-in web_search tool ──────────────────────
# Claude has a server-side web_search tool — Claude searches, reads results,
# and reasons over them automatically within a single request. No external
# search provider (e.g. Tavily) is needed.
# ───────────────────────────────────────────────────────────────────────────

claude = Anthropic()

topic = "Find the latest news about Black holes and summarize it in simple terms."

# ── Step 1: Claude searches the web and explains ──────────────────────────
print("Searching the web...")
search_response = claude.messages.create(
    model="claude-haiku-4-5",
    max_tokens=2048,
    system="Provide a clear, simple explanation suitable for high school students.",
    messages=[{"role": "user", "content": topic}],
    tools=[{"type": "web_search_20260209", "name": "web_search", "max_uses": 3, "allowed_callers": ["direct"]}],
)

explanation = "\n".join(block.text for block in search_response.content if block.type == "text")

print("Explanation:")
print(explanation)

# ── Step 2: Claude generates practice questions ───────────────────────────
quiz_response = claude.messages.create(
    model="claude-haiku-4-5",
    max_tokens=1024,
    system="Create educational questions that test understanding of the explanation provided.",
    messages=[
        {
            "role": "user",
            "content": f"""Based on this explanation, create 3 practice questions with answers:

{explanation}

Generate:
1. One easy multiple-choice question
2. One medium fill-in-the-blank question
3. One challenging short-answer question

Include the correct answers at the end."""
        }
    ]
)

print("\nPractice Questions:")
print(quiz_response.content[0].text)

print("\n" + "=" * 60)
print("COMPLETE: Web Search (Claude built-in) → Explanation → Quiz")
print("=" * 60)
