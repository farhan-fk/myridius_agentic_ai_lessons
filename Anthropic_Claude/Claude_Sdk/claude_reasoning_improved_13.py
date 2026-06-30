from anthropic import Anthropic
from tavily import TavilyClient
import os
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

# ── Extended Thinking + Real-Time Web Search ───────────────────────────────
# This file combines:
#   • Tavily  → live web search for current healthcare analytics trends
#   • Claude Extended Thinking → deep reasoning over that data
#
# OpenAI equivalent: reasoning={"effort":"medium"} + tools=[{"type":"web_search_preview"}]
# Claude approach:   explicit two-step (Tavily search → Claude thinks deeply)
#
# WHY THIS IS POWERFUL:
#   Extended thinking means Claude doesn't just summarise the search results —
#   it reasons step-by-step over them before producing its answer.
#   You can see exactly how it weighs each piece of evidence.
#
# MODEL: claude-sonnet-4-6 (required for extended thinking)
# ───────────────────────────────────────────────────────────────────────────

claude = Anthropic()
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

today = datetime.now().date()
today_str = today.strftime("%Y-%m-%d")
client_deadline = (datetime.now() + timedelta(hours=36)).strftime("%Y-%m-%d %H:00")

# ── Step 1: Tavily fetches current industry intelligence ──────────────────
print("Searching for current healthcare analytics trends...")

queries = [
    "healthcare claims denial management AI automation best practices 2025",
    "revenue cycle management AI machine learning healthcare 2025",
    "insurance claims processing efficiency benchmarks analytics 2025"
]

all_results = []
for q in queries:
    results = tavily.search(query=q, max_results=2)
    all_results.extend(results["results"])
    print(f"  Found {len(results['results'])} results for: {q}")

sources_text = "\n\n".join([
    f"[Source {i+1}] {r['url']}\n{r['content']}"
    for i, r in enumerate(all_results)
])

print(f"\nTotal sources gathered: {len(all_results)}\n")

# ── Step 2: Claude Extended Thinking analyses the situation ───────────────
prompt = f"""
You are a senior data analytics consultant at EXL Services.

**Current Date:** {today_str}
**Report Deadline:** {client_deadline} (36 hours from now)

**Engagement Details:**
- Client: Mid-size US health insurance company (2M+ members)
- Problem: Claims denial rate is 18% (industry benchmark: 5–8%)
- Goal: Identify root causes and recommend an AI-powered improvement roadmap
- Estimated Revenue Impact: $15M annually if denial rate is brought to benchmark

**Latest Web Intelligence (from live search):**
{sources_text}

Tasks:
1. Identify the top root causes of high claims denial rates based on current industry data
2. Propose 2–3 AI/analytics-driven strategies to reduce the denial rate
3. Estimate the ROI and implementation timeline for each strategy
4. Recommend the best approach with justification

After your final answer, show your step-by-step analysis under the heading: "Reasoning Process".
"""

print("=" * 70)
print("CLAIMS DENIAL ANALYSIS — Claude Extended Thinking")
print("=" * 70)

response = claude.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=10000,
    thinking={
        "type": "enabled",
        "budget_tokens": 6000
    },
    messages=[
        {"role": "user", "content": prompt}
    ]
)

# Print thinking preview and full answer
for block in response.content:
    if block.type == "thinking":
        print("\nClaude's Extended Thinking (Internal Reasoning):")
        print("-" * 50)
        preview = block.thinking[:800] + "\n...(truncated)" if len(block.thinking) > 800 else block.thinking
        print(preview)
        print("-" * 50)

    elif block.type == "text":
        print(f"\nDate: {today_str}")
        print(f"Report Deadline: {client_deadline}\n")
        print(block.text)

# ── Save full analysis to file ─────────────────────────────────────────────
output_file = f"myridius_claims_analysis_{today_str.replace('-', '')}.txt"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(f"EXL Services — Claims Denial Analysis — Claude Extended Thinking\n")
    f.write(f"Date: {today_str} | Deadline: {client_deadline}\n")
    f.write("=" * 70 + "\n\n")
    for block in response.content:
        if block.type == "thinking":
            f.write("=== INTERNAL REASONING ===\n")
            f.write(block.thinking + "\n\n")
        elif block.type == "text":
            f.write("=== FINAL RECOMMENDATION ===\n")
            f.write(block.text + "\n")

print(f"\nFull analysis saved to: {output_file}")
