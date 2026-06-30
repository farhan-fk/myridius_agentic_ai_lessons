from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# ── Claude Extended Thinking ────────────────────────────────────────────────
# OpenAI equivalent: reasoning={"effort": "medium"} on gpt-5-nano
# Claude equivalent: thinking={"type": "enabled", "budget_tokens": N}
#
# HOW IT WORKS:
#   - Claude is given a token budget to "think silently" before answering
#   - The thinking process is returned as a separate "thinking" content block
#   - You can read it to understand Claude's internal reasoning chain
#   - budget_tokens controls how deeply Claude thinks (more = slower + smarter)
#
# MODEL REQUIREMENT:
#   Extended thinking requires claude-sonnet-4-6 or higher.
#   claude-haiku-4-5 does NOT support extended thinking.
#
# WHEN TO USE:
#   - Multi-step logic puzzles
#   - Complex planning or strategy tasks
#   - Problems where showing reasoning matters
# ───────────────────────────────────────────────────────────────────────────

client = Anthropic()

print("=" * 80)
print("CASE: Logic Puzzle — Houses and Pets")
print("Model: claude-sonnet-4-6  (Extended Thinking enabled)")
print("=" * 80 + "\n")

prompt = """
Alice, Bob, and Carol each live in a different house on the same street: red, green, and blue.
The person who lives in the red house owns a cat.
Bob does not live in the green house.
Alice owns a Dog.
The green house is to the immediate left of the red house.
Carol does not own a cat.
Alice lives to the immediate left of Carol.
The dog owner's house has no neighbour on the left.
Who lives in each house, and what pet do they own?

After giving the final answer, EXPLAIN YOUR REASONING step-by-step.
Show your logical deduction process clearly.
Separate your explanation under a heading: "Reasoning Process".
"""

response = client.messages.create(
    model="claude-sonnet-4-6",         # Sonnet required for extended thinking
    max_tokens=8000,
    thinking={
        "type": "enabled",
        "budget_tokens": 5000          # Claude can use up to 5000 tokens to think
    },
    messages=[
        {"role": "user", "content": prompt}
    ]
)

# Response contains two types of content blocks:
#   1. thinking — Claude's internal scratchpad (visible to you, not shown to end users)
#   2. text     — the final answer Claude produces after thinking

for block in response.content:
    if block.type == "thinking":
        print("Claude's Internal Thinking (Extended Thinking Block):")
        print("-" * 50)
        # Show a preview — full thinking can be very long
        preview = block.thinking[:600] + "..." if len(block.thinking) > 600 else block.thinking
        print(preview)
        print("-" * 50)
        print(f"(Total thinking tokens used: ~{len(block.thinking.split())} words)\n")

    elif block.type == "text":
        print("Final Answer:")
        print(block.text)
