from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

# ── Basic single-turn API call ──────────────────────────────────────────────
# OpenAI equivalent: client.responses.create(model=..., input=..., instructions=...)
# Anthropic uses:    client.messages.create(model=..., messages=[...], system=...)
#
# Key differences:
#   • "system" is a top-level param in Anthropic, not part of the messages array
#   • "max_tokens" is REQUIRED in Anthropic (no default)
#   • response.content returns the content list directly — Anthropic SDK is modular
# ───────────────────────────────────────────────────────────────────────────

response = client.messages.create(
    model="claude-haiku-4-5-20251001",   # cheapest Claude model — ideal for training
    max_tokens=200,
    temperature=0.5,                        # 0 = deterministic, 1 = creative/varied
    system="You are a helpful assistant, and you will provide a concise and factual response.",
    messages=[
        {"role": "user", "content": "Tell me a short story in 100 words."}
    ]
)

# ── RAW RESPONSE — shown here once so you understand the full object structure
# This is the complete Message object returned by the API:
#   id, model, role, stop_reason, usage (input/output tokens), content list
#print("=== RAW RESPONSE OBJECT ===")
#print(response)

# ── response.content — the content blocks list (what you'll use in all code)
# Each block has a .type ("text", "tool_use", "thinking") and .text for text blocks
print("\n=== response.content ===")
print(response.content[0].text)


# ── Uncomment each block to explore further ────────────────────────────────

# # Simple arithmetic — Claude handles this in its head (no code interpreter needed)
# response = client.messages.create(
#     model="claude-haiku-4-5-20251001",
#     max_tokens=200,
#     system="You are a helpful assistant, provide a concise and factual response.",
#     messages=[{"role": "user", "content": "76353 * 23567"}]
# )
# print("Math result:", response.content[0].text)


# # Knowledge cutoff awareness
# response = client.messages.create(
#     model="claude-haiku-4-5-20251001",
#     max_tokens=200,
#     system="Be concise and factual.",
#     messages=[{"role": "user", "content": "What is your training cutoff date?"}]
# )
# print("Cutoff:", response.content[0].text)


# # Current events — Claude will say it doesn't know without web search
# response = client.messages.create(
#     model="claude-haiku-4-5-20251001",
#     max_tokens=200,
#     system="Be concise and factual.",
#     messages=[{"role": "user", "content": "Which country won the Men's T20 World Cup 2026?"}]
# )
# print("World Cup:", response.content[0].text)
