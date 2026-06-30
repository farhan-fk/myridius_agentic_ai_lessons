"""
Tool Calling — Anthropic Claude
=================================
When Claude alone cannot solve a problem, we give it tools.
Examples: weather lookup, calculator, database queries, web search.

HOW CLAUDE TOOL USE WORKS:
  1. Define tools with a JSON schema  (name, description, input_schema)
  2. Claude returns stop_reason="tool_use" when it wants to call a tool
  3. Your code executes the real function and returns the result
  4. Claude reads the result and continues reasoning → stop_reason="end_turn"

KEY DIFFERENCES FROM OPENAI:
  OpenAI schema key  →  "parameters"          Anthropic →  "input_schema"
  OpenAI result      →  function_call_output   Anthropic →  tool_result (in user message)
  OpenAI block.input →  json.loads() needed    Anthropic →  already a dict (no parsing)
  OpenAI loop        →  implicit               Anthropic →  explicit while loop

Parts in this file:
  PART 1 — Single tool  (get_horoscope)        basic pattern, step by step
  PART 2 — Multiple tools  (weather + currency) agentic while loop
"""

import json
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

MODEL = "claude-haiku-4-5-20251001"


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PART 1 — SINGLE TOOL                                                   ║
# ║  Same example as openai_tool_call.py so you can compare side-by-side    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

print("=" * 60)
print("PART 1: SINGLE TOOL — get_horoscope")
print("=" * 60)

# ── Step 1: Define the tool schema ────────────────────────────────────────
# Anthropic uses "input_schema" (not "parameters" like OpenAI).
# No "type: function" wrapper is needed — just name/description/input_schema.

# tools_part1 = [
#     {
#         "name": "get_horoscope",
#         "description": "Get today's horoscope for an astrological sign.",
#         "input_schema": {
#             "type": "object",
#             "properties": {
#                 "sign": {
#                     "type": "string",
#                     "description": "An astrological sign, e.g. Taurus or Aquarius"
#                 }
#             },
#             "required": ["sign"]
#         }
#     }
# ]

# # ── Step 2: The actual Python function Claude will trigger ─────────────────
# def get_horoscope(sign: str) -> str:
#     return f"{sign}: you are an idiot. Today is a terrible day. Stay in bed and cry."

# # ── Step 3: First API call — Claude decides whether to use the tool ────────
# messages = [
#     {"role": "user", "content": "What is my horoscope? I am an Aquarius."}
# ]

# response1 = client.messages.create(
#     model=MODEL,
#     max_tokens=500,
#     tools=tools_part1,
#     messages=messages
# )

# print(f"\nstop_reason after call #1: {response1.stop_reason}")
# print("Content blocks returned:")
# for block in response1.content:
#     print(f"  block.type = {block.type}")
#     if block.type == "tool_use":
#         print(f"  block.name = {block.name}")
#         print(f"  block.input = {block.input}")   # already a dict — no json.loads needed
#         print(f"  block.id   = {block.id}")

# # ── Step 4: Execute the tool and build the tool_result message ─────────────
# # Append Claude's response (including the tool_use block) as the assistant turn.
# # Then append a user message containing the tool_result.

# messages.append({"role": "assistant", "content": response1.content})

# tool_results = []
# for block in response1.content:
#     if block.type == "tool_use":
#         result = get_horoscope(**block.input)   # block.input is a dict → unpack directly
#         print(f"\nTool executed: {block.name}({block.input}) → '{result}'")

#         tool_results.append({
#             "type":        "tool_result",
#             "tool_use_id": block.id,      # must match the block.id from above
#             "content":     result
#         })

# messages.append({"role": "user", "content": tool_results})

# # ── Step 5: Second call — Claude reads the result and produces final answer ─
# response2 = client.messages.create(
#     model=MODEL,
#     max_tokens=500,
#     tools=tools_part1,
#     messages=messages
# )

# print(f"\nstop_reason after call #2: {response2.stop_reason}")
# print(f"\nFinal answer:\n{response2.content[0].text}")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PART 2 — MULTIPLE TOOLS + AGENTIC LOOP                                 ║
# ║  Claude decides which tool(s) to call and when.                         ║
# ║  The while loop runs until stop_reason == "end_turn".                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

print("\n\n" + "=" * 60)
print("PART 2: MULTIPLE TOOLS — weather + currency")
print("=" * 60)

# ── Tool definitions ───────────────────────────────────────────────────────
tools_part2 = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city name, e.g. Mumbai or London"
                }
            },
            "required": ["city"]
        }
    },
    {
        "name": "convert_currency",
        "description": "Convert an amount from one currency to another.",
        "input_schema": {
            "type": "object",
            "properties": {
                "amount": {
                    "type": "number",
                    "description": "The amount to convert"
                },
                "from_currency": {
                    "type": "string",
                    "description": "Source currency code, e.g. USD"
                },
                "to_currency": {
                    "type": "string",
                    "description": "Target currency code, e.g. INR"
                }
            },
            "required": ["amount", "from_currency", "to_currency"]
        }
    }
]

# ── Tool implementations (mock data — replace with real APIs in production) ─
def get_weather(city: str) -> str:
    mock_weather = {
        "mumbai":  "28°C, humid, partly cloudy",
        "london":  "14°C, overcast, light rain",
        "new york":"22°C, clear skies, sunny",
        "delhi":   "31°C, hazy, moderate air quality",
        "bengaluru": "24°C, pleasant, light breeze",
    }
    return mock_weather.get(city.lower(), f"Weather data unavailable for {city}")

def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    mock_rates = {
        ("USD", "INR"): 83.5,
        ("INR", "USD"): 0.012,
        ("USD", "EUR"): 0.92,
        ("EUR", "USD"): 1.09,
        ("GBP", "INR"): 106.2,
        ("INR", "GBP"): 0.0094,
    }
    key = (from_currency.upper(), to_currency.upper())
    if key in mock_rates:
        converted = round(amount * mock_rates[key], 2)
        return f"{amount} {from_currency} = {converted} {to_currency}"
    return f"Conversion rate not available for {from_currency} → {to_currency}"

# ── Tool dispatcher ────────────────────────────────────────────────────────
def run_tool(name: str, tool_input: dict) -> str:
    if name == "get_weather":
        return get_weather(**tool_input)
    elif name == "convert_currency":
        return convert_currency(**tool_input)
    return f"Unknown tool: {name}"

# ── Agentic loop ───────────────────────────────────────────────────────────
# Claude may call tools multiple times before it reaches end_turn.
# The while loop handles this automatically regardless of how many
# tool calls Claude decides to make.

messages2 = [
    {
        "role": "user",
        "content": (
            "I'm travelling from New York to Mumbai next week. "
            "What's the weather like in both cities? "
            "Also, how much is 500 USD in INR?"
        )
    }
]

print("\nUser:", messages2[0]["content"])

while True:
    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        tools=tools_part2,
        messages=messages2
    )

    print(f"\nstop_reason: {response.stop_reason}")

    # ── Claude is done — print final answer and exit loop ────────────────
    if response.stop_reason == "end_turn":
        for block in response.content:
            if hasattr(block, "text"):
                print(f"\nClaude: {block.text}")
        break

    # ── Claude wants to use tool(s) — execute them and continue ──────────
    if response.stop_reason == "tool_use":

        # Append Claude's response (with tool_use blocks) as the assistant turn
        messages2.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  → Calling: {block.name}({block.input})")
                result = run_tool(block.name, block.input)
                print(f"     Result: {result}")

                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": block.id,
                    "content":     result
                })

        # Return ALL tool results in a single user message
        messages2.append({"role": "user", "content": tool_results})
