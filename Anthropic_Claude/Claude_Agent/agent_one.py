# ------------------------------------------------------------
#  Tool Calling Fundamentals — Anthropic Claude
#
#  WITHOUT tools: Claude answers from training data (may be wrong/stale)
#  WITH tools:    Claude signals tool_use → Python runs it → Claude answers
#
#  This file shows the full cycle for a single tool, step by step.
# ------------------------------------------------------------

from anthropic import Anthropic
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

MODEL = "claude-haiku-4-5-20251001"


# ------------------------------------------------------------
#  FIRST CALL — NO TOOLS
#  Claude has no tool available, so it guesses the time.
#  This demonstrates WHY tools are needed for real-time data.
# ------------------------------------------------------------

print("\n" + "="*55)
print("FIRST CALL (NO TOOLS)")
print("="*55)

response_no_tools = client.messages.create(
    model=MODEL,
    max_tokens=200,
    messages=[{"role": "user", "content": "What is the current time in Delhi, India?"}]
)

print("Claude without tools:", response_no_tools.content[0].text)


# ------------------------------------------------------------
#  DEFINE THE TOOL
#
#  Anthropic schema uses "input_schema" (not "parameters")
#  No "type: function" wrapper needed — just name/description/input_schema
# ------------------------------------------------------------

def get_current_time() -> str:
    """Returns the real current time. Claude CANNOT run this — it can only REQUEST it."""
    return datetime.now().strftime("%H:%M:%S")

time_tool = {
    "name": "get_current_time",
    "description": "Get the current local time in HH:MM:SS format.",
    "input_schema": {
        "type": "object",
        "properties": {},
        "required": []
    }
}


# ------------------------------------------------------------
#  SECOND CALL — WITH TOOL
#  Claude can now see the tool. It returns stop_reason="tool_use"
#  and a tool_use block instead of answering directly.
# ------------------------------------------------------------

print("\n" + "="*55)
print("CALL WITH TOOL — Claude requests the function")
print("="*55)

messages = [{"role": "user", "content": "What is the current time in Delhi, India?"}]

response1 = client.messages.create(
    model=MODEL,
    max_tokens=500,
    tools=[time_tool],
    messages=messages
)

print(f"stop_reason: {response1.stop_reason}")
print("\nContent blocks returned by Claude:")
for block in response1.content:
    print(f"  block.type  = {block.type}")
    if block.type == "tool_use":
        print(f"  block.name  = {block.name}")
        print(f"  block.input = {block.input}")   # already a dict — no json.loads needed
        print(f"  block.id    = {block.id}")


# ------------------------------------------------------------
#  EXECUTE THE TOOL
#  Claude requested it — Python runs it and returns the result.
#  The result is sent back as a "tool_result" inside a user message.
# ------------------------------------------------------------

print("\n" + "="*55)
print("EXECUTING TOOL + PREPARING RESULT")
print("="*55)

# Append Claude's response (including tool_use block) as the assistant turn
messages.append({"role": "assistant", "content": response1.content})

tool_results = []
for block in response1.content:
    if block.type == "tool_use":
        real_result = get_current_time()   # Python executes the real function
        print(f"Python ran: {block.name}() → '{real_result}'")

        tool_results.append({
            "type":        "tool_result",
            "tool_use_id": block.id,       # must match the block.id from above
            "content":     real_result
        })

# Return tool results in a user message
messages.append({"role": "user", "content": tool_results})


# ------------------------------------------------------------
#  FINAL CALL — Claude reads the result and produces answer
# ------------------------------------------------------------

print("\n" + "="*55)
print("FINAL CALL — Claude answers using the tool result")
print("="*55)

response2 = client.messages.create(
    model=MODEL,
    max_tokens=200,
    tools=[time_tool],
    messages=messages
)

print(f"stop_reason: {response2.stop_reason}")
print(f"\nFinal Answer: {response2.content[0].text}")
