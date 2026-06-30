"""
Lesson 2: Working with the Anthropic API
"""

from anthropic import Anthropic

# Create the client - it reads your ANTHROPIC_API_KEY from the environment
client = Anthropic()

# The model we will use throughout this lesson
MODEL_NAME = "claude-haiku-4-5-20251001"


# ─────────────────────────────────────────────
# 1. Basic Message Request
# ─────────────────────────────────────────────

response = client.messages.create(
    model=MODEL_NAME,
    max_tokens=1000,
    messages=[
        {"role": "user", "content": "Write a haiku about Anthropic"}
    ]
)

print(response.content[0].text)

# You can also print the full response object to see all metadata
# (model used, stop reason, token counts, etc.)
print(response)


# ─────────────────────────────────────────────
# 2. The Messages Format (Multi-Turn)
# ─────────────────────────────────────────────

# You can pass previous turns so Claude remembers the conversation.
# Here we tell Claude to speak only in Spanish, then ask a follow-up.

response = client.messages.create(
    model=MODEL_NAME,
    max_tokens=1000,
    messages=[
        {"role": "user",      "content": "Hello! Only speak to me in Spanish"},
        {"role": "assistant", "content": "Hola!"},
        {"role": "user",      "content": "How are you?"}
    ]
)

print(response.content[0].text)




# ─────────────────────────────────────────────
# 4. Prefilling the Assistant Response
# ─────────────────────────────────────────────

# Ending messages with an incomplete assistant turn forces Claude
# to continue from exactly that point.

response = client.messages.create(
    model=MODEL_NAME,
    max_tokens=1000,
    messages=[
        {"role": "user",      "content": "Write a short poem about pigs"},
        {"role": "assistant", "content": "Oink"}   # Claude continues from here
    ]
)

print(response.content[0].text)


# ─────────────────────────────────────────────
# 5. max_tokens Parameter
# ─────────────────────────────────────────────

# max_tokens limits how long the response can be.
# When the limit is hit, the response may be cut off mid-sentence.

response = client.messages.create(
    model=MODEL_NAME,
    max_tokens=100,
    messages=[
        {"role": "user", "content": "Write me an essay on LLMs"}
    ]
)

print(response.content[0].text)

# stop_reason will be "max_tokens" instead of "end_turn" when truncated
print(response)


# ─────────────────────────────────────────────
# 6. stop_sequences Parameter
# ─────────────────────────────────────────────

# Without stop_sequences - Claude returns the full list
prompt = """
Generate a numbered, ordered list of technical topics
I should learn if I want to work on LLMs
"""

response = client.messages.create(
    model=MODEL_NAME,
    max_tokens=500,
    messages=[{"role": "user", "content": prompt}]
)

print(response.content[0].text)


# With stop_sequences - Claude stops as soon as it generates "4."
# so we only get the first 3 items

response = client.messages.create(
    model=MODEL_NAME,
    max_tokens=500,
    stop_sequences=["4."],
    messages=[{"role": "user", "content": prompt}]
)

print(response.content[0].text)

# stop_reason will be "stop_sequence" instead of "end_turn"
print(response)


# ─────────────────────────────────────────────
# 7. temperature Parameter
# ─────────────────────────────────────────────

# temperature = 0  →  almost identical answers every time
# temperature = 1  →  more varied and creative answers

temperatures = [0, 1]

for temperature in temperatures:
    print(f"Prompting Claude three times with temperature of {temperature}")
    print("================")
    for i in range(3):
        response = client.messages.create(
            model=MODEL_NAME,
            max_tokens=100,
            temperature=temperature,
            messages=[{"role": "user", "content": f"Prompt {i+1}: Come up with a name for an alien planet. Respond with a single word."}]
        )
        print(f"Response {i+1}: {response.content[0].text}")