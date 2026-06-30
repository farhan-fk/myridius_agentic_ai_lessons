from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

# ── Key Anthropic differences from OpenAI ──────────────────────────────────
# OpenAI: system role goes inside the messages array
#   messages=[{"role": "system", "content": "..."}, {"role": "user", ...}]
#
# Anthropic: system is a TOP-LEVEL parameter, separate from messages
#   client.messages.create(system="...", messages=[{"role": "user", ...}])
#
# OpenAI:    client.responses.create(model=..., input=messages)
# Anthropic: client.messages.create(model=..., messages=messages)
#
# OpenAI:    response.output_text
# Anthropic: response.content[0].text
# ───────────────────────────────────────────────────────────────────────────

# ── Understanding system and user roles ────────────────────────────────────
prompt = "Tell me about EXL Services company in less than 100 words."

def get_completion_one(prompt, model="claude-haiku-4-5-20251001"):
    response = client.messages.create(
        model=model,
        max_tokens=200,
        temperature=0,
        system="You reply to queries in a humorous way.",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text

response1 = get_completion_one(prompt)
print("Humorous output: ", response1)


# ── Understanding interpolation ────────────────────────────────────────────
# The output of one LLM call can be injected into the next prompt.
# This is the foundation of multi-step LLM pipelines.

prompt3 = f"You review the LLM response: {response1} and refine it to be more professional and structured."

def get_completion_two(prompt3, model="claude-haiku-4-5-20251001"):
    response = client.messages.create(
        model=model,
        max_tokens=300,
        temperature=0,
        system="You are a helpful assistant that improves the professionalism of text.",
        messages=[{"role": "user", "content": prompt3}]
    )
    return response.content[0].text

response2 = get_completion_two(prompt3)
print("Professional output: ", response2)
