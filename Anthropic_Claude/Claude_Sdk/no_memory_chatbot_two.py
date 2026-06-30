from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

# ── No-Memory Chatbot ───────────────────────────────────────────────────────
# Each message is a fresh API call with NO conversation history.
# The bot has no memory of previous turns — ask it something, then reference
# it in the next message and it won't know what you're talking about.
#
# OpenAI equivalent: client.responses.create(model=..., input=user_input)
# Anthropic:         client.messages.create(model=..., messages=[single turn])
#
# Try asking: "My name is Farhan"  →  then: "What is my name?"
# Claude will not remember — that's the whole point of this demo.
# ───────────────────────────────────────────────────────────────────────────

print("Chatbot started! Type 'quit' to exit.")
print("(No memory — each message is independent)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() in ["quit", "exit", "bye"]:
        print("Goodbye!")
        break

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        system="Be concise and helpful.",
        messages=[
            {"role": "user", "content": user_input}
        ]
    )

    print(f"Claude: {response.content[0].text}\n")
