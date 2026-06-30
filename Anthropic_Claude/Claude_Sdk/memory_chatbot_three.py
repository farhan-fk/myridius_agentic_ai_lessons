from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

# ── Memory Chatbot ──────────────────────────────────────────────────────────
# Conversation history is stored as a proper messages array and sent in full
# on every API call. Claude sees the entire conversation each time.
#
# OpenAI equivalent (old approach): concatenated text string passed as input
# Anthropic (correct approach):     alternating {"role": "user"/"assistant"} list
#
# WHY THIS IS BETTER THAN THE OPENAI STRING APPROACH:
#   • Structured roles — Claude knows exactly who said what
#   • No ambiguity from concatenated text
#   • Mirrors how the Anthropic API actually works internally
#
# Try asking: "My name is Farhan"  →  then: "What is my name?"
# Claude will remember — compare with no_memory_chatbot_two.py
# ───────────────────────────────────────────────────────────────────────────

print("Chatbot started! Type 'quit' to exit.")
print("(Has memory — full conversation history is sent each turn)\n")

conversation_history = []  # list of {"role": ..., "content": ...} dicts

while True:
    user_input = input("You: ")

    if user_input.lower() in ["quit", "exit", "bye"]:
        print("Goodbye!")
        break

    # Append the new user turn
    conversation_history.append({"role": "user", "content": user_input})

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        system="Be concise and helpful. Consider the full conversation history.",
        messages=conversation_history          # full history sent every call
    )

    # .text needed here — history must store a plain string, not content blocks
    assistant_reply = response.content[0].text

    # Append Claude's reply so the next turn includes it
    conversation_history.append({"role": "assistant", "content": assistant_reply})

    print(f"Claude: {response.content[0].text}\n")
