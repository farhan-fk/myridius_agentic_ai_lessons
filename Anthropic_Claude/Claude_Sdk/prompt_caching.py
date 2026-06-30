"""
Lesson 5: Prompt Caching
"""

import time
from anthropic import Anthropic

# Create the client - it reads your ANTHROPIC_API_KEY from the environment
client = Anthropic()

# The model we will use throughout this lesson
MODEL_NAME = "claude-3-5-sonnet-20241022"


# ─────────────────────────────────────────────
# 1. Loading a Large Document
# ─────────────────────────────────────────────

# We load a large book (Frankenstein) from a text file.
# This is the "big document" we will send to Claude.
# The goal is to avoid re-processing it on every API call.

with open("files/frankenstein.txt", "r") as file:
    book_content = file.read()

# Check how large the document is (number of characters)
print("Document size (characters):", len(book_content))

# Preview a small section of the book
print(book_content[1000:2000])


# ─────────────────────────────────────────────
# 2. Uncached Request
# ─────────────────────────────────────────────

# Without caching, every API call sends the full book content
# and Claude re-processes (re-reads and re-understands) every token
# from scratch each time.
#
# This means:
#   - Slow response (large prefill computation every time)
#   - Full token cost every time

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "<book>" + book_content + "</book>"
            },
            {
                "type": "text",
                "text": "What happens in chapter 3?"
            }
        ]
    }
]

start_time = time.time()

response = client.messages.create(
    model=MODEL_NAME,
    max_tokens=500,
    messages=messages,
)

end_time = time.time()

print(f"Non-cached time: {end_time - start_time:.2f} seconds")
print("\nResponse:")
print(response.content[0].text)

# Check token usage - notice no cache_read_input_tokens here
print("\nToken usage:")
print(response.usage)


# ─────────────────────────────────────────────
# 3. Cached Request - First Call (Cache WRITE)
# ─────────────────────────────────────────────

# To enable caching, simply add "cache_control": {"type": "ephemeral"}
# to the content block you want cached.
#
# On the FIRST call:
#   - Claude processes the full book (KV vectors computed)
#   - Those KV vectors are saved to Anthropic's cache
#   - This call is slightly MORE expensive (cache write cost)
#   - But every subsequent call within 5 minutes reads from cache
#
# Cache lifetime: 5 minutes
#   - Every new call RESETS the 5 minute timer
#   - Active conversations stay cached indefinitely
#   - 5+ minute silence = cache expires = full re-processing on next call

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "<book>" + book_content + "</book>",
                "cache_control": {"type": "ephemeral"}   # ← This enables caching
            },
            {
                "type": "text",
                "text": "What happens in chapter 5?"
            }
        ]
    }
]

start_time = time.time()

response1 = client.messages.create(
    model=MODEL_NAME,
    max_tokens=500,
    messages=messages,
)

end_time = time.time()

print(f"First cached call time: {end_time - start_time:.2f} seconds")
print("\nFull response object (check usage for cache_creation_input_tokens):")
print(response1)


# ─────────────────────────────────────────────
# 4. Cached Request - Second Call (Cache READ)
# ─────────────────────────────────────────────

# The SECOND call with the same cached content:
#   - Anthropic recognizes the book content by its fingerprint
#   - Loads the already-computed KV vectors from cache
#   - Skips the expensive re-processing entirely
#   - 90% cheaper on those cached tokens
#   - Much faster response

start_time = time.time()

response2 = client.messages.create(
    model=MODEL_NAME,
    max_tokens=500,
    messages=messages,
)

end_time = time.time()

print(f"Second cached call time: {end_time - start_time:.2f} seconds")

# Check token usage - you will now see cache_read_input_tokens
# This confirms the book was served from cache, not re-processed
print("\nToken usage (notice cache_read_input_tokens):")
print(response2.usage)


# ─────────────────────────────────────────────
# 5. Prompt Caching Pricing
# ─────────────────────────────────────────────

# Cache WRITE  →  25% MORE expensive than normal input tokens
#                 (one time cost to save to cache)
#
# Cache READ   →  90% CHEAPER than normal input tokens
#                 (every subsequent call within 5 minutes)
#
# Output tokens → always charged at standard rate (not affected by caching)
#
# When caching makes sense:
#   ✅ Large system prompts used repeatedly
#   ✅ Big documents users ask multiple questions about
#   ✅ Active chatbot conversations
#
# When caching does NOT make sense:
#   ❌ One-time single requests
#   ❌ Users who never come back to the same document


# ─────────────────────────────────────────────
# 6. Multi-Turn Caching
# ─────────────────────────────────────────────

# In a long conversation, you can cache at the LATEST user turn.
# Anthropic supports up to 4 cache breakpoints in one request.
#
# Rule: always put cache_control on the LAST user message
# so the entire conversation history up to that point is cached.
#
# As the conversation grows, move the cache breakpoint forward
# to the newest message each time.

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Hello, can you tell me more about the solar system"
                # No cache_control here - this is old history
            }
        ]
    },
    {
        "role": "assistant",
        "content": "Certainly! The solar system is the collection of celestial bodies that orbit our Sun. It consists of eight planets, numerous moons, asteroids, comets, and other objects. The planets, in order from closest to farthest from the Sun, are: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune. Each planet has its own unique characteristics and features. Is there a specific aspect of the solar system you'd like to know more about?"
    },
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Tell me more about Mars.",
                # No cache_control here - this is old history
            }
        ]
    },
    {
        "role": "assistant",
        "content": "I'd love to tell you about Mars. Mars is...."
    },
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "That's really neat. Tell me about Pluto!",
                "cache_control": {"type": "ephemeral"}   # ← Cache everything up to here
            }
        ]
    },
]

# When the next message comes in, move cache_control to that new message.
# The whole conversation above gets cached as a single unit.

response = client.messages.create(
    model=MODEL_NAME,
    max_tokens=500,
    messages=messages,
)

print("Multi-turn cached response:")
print(response.content[0].text)

print("\nToken usage:")
print(response.usage)