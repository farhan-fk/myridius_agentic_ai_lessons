"""
Lesson 3: Multimodal Requests & Streaming
"""

import base64
import mimetypes
from anthropic import Anthropic

from dotenv import load_dotenv

load_dotenv()

# Create the client - it reads your ANTHROPIC_API_KEY from the environment
client = Anthropic()

# The model we will use throughout this lesson
MODEL_NAME = "claude-haiku-4-5-20251001"


# ─────────────────────────────────────────────
# 1. Content Blocks - Simple String
# ─────────────────────────────────────────────

# The simplest way to send a message - content as a plain string

# messages = [
#     {
#         "role": "user",
#         "content": "tell me a joke"
#     }
# ]

# response = client.messages.create(
#     messages=messages,
#     model=MODEL_NAME,
#     max_tokens=200
# )
# print(response.content)


# # ─────────────────────────────────────────────
# # 2. Content Blocks - List Format
# # ─────────────────────────────────────────────

# # Content can also be a list of blocks.
# # Each block has a "type" - the most common is "text".
# # This is the format required when mixing text with images.

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {"type": "text", "text": "tell me a joke"},
#         ]
#     }
# ]

# response = client.messages.create(
#     messages=messages,
#     model=MODEL_NAME,
#     max_tokens=200
# )
# print(response.content[0].text)


# # ─────────────────────────────────────────────
# # 3. Content Blocks - Multiple Text Blocks
# # ─────────────────────────────────────────────

# # You can pass multiple text blocks in a single user turn.
# # Claude sees them all as one combined message.

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {"type": "text", "text": "who"},
#             {"type": "text", "text": "made"},
#             {"type": "text", "text": "you?"},
#         ]
#     }
# ]

# response = client.messages.create(
#     messages=messages,
#     model=MODEL_NAME,
#     max_tokens=200
# )
# print(response.content[0].text)


# ─────────────────────────────────────────────
# 4. Sending an Image - Reading & Encoding
# ─────────────────────────────────────────────

# Images must be Base64-encoded before sending to the API.
# Step 1: Open the file in binary mode
# Step 2: Encode it to Base64
# Step 3: Decode the bytes to a plain string

with open("images/food.png", "rb") as image_file:
    binary_data = image_file.read()
    base_64_encoded_data = base64.b64encode(binary_data)
    base64_string = base_64_encoded_data.decode("utf-8")

# Preview the first 100 characters of the encoded string
print(base64_string[:100])


# ─────────────────────────────────────────────
# 5. Sending an Image - Full Message
# ─────────────────────────────────────────────

# An image block looks like this:
#   {
#       "type": "image",
#       "source": {
#           "type": "base64",
#           "media_type": "image/png",   ← must match the actual file type
#           "data": base64_string
#       }
#   }
#
# You combine it with a text block in the same content list.

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64_string
                }
            },
            {
                "type": "text",
                "text": "How many to-go containers of each type are in this image?"
            }
        ]
    }
]

response = client.messages.create(
    messages=messages,
    model=MODEL_NAME,
    max_tokens=200
)
print(response.content[0].text)


# # ─────────────────────────────────────────────
# # 6. Reusable Image Helper
# # ─────────────────────────────────────────────

# # Instead of repeating the encoding steps every time,
# # we write a small helper that takes a file path and
# # returns a ready-to-use image block.

# def create_image_message(image_path):
#     with open(image_path, "rb") as image_file:
#         binary_data = image_file.read()

#     base64_string = base64.b64encode(binary_data).decode("utf-8")

#     # Automatically detect the MIME type (image/png, image/jpeg, etc.)
#     mime_type, _ = mimetypes.guess_type(image_path)

#     image_block = {
#         "type": "image",
#         "source": {
#             "type": "base64",
#             "media_type": mime_type,
#             "data": base64_string
#         }
#     }
#     return image_block


# # Using the helper to identify a plant species

# messages = [
#     {
#         "role": "user",
#         "content": [
#             create_image_message("./images/plant.png"),
#             {"type": "text", "text": "What species is this?"}
#         ]
#     }
# ]

# response = client.messages.create(
#     model=MODEL_NAME,
#     max_tokens=2048,
#     messages=messages
# )
# print(response.content[0].text)


# # ─────────────────────────────────────────────
# # 7. Real World Use Case - Invoice Parsing
# # ─────────────────────────────────────────────

# # Claude can read documents and extract structured data from them.
# # Here we send an invoice image and ask for a JSON object back.

# messages = [
#     {
#         "role": "user",
#         "content": [
#             create_image_message("./images/invoice.png"),
#             {
#                 "type": "text",
#                 "text": """
#                     Generate a JSON object representing the contents
#                     of this invoice. It should include all dates,
#                     dollar amounts, and addresses.
#                     Only respond with the JSON itself.
#                 """
#             }
#         ]
#     }
# ]

# response = client.messages.create(
#     model=MODEL_NAME,
#     max_tokens=2048,
#     messages=messages
# )
# print(response.content[0].text)


# # ─────────────────────────────────────────────
# # 8. Streaming - Without Streaming
# # ─────────────────────────────────────────────

# # Normal request: Claude generates the full response first,
# # then sends it all at once. You wait until it is complete.

# response = client.messages.create(
#     max_tokens=1024,
#     messages=[{"role": "user", "content": "write a poem"}],
#     model=MODEL_NAME,
# )
# print(response.content[0].text)


# # ─────────────────────────────────────────────
# # 9. Streaming - With Streaming
# # ─────────────────────────────────────────────

# # Streaming sends each token as it is generated.
# # You see the output appear word by word in real time.
# # Use client.messages.stream() instead of client.messages.create().

# with client.messages.stream(
#     max_tokens=1024,
#     messages=[{"role": "user", "content": "write a poem"}],
#     model=MODEL_NAME,
# ) as stream:
#     for text in stream.text_stream:
#         print(text, end="", flush=True)