from openai import OpenAI
from anthropic import Anthropic
import base64
from dotenv import load_dotenv

load_dotenv()

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║              IMAGE GENERATION — OpenAI Only                             ║
# ╠══════════════════════════════════════════════════════════════════════════╣
# ║  Anthropic (Claude) does NOT have an image generation API.              ║
# ║  Claude is a multimodal model — it can READ/ANALYSE images as input,   ║
# ║  but it CANNOT CREATE or GENERATE images.                               ║
# ║                                                                          ║
# ║  WHY WE STILL USE OPENAI HERE:                                          ║
# ║    - Image generation (DALL-E / image_generation tool) is               ║
# ║      an OpenAI-exclusive feature in this stack                          ║
# ║    - Anthropic has no equivalent endpoint                               ║
# ║                                                                          ║
# ║  WHAT CLAUDE CAN DO WITH IMAGES:                                        ║
# ║    ✅ Analyse and describe an existing image                             ║
# ║    ✅ Answer questions about image content                               ║
# ║    ✅ Extract text from images (OCR-like)                                ║
# ║    ✅ Describe charts, diagrams, documents                               ║
# ║    ✅ Write detailed prompts for image generation                        ║
# ║    ❌ Generate / create / render images                                  ║
# ║                                                                          ║
# ║  HYBRID PATTERN (used in this file):                                    ║
# ║    Step 1 → Claude writes a detailed, creative image prompt (text)      ║
# ║    Step 2 → OpenAI image_generation tool renders the image              ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ── Step 1: Claude writes the image prompt ────────────────────────────────
claude = Anthropic()

prompt_response = claude.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=150,
    system=(
        "You are a creative director specialising in corporate and technology photography. "
        "Write a vivid, detailed image generation prompt in 2–3 sentences. "
        "Include lighting, mood, colours, and composition details."
    ),
    messages=[
        {
            "role": "user",
            "content": (
                "Write an image prompt for a modern data analytics operations centre "
                "with analysts reviewing AI-powered dashboards and real-time insights "
                "on large screens, conveying precision, innovation, and collaboration."
            )
        }
    ]
)

image_prompt = prompt_response.content[0].text  # .text needed — passed to OpenAI image_generation as string
print("Claude-generated image prompt:")
print(prompt_response.content[0].text)
print()

# ── Step 2: OpenAI renders the image (Claude cannot do this) ──────────────
openai_client = OpenAI()

response = openai_client.responses.create(
    model="gpt-5-nano",
    input=image_prompt,
    tools=[{"type": "image_generation"}],
)

image_data = [
    output.result
    for output in response.output
    if output.type == "image_generation_call"
]

if image_data:
    image_base64 = image_data[0]
    with open("myridius_claude_prompted.png", "wb") as f:
        f.write(base64.b64decode(image_base64))
    print("Image saved as: maersk_claude_prompted.png")
else:
    print("No image was returned by the API.")
