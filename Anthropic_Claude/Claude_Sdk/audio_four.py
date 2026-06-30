from openai import OpenAI
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║              AUDIO / TEXT-TO-SPEECH — OpenAI Only                       ║
# ╠══════════════════════════════════════════════════════════════════════════╣
# ║  Anthropic (Claude) does NOT offer a Text-to-Speech (TTS) or audio      ║
# ║  generation API. This capability is exclusive to OpenAI's audio models. ║
# ║                                                                          ║
# ║  WHY WE STILL USE OPENAI HERE:                                          ║
# ║    - Claude's API is text-in / text-out only                            ║
# ║    - There is no Anthropic SDK method for audio synthesis               ║
# ║                                                                          ║
# ║  WHAT CLAUDE CAN DO WITH AUDIO (indirectly):                            ║
# ║    - Write or refine the script/text that will be spoken                ║
# ║    - Translate text into other languages before TTS                     ║
# ║    - Summarise long content into a short audio-friendly version         ║
# ║                                                                          ║
# ║  HYBRID PATTERN (used in this file):                                    ║
# ║    Step 1 → Claude drafts the notification message (text)               ║
# ║    Step 2 → OpenAI TTS converts that text to speech (audio)            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ── Step 1: Claude drafts the spoken notification ──────────────────────────
claude = Anthropic()

draft_response = claude.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=100,
    system="You write short, professional business notifications suitable for text-to-speech. Keep it under 30 words.",
    messages=[
        {
            "role": "user",
            "content": "The Q2 claims analytics report for client Cigna has been completed and is ready for the account team's review. Write the notification."
        }
    ]
)

notification_text = draft_response.content[0].text  # .text needed — passed to OpenAI TTS as string
print("Claude-drafted notification:")
print(draft_response.content[0].text)
print()

# ── Step 2: OpenAI TTS converts Claude's text to speech ───────────────────
# (OpenAI is used here because Anthropic has no TTS API)
openai_client = OpenAI()
speech_file_path = "shipment_notification.mp3"

response = openai_client.audio.speech.create(
    model="gpt-4o-mini-tts",
    voice="alloy",           # options: alloy, nova, echo, fable, onyx, shimmer
    input=notification_text
)

response.stream_to_file(speech_file_path)
print(f"Audio saved to: {speech_file_path}")
