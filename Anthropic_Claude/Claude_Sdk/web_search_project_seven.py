# ── Project: AI Travel Concierge ───────────────────────────────────────────
#
# A simple, step-by-step script: each Claude call's output is fed into the
# next call's prompt. By the end, we save a nice HTML trip plan to the
# local "trip_plans" folder.
# ──────────────────────────────────────────────────────────────────────────

import html
import os
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

claude = Anthropic()

DESTINATION = "Kyoto, Japan"
TRIP_LENGTH_DAYS = 3


# ── Call 1: Search the web for destination highlights ─────────────────────
response_1 = claude.messages.create(
    model="claude-haiku-4-5",
    max_tokens=2048,
    system="You are a fun, enthusiastic travel guide.",
    messages=[
        {
            "role": "user",
            "content": (
                f"Search for top things to do, hidden gems, and must-try food in "
                f"{DESTINATION} in 2026. Then give me a fun overview: top "
                f"attractions, at least one hidden gem, and a local food/drink "
                f"I have to try."
            ),
        }
    ],
    tools=[{"type": "web_search_20260209", "name": "web_search", "max_uses": 3, "allowed_callers": ["direct"]}],
)

attractions_info = "\n".join(block.text for block in response_1.content if block.type == "text")

print("Destination Highlights:")
print(attractions_info)


# ── Call 2: Search the web for the weather forecast ────────────────────────
response_2 = claude.messages.create(
    model="claude-haiku-4-5",
    max_tokens=2048,
    system="You are a helpful travel weather assistant.",
    messages=[
        {
            "role": "user",
            "content": (
                f"Search for the current weather forecast for {DESTINATION} "
                f"this week. Then summarise it — temperatures, rain chance, "
                f"and what it'll feel like to walk around outside."
            ),
        }
    ],
    tools=[{"type": "web_search_20260209", "name": "web_search", "max_uses": 3, "allowed_callers": ["direct"]}],
)

weather_info = "\n".join(block.text for block in response_2.content if block.type == "text")

print("\nWeather Forecast:")
print(weather_info)


# ── Call 3: Build the itinerary using Call 1 + Call 2 output ──────────────
response_3 = claude.messages.create(
    model="claude-haiku-4-5",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": (
                f"Using this destination info:\n{attractions_info}\n\n"
                f"And this weather forecast:\n{weather_info}\n\n"
                f"Create a fun, realistic {TRIP_LENGTH_DAYS}-day itinerary for "
                f"{DESTINATION}. For each day include a morning, afternoon, and "
                f"evening activity, and adjust suggestions based on the weather "
                f"(e.g. swap outdoor plans for indoor ones if it'll rain)."
            ),
        }
    ],
)

itinerary = response_3.content[0].text

print(f"\nYour {TRIP_LENGTH_DAYS}-Day Itinerary:")
print(itinerary)


# ── Call 4: Pack your bag + write a postcard using Call 3 + Call 2 output ──
response_4 = claude.messages.create(
    model="claude-haiku-4-5",
    max_tokens=1024,
    messages=[
        {
            "role": "user",
            "content": (
                f"Based on this itinerary:\n{itinerary}\n\n"
                f"And this weather forecast:\n{weather_info}\n\n"
                f"1. Create a packing list of 8-10 items tailored to these "
                f"activities and the weather.\n"
                f"2. Write a short, fun \"postcard home\" (3-4 sentences) as if "
                f"I'm already on this trip, written in a cheerful, personal voice."
            ),
        }
    ],
)

packing_and_postcard = response_4.content[0].text

print("\nPacking List & Postcard Home:")
print(packing_and_postcard)


# ── Save everything as a nice HTML report ──────────────────────────────────
def fmt(text):
    return html.escape(text).replace("\n", "<br>")


html_report = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Trip Plan: {html.escape(DESTINATION)}</title>
<style>
  body {{ font-family: Georgia, serif; max-width: 800px; margin: 40px auto;
          padding: 0 20px; background: #fdf6ec; color: #333; }}
  h1 {{ color: #d35400; border-bottom: 3px solid #d35400; padding-bottom: 10px; }}
  h2 {{ color: #2980b9; margin-top: 40px; }}
  .section {{ background: #fff; border-radius: 8px; padding: 20px;
              box-shadow: 0 2px 6px rgba(0,0,0,0.08); margin-top: 15px; }}
  .postcard {{ font-style: italic; background: #fff8dc; border-left: 5px solid #d35400;
               padding: 15px; margin-top: 10px; }}
</style>
</head>
<body>
  <h1>Your Trip to {html.escape(DESTINATION)}</h1>

  <h2>Destination Highlights</h2>
  <div class="section">{fmt(attractions_info)}</div>

  <h2>Weather Forecast</h2>
  <div class="section">{fmt(weather_info)}</div>

  <h2>{TRIP_LENGTH_DAYS}-Day Itinerary</h2>
  <div class="section">{fmt(itinerary)}</div>

  <h2>Packing List & Postcard Home</h2>
  <div class="section postcard">{fmt(packing_and_postcard)}</div>

</body>
</html>"""

os.makedirs("trip_plans", exist_ok=True)
safe_name = DESTINATION.lower().replace(", ", "_").replace(" ", "_")
output_path = os.path.join("trip_plans", f"trip_plan_{safe_name}.html")

with open(output_path, "w", encoding="utf-8") as f:
    f.write(html_report)

print(f"\nSaved trip plan to {output_path}")
