# ------------------------------------------------------------
#  Multi-Tool Agentic Loop — Anthropic Claude
#
#  Tools: get_weather_from_ip, write_txt_file, generate_qr_code
#
#  Claude decides which tools to call and in what order.
#  The while loop runs until stop_reason == "end_turn".
# ------------------------------------------------------------

import json
import os
import requests
import qrcode
from qrcode.image.styledpil import StyledPilImage
from datetime import datetime
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

MODEL = "claude-haiku-4-5-20251001"
today = datetime.now().strftime("%Y-%m-%d")


# ------------------------------------------------------------
#  TOOL SCHEMAS  (Anthropic uses "input_schema", not "parameters")
# ------------------------------------------------------------

weather_tool = {
    "name": "get_weather_from_ip",
    "description": (
        "Get the user's current local weather in Celsius, including the current "
        "temperature and today's high and low, using their IP-based location."
    ),
    "input_schema": {
        "type": "object",
        "properties": {},
        "required": []
    }
}

write_txt_file_tool = {
    "name": "write_txt_file",
    "description": (
        "Write text content into a file on disk. "
        "Use this tool whenever the user asks to save, store, or write information to a file. "
        "You cannot create files yourself without calling this tool."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "The file path to write to"},
            "content":   {"type": "string", "description": "The text content to write"}
        },
        "required": ["file_path", "content"]
    }
}

qr_code_tool = {
    "name": "generate_qr_code",
    "description": "Generate a QR code PNG image containing the given data and optional embedded logo.",
    "input_schema": {
        "type": "object",
        "properties": {
            "data":       {"type": "string", "description": "The URL or text to encode"},
            "filename":   {"type": "string", "description": "Output filename (without .png)"},
            "image_path": {"type": "string", "description": "Optional path to an image to embed in the QR code centre"}
        },
        "required": ["data", "filename"]
    }
}

tools = [weather_tool, write_txt_file_tool, qr_code_tool]


# ------------------------------------------------------------
#  TOOL IMPLEMENTATIONS
# ------------------------------------------------------------

def get_weather_from_ip() -> str:
    ip_info = requests.get("https://ipinfo.io/json").json()
    lat, lon = ip_info["loc"].split(",")
    params = {
        "latitude": lat, "longitude": lon,
        "current": "temperature_2m",
        "daily": "temperature_2m_max,temperature_2m_min",
        "temperature_unit": "celsius",
        "timezone": "auto"
    }
    data = requests.get("https://api.open-meteo.com/v1/forecast", params=params).json()
    current = data["current"]["temperature_2m"]
    high    = data["daily"]["temperature_2m_max"][0]
    low     = data["daily"]["temperature_2m_min"][0]
    return f"Current: {current}°C, High: {high}°C, Low: {low}°C"

def write_txt_file(file_path: str, content: str) -> str:
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"File saved at {file_path}"

def generate_qr_code(data: str, filename: str, image_path: str | None = None) -> str:
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H)
    qr.add_data(data)
    if image_path and os.path.exists(image_path):
        img = qr.make_image(
            image_factory=StyledPilImage,
            embedded_image_path=image_path
        )
    else:
        img = qr.make_image()
    output_file = f"{filename}.png"
    img.save(output_file)
    return f"QR code saved as {output_file} (data: {data[:40]}...)"

def run_tool(name: str, tool_input: dict) -> str:
    """Dispatcher — routes tool_use block to the correct Python function."""
    dispatch = {
        "get_weather_from_ip": get_weather_from_ip,
        "write_txt_file":      write_txt_file,
        "generate_qr_code":    generate_qr_code,
    }
    if name not in dispatch:
        return f"Unknown tool: {name}"
    try:
        return dispatch[name](**tool_input)
    except TypeError:
        return dispatch[name]()


# ------------------------------------------------------------
#  PROMPT
# ------------------------------------------------------------

# prompt = "What is the current temperature in my area?"

# prompt = (
#     "1. Check the current weather in my location.\n"
#     "2. Based on the temperature, suggest what clothes I should wear today.\n"
#     "3. Write a creative 4-line poem about the weather.\n"
#     "4. Translate the poem into Hindi.\n"
#     "5. Save EVERYTHING (weather, clothing suggestion, English poem, Hindi poem) "
#     "in a file called 'daily_report.txt'.\n"
#     "6. Generate a QR code linking to 'https://weather.com' with filename 'weather_link' "
#     "and 'logo.png' as the embedded image."
# )

prompt = (
    "1. Check the current weather in my location.\n"
    "2. Based on the weather data, create a fun 5-question multiple choice quiz "
    "about weather and climate.\n"
    "   - Each question should have 4 options (A, B, C, D)\n"
    "   - Make questions related to today's actual weather\n"
    "   - Include correct answers at the bottom\n"
    "3. Format the quiz as a beautiful HTML page with:\n"
    "   - A nice title with today's date\n"
    "   - Styled questions and options\n"
    "   - Answers section at the bottom\n"
    "4. Save the HTML quiz to a file called 'weather_quiz.html'.\n"
    "5. Generate a QR code that links to 'file://" + os.getcwd() + "/weather_quiz.html' "
    "with filename 'quiz_qr'."
)


# ------------------------------------------------------------
#  AGENTIC LOOP
#  Claude calls tools in whatever order it decides.
#  Loop exits when stop_reason == "end_turn".
# ------------------------------------------------------------

messages    = [{"role": "user", "content": prompt}]
iteration   = 0
max_iter    = 10

print("\n" + "="*60)
print("AGENTIC LOOP — Claude + Tools")
print("="*60)

while iteration < max_iter:
    iteration += 1
    print(f"\n--- Iteration {iteration} ---")

    response = client.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=f"Use tools when needed. Today's date is: {today}.",
        tools=tools,
        messages=messages
    )

    print(f"stop_reason: {response.stop_reason}")

    # ── Claude is done ────────────────────────────────────────
    if response.stop_reason == "end_turn":
        print("\n" + "="*60)
        print("FINAL ANSWER")
        print("="*60)
        for block in response.content:
            if hasattr(block, "text"):
                print(block.text)
        break

    # ── Claude wants to use tools ─────────────────────────────
    if response.stop_reason == "tool_use":

        # Append assistant turn (includes tool_use blocks)
        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print(f"  → Tool: {block.name}  input: {block.input}")

                result = run_tool(block.name, block.input)
                print(f"     Result: {result}")

                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": block.id,
                    "content":     str(result)
                })

        # Return all tool results in a single user message
        messages.append({"role": "user", "content": tool_results})

else:
    print(f"\n[WARNING] Reached max iterations ({max_iter}). Stopping.")
