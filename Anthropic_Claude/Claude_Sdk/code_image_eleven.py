from anthropic import Anthropic
import os
import platform
import sys

if platform.system() == "Windows":
    sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
load_dotenv()

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║         CODE INTERPRETER WITH CHARTS — Claude Local Execution           ║
# ╠══════════════════════════════════════════════════════════════════════════╣
# ║  OpenAI Code Interpreter generates charts inside a cloud sandbox and    ║
# ║  returns image files via the Files API.                                  ║
# ║                                                                          ║
# ║  CLAUDE APPROACH (this file):                                            ║
# ║    Step 1 → Claude writes matplotlib Python code                        ║
# ║    Step 2 → We exec() it locally → chart is saved to disk               ║
# ║    Step 3 → We open the image automatically                             ║
# ║                                                                          ║
# ║  REQUIREMENT: pip install matplotlib                                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

claude = Anthropic()

output_dir = "claude_outputs"
os.makedirs(output_dir, exist_ok=True)

# ── Example 1: Investment bar chart ───────────────────────────────────────
print("Investment Calculator with Claude Code Generation")
print("=" * 60)

response = claude.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=800,
    system=(
        "You are a Python expert. Output raw Python code only — no markdown, "
        "no explanation, no code fences."
    ),
    messages=[
        {
            "role": "user",
            "content": (
                f"Write Python code using matplotlib to:\n"
                f"1. Calculate simple interest: Principal=$1000, Rate=10% per annum, for years 1–10\n"
                f"2. Create a bar chart: x-axis = Year, y-axis = Total Amount\n"
                f"3. Add value labels on top of each bar\n"
                f"4. Save the chart as '{output_dir}/investment_chart.png'\n"
                f"5. Print: 'Chart saved!'"
            )
        }
    ]
)

code = response.content[0].text  # .text needed — string passed to exec()
if "```" in code:
    code = code.split("```python")[-1].split("```")[0].strip()

print("\nClaude raw response:")
print(response.content[0].text)
print("\nClaude-generated code (after stripping fences):")
print("-" * 40)
print(code)
print("-" * 40)
print("\nExecuting...\n")

exec(code)

chart_path = os.path.join(output_dir, "investment_chart.png")
if os.path.exists(chart_path):
    print(f"Chart saved to: {chart_path}")
    if platform.system() == "Windows":
        os.system(f'start "" "{chart_path}"')
    elif platform.system() == "Darwin":
        os.system(f'open "{chart_path}"')


# ── Example 2: Sales bar chart ────────────────────────────────────────────
print("\n" + "=" * 60)
print("Sales Chart Example")
print("=" * 60)

response2 = claude.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=600,
    system=(
        "You are a Python expert. Output raw Python code only — no markdown, "
        "no explanation, no code fences."
    ),
    messages=[
        {
            "role": "user",
            "content": (
                f"Write Python code using matplotlib to:\n"
                f"1. Create a bar chart: Jan=120, Feb=150, Mar=170, Apr=200\n"
                f"2. Title: 'Monthly Sales'\n"
                f"3. Save as '{output_dir}/sales_chart.png'\n"
                f"4. Print: 'Sales chart saved!'"
            )
        }
    ]
)

code2 = response2.content[0].text  # .text needed — string passed to exec()
if "```" in code2:
    code2 = code2.split("```python")[-1].split("```")[0].strip()

print("\nClaude raw response:")
print(response2.content[0].text)
print("\nClaude-generated code (after stripping fences):")
print("-" * 40)
print(code2)
print("-" * 40)
print("\nExecuting...\n")

exec(code2)

sales_path = os.path.join(output_dir, "sales_chart.png")
if os.path.exists(sales_path):
    print(f"Chart saved to: {sales_path}")
    if platform.system() == "Windows":
        os.system(f'start "" "{sales_path}"')
    elif platform.system() == "Darwin":
        os.system(f'open "{sales_path}"')

print("\n" + "=" * 60)
print("Script finished")
print("=" * 60)
