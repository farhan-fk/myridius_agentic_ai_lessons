from anthropic import Anthropic
import os
from dotenv import load_dotenv

load_dotenv()

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║              CODE INTERPRETER — OpenAI Only                             ║
# ╠══════════════════════════════════════════════════════════════════════════╣
# ║  OpenAI's Code Interpreter runs Python in an isolated cloud sandbox.   ║
# ║  It can install libraries, generate files, and return images/data.      ║
# ║  Anthropic (Claude) does NOT offer a sandboxed code execution tool.    ║
# ║                                                                          ║
# ║  WHY WE DON'T USE OPENAI HERE:                                          ║
# ║    This file demonstrates the Claude-native alternative instead.         ║
# ║                                                                          ║
# ║  CLAUDE'S EQUIVALENT APPROACH:                                          ║
# ║    Step 1 → Ask Claude to WRITE the Python code                         ║
# ║    Step 2 → Run that code locally with exec()                           ║
# ║    Result → Same output, but running on YOUR machine, not a sandbox     ║
# ║                                                                          ║
# ║  TRADE-OFFS:                                                             ║
# ║    ✅ Works with any Python library already installed locally            ║
# ║    ✅ Free — no extra API cost for code execution                        ║
# ║    ⚠️  Code runs on your machine — review it before exec()              ║
# ║    ❌ Cannot install new packages on the fly like sandbox can            ║
# ╚══════════════════════════════════════════════════════════════════════════╝

claude = Anthropic()

print("Tool Demo: Claude Code Generation (Local Execution)")
print("=" * 60)
print("\nExample: Simple Interest Calculation")

# ── Step 1: Claude writes the Python code ─────────────────────────────────
response = claude.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=800,
    system=(
        "You are a Python expert. Write clean, executable Python code only. "
        "Do NOT include any explanation or markdown — output raw Python code only."
    ),
    messages=[
        {
            "role": "user",
            "content": (
                "Write Python code to:\n"
                "1. Calculate simple interest: Principal=$1000, Rate=10% per annum, Time=10 years\n"
                "2. Print a year-by-year table of interest earned\n"
                "3. Print the final total amount at the end\n"
                "Use only Python standard library (no matplotlib needed here)."
            )
        }
    ]
)

generated_code = response.content[0].text  # .text needed — string passed to exec()

# Strip markdown fences if Claude added them
if "```" in generated_code:
    generated_code = generated_code.split("```python")[-1].split("```")[0].strip()
    if not generated_code:
        generated_code = generated_code.split("```")[-2].split("```")[0].strip()

print("\nClaude raw response:")
print(response.content[0].text)
print("\nClaude-generated code (after stripping fences):")
print("-" * 40)
print(generated_code)
print("-" * 40)
print("\nExecuting code locally...\n")

exec(generated_code)

print("\n" + "=" * 60)
print("Key Learning: Claude wrote the code, Python ran it locally.")
print("This replaces OpenAI's sandboxed Code Interpreter for simple tasks.")
print("=" * 60)
