"""
Reflection Agent — Iterative Self-Improvement
===============================================

Pattern:  Draft → Critique → Revise → Critique → Revise → ... → Done

The core idea: a model's SECOND opinion of its own work is almost always
better than the first draft. Reflection forces the model to switch from
"creator" mode to "reviewer" mode — catching weaknesses it glossed over
when generating quickly.

What this file demonstrates:
  - How first drafts are fast but surface-level
  - How specific critique unlocks much deeper rewrites
  - How scores compound across rounds (5.2 → 7.8 → 9.3)
  - How to stop when quality is "good enough"  (diminishing returns)

Use case: Business Proposal Refinement
  Input  — a rough 4-line idea (vague, unquantified, no structure)
  Output — a polished, quantified, board-ready business case
  Rounds — up to MAX_ROUNDS, stops early if QUALITY_THRESHOLD is reached

Run it and watch the score bar grow.
"""

import re
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

MODEL             = "claude-haiku-4-5-20251001"
QUALITY_THRESHOLD = 8.5   # stop early if score reaches this
MAX_ROUNDS        = 3

# ── Raw idea — deliberately vague, unstructured, unquantified ─────────────
RAW_IDEA = """
We should use AI to fix our insurance claims process.
Too many claims are being denied and it takes too long to process them.
Better technology will save money and customers will be happier.
We need to do something about this soon.
"""

# ── What a 10/10 proposal looks like (used by the critique agent) ─────────
QUALITY_RUBRIC = """
A 10/10 executive proposal must have ALL of the following:
  1. Clear problem statement with quantified impact (not "a lot" — give numbers)
  2. Root cause diagnosis  (not just symptoms)
  3. Specific proposed solution  (not "use AI" — what type, how, by whom)
  4. Quantified ROI  (cost savings, time reduction, revenue impact — with assumptions)
  5. Phased implementation roadmap  (what happens in month 1, month 3, month 6)
  6. Risk identification and mitigation
  7. Clear success metrics  (how do you know it worked?)
  8. Executive-ready language  (concise, confident, no filler phrases)
"""


# ══════════════════════════════════════════════════════════════════════════
# GENERATE — write or revise the proposal
# ══════════════════════════════════════════════════════════════════════════

def generate(raw_idea: str, previous_draft: str = None, critique: str = None) -> str:
    """
    Round 0   : produce an initial draft from the raw idea.
    Round 1+  : revise the previous draft by addressing every critique point.

    The system prompt is intentionally minimal for Round 0 so the first draft
    is fast and surface-level — making the improvement visible across rounds.
    """
    if previous_draft and critique:
        system = (
            "You are a senior management consultant writing a board-level business proposal. "
            "You have received a critique of your previous draft. "
            "Address EVERY weakness identified. Be specific, quantified, and structured. "
            "Use headings, bullet points, and concrete numbers."
        )
        user = f"""Original raw idea:
{raw_idea}

Your previous draft:
{previous_draft}

Expert critique of that draft:
{critique}

---
Rewrite the proposal. Fix every weakness in the critique.
Be explicit: if the critique says "add ROI numbers", add them.
If it says "structure is missing", add clear headings.
"""
    else:
        # First draft — minimal system prompt intentionally
        system = "You are a business consultant. Write a proposal based on the idea given."
        user   = f"Turn this rough idea into a business proposal:\n\n{raw_idea}"

    response = client.messages.create(
        model=MODEL,
        max_tokens=900,
        temperature=0.7,        # slightly creative for the draft
        system=system,
        messages=[{"role": "user", "content": user}]
    )
    return response.content[0].text.strip()


# ══════════════════════════════════════════════════════════════════════════
# REFLECT — score and critique the current draft
# ══════════════════════════════════════════════════════════════════════════

def reflect(raw_idea: str, draft: str, round_num: int) -> dict:
    """
    Score the draft strictly against the quality rubric.
    Focus shifts each round:
      Round 1 — structure, clarity, problem definition
      Round 2 — ROI, implementation, risk, measurability
      Round 3 — executive polish, strategic alignment, board-readiness
    """
    focus = {
        1: "structure, clarity, and whether the problem is properly defined with numbers",
        2: "ROI quantification, implementation detail, risk identification, and success metrics",
        3: "executive polish, strategic framing, and overall board-readiness",
    }.get(round_num, "overall quality against the rubric")

    system = (
        "You are a ruthless quality reviewer at a top-tier strategy consulting firm. "
        "Your job is to score proposals honestly — 10/10 means ready for a Fortune 500 board today. "
        "Most first drafts score 4-6. Be specific: quote exact lines that are weak."
    )

    user = f"""Score this business proposal against the quality rubric below.
Pay special attention to: {focus}

QUALITY RUBRIC:
{QUALITY_RUBRIC}

ORIGINAL RAW IDEA (for context):
{raw_idea}

PROPOSAL TO REVIEW:
{draft}

Respond in EXACTLY this format — do not deviate:

SCORE: X/10

STRENGTHS:
- [what actually works well]
- [another strength]

WEAKNESSES:
1. [exact quote or specific missing element]
2. [exact quote or specific missing element]
3. [exact quote or specific missing element]

IMPROVEMENTS:
1. [concrete fix for weakness 1]
2. [concrete fix for weakness 2]
3. [concrete fix for weakness 3]
"""

    response = client.messages.create(
        model=MODEL,
        max_tokens=700,
        temperature=0,           # deterministic for consistent scoring
        system=system,
        messages=[{"role": "user", "content": user}]
    )
    critique_text = response.content[0].text.strip()

    # Extract numeric score
    match = re.search(r'SCORE:\s*(\d+(?:\.\d+)?)\s*/\s*10', critique_text)
    score = float(match.group(1)) if match else 5.0

    return {"score": score, "critique": critique_text}


# ══════════════════════════════════════════════════════════════════════════
# DISPLAY HELPERS
# ══════════════════════════════════════════════════════════════════════════

def score_bar(score: float, width: int = 20) -> str:
    """ASCII progress bar for a score out of 10."""
    filled = int((score / 10) * width)
    bar    = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {score:.1f}/10"

def section(title: str, char: str = "═", width: int = 65):
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")

def divider(char: str = "─", width: int = 65):
    print(char * width)


# ══════════════════════════════════════════════════════════════════════════
# MAIN REFLECTION LOOP
# ══════════════════════════════════════════════════════════════════════════

def run_reflection_loop():
    scores  = []
    drafts  = []
    critiques = []

    print("\n" + "█" * 65)
    print("  REFLECTION AGENT — Iterative Self-Improvement")
    print("  Anthropic Claude  |  Model: " + MODEL)
    print("█" * 65)

    print("\nRAW IDEA (the starting point):")
    divider()
    print(RAW_IDEA.strip())
    divider()
    print(f"\nQuality threshold : {QUALITY_THRESHOLD}/10")
    print(f"Max rounds        : {MAX_ROUNDS}")
    print("\nWatch the score bar grow with each round of reflection.\n")

    # ── Round 0: First Draft ───────────────────────────────────────────
    section("ROUND 0 — First Draft  (no instructions, just the raw idea)", "═")
    print("\n  Generating initial draft...")

    draft = generate(raw_idea=RAW_IDEA)
    drafts.append(draft)

    print("\nDRAFT 0:")
    divider()
    print(draft)
    divider()

    # Score the first draft
    print("\n  Reflecting on Draft 0...")
    result = reflect(RAW_IDEA, draft, round_num=1)
    scores.append(result["score"])
    critiques.append(result["critique"])

    print(f"\nCRITIQUE OF DRAFT 0:")
    divider()
    print(result["critique"])
    divider()
    print(f"\n  Score: {score_bar(result['score'])}")

    if result["score"] >= QUALITY_THRESHOLD:
        print(f"\n  Quality threshold reached on first draft ({result['score']}/10). Done!")
        _print_summary(scores, drafts)
        return

    # ── Reflection Rounds ─────────────────────────────────────────────
    for round_num in range(1, MAX_ROUNDS + 1):

        section(f"ROUND {round_num} — Revise based on critique, then re-evaluate", "═")
        prev_score = scores[-1]

        print(f"\n  Previous score  : {score_bar(prev_score)}")
        print(f"  Revising draft to address all critique points...\n")

        # Revise
        draft = generate(
            raw_idea=RAW_IDEA,
            previous_draft=drafts[-1],
            critique=critiques[-1]
        )
        drafts.append(draft)

        print(f"DRAFT {round_num}:")
        divider()
        print(draft)
        divider()

        # Re-score (except after final round — no need to critique a final product)
        if round_num < MAX_ROUNDS:
            print(f"\n  Reflecting on Draft {round_num}...")
            result = reflect(RAW_IDEA, draft, round_num=round_num + 1)
            scores.append(result["score"])
            critiques.append(result["critique"])

            print(f"\nCRITIQUE OF DRAFT {round_num}:")
            divider()
            print(result["critique"])
            divider()
            print(f"\n  Score: {score_bar(result['score'])}")

            delta = result["score"] - prev_score
            print(f"  Improvement: +{delta:.1f} points this round")

            if result["score"] >= QUALITY_THRESHOLD:
                print(f"\n  Quality threshold reached ({result['score']}/10). Stopping early.")
                break
        else:
            # Final round — do a last score for the summary
            print(f"\n  Final quality check...")
            result = reflect(RAW_IDEA, draft, round_num=round_num + 1)
            scores.append(result["score"])
            print(f"\n  Final Score: {score_bar(result['score'])}")

    # ── Summary ───────────────────────────────────────────────────────
    _print_summary(scores, drafts)


def _print_summary(scores: list, drafts: list):
    section("REFLECTION SUMMARY", "█")

    print("\n  Score Progression:")
    print()
    for i, score in enumerate(scores):
        label = f"  Draft {i}  " + (" (final)" if i == len(scores) - 1 else "        ")
        print(f"{label}  {score_bar(score)}")

    if len(scores) > 1:
        total_gain = scores[-1] - scores[0]
        print(f"\n  Total improvement : +{total_gain:.1f} points across {len(scores)-1} round(s)")

    print("\n  Word count progression:")
    for i, draft in enumerate(drafts):
        wc = len(draft.split())
        print(f"  Draft {i}  :  {wc} words")

    print()
    section("FINAL PROPOSAL (board-ready)", "─")
    print()
    print(drafts[-1])
    print()
    divider()

    print("""
KEY LESSONS FROM THIS DEMO:
  1. First drafts are fast but generic — "use AI" is not a strategy
  2. Reflection is role-switching: creator → critic → creator
  3. Scores compound — each round builds on the previous self-analysis
  4. Critique must be SPECIFIC to drive real improvement (quoting exact lines)
  5. Diminishing returns appear — Round 3 improves less than Round 1
  6. The quality threshold stops wasted rounds when output is good enough
""")


# ══════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_reflection_loop()
