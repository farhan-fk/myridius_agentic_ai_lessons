"""
╔══════════════════════════════════════════════════════════════════════╗
║       HANDS-ON LESSON: Claude API — Message Batching                ║
║       Use Case: E-Commerce Review Sentiment Analysis                ║
║                                                                      ║
║  PIPELINE:                                                           ║
║  [CSV Dataset] → [Pre-Process] → [Build Batch] → [Submit]           ║
║               → [Poll Status] → [Collect Results] → [Compile CSV]   ║
╚══════════════════════════════════════════════════════════════════════╝

LESSON OBJECTIVES:
  1. Understand WHY batching saves cost (small context per request)
  2. See HOW to pre-process raw data into batch-ready format
  3. Learn the batch lifecycle: create → poll → retrieve
  4. Compile structured results back to original dataset

SETUP:
  pip install anthropic pandas tabulate
  export ANTHROPIC_API_KEY="your-key-here"
"""

import os
import time
import json
import pandas as pd
import anthropic
from tabulate import tabulate
from datetime import datetime

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
DATASET_PATH       = "reviews.csv"
RESULTS_PATH       = "results_with_sentiment.csv"
BATCH_IDS_PATH     = "batch_ids.json"
MODEL              = "claude-haiku-4-5-20251001"   # Fast + cheapest — perfect for classification
MAX_TOKENS         = 80                             # We only need a small JSON back
POLL_INTERVAL_SECS = 15                             # How often to check batch status

client = anthropic.Anthropic()                      # Reads ANTHROPIC_API_KEY from env


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — LOAD & INSPECT THE DATASET
# ──────────────────────────────────────────────────────────────────────────────
def step1_load_data():
    print("\n" + "═" * 65)
    print("  STEP 1 — Load & Inspect the Dataset")
    print("═" * 65)

    df = pd.read_csv(DATASET_PATH)

    print(f"\n📂 Dataset loaded: {DATASET_PATH}")
    print(f"   Rows    : {len(df)}")
    print(f"   Columns : {list(df.columns)}")
    print(f"\n📊 Reviews per category:")
    print(df["category"].value_counts().to_string())
    print(f"\n📊 Rating distribution:")
    print(df["rating"].value_counts().sort_index().to_string())

    print(f"\n📋 Sample rows:")
    print(tabulate(
        df[["review_id", "product_name", "reviewer", "rating",
            "review_text"]].head(4).assign(
            review_text=df["review_text"].str[:60] + "..."
        ),
        headers="keys", tablefmt="rounded_outline", showindex=False
    ))

    return df


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — PRE-PROCESS
# Clean data, validate, trim, assign IDs
# ──────────────────────────────────────────────────────────────────────────────
def step2_preprocess(df):
    print("\n" + "═" * 65)
    print("  STEP 2 — Pre-Process the Data")
    print("═" * 65)

    before = len(df)

    # Drop rows with missing review text
    df = df.dropna(subset=["review_text"])

    # Remove duplicates
    df = df.drop_duplicates(subset=["review_id"])

    # Trim whitespace
    df["review_text"] = df["review_text"].str.strip()

    # Skip reviews that are too short to be meaningful
    df = df[df["review_text"].str.len() >= 10]

    # Trim very long reviews (keep first 400 chars) — saves tokens per request!
    df["review_text"] = df["review_text"].str[:400]

    after = len(df)

    print(f"\n  Before cleaning : {before} rows")
    print(f"  After cleaning  : {after} rows")
    print(f"  Dropped         : {before - after} rows")
    print(f"\n  ✅ Why trimming matters for Batching:")
    print(f"     Each request has its own context window.")
    print(f"     Trimming keeps each request small = lower cost per request.")
    print(f"     1000 small contexts << 1 giant context with all reviews.")

    return df.reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — BUILD BATCH REQUESTS
# One request per review — each is fully independent
# ──────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a sentiment analysis engine for e-commerce reviews.

Analyze the review and respond ONLY with a JSON object — no extra text, no markdown.

Format:
{
  "sentiment": "Positive" | "Negative" | "Neutral",
  "confidence": 0.0 to 1.0,
  "emotion": "satisfied" | "frustrated" | "disappointed" | "excited" | "indifferent",
  "key_issue": "one short phrase capturing the main point"
}"""


def step3_build_requests(df):
    print("\n" + "═" * 65)
    print("  STEP 3 — Build Batch Requests")
    print("═" * 65)

    requests = []
    for _, row in df.iterrows():
        requests.append({
            # custom_id = your anchor to map the result back to the original row
            "custom_id": f"review-{row['review_id']}",
            "params": {
                "model"    : MODEL,
                "max_tokens": MAX_TOKENS,
                "system"   : SYSTEM_PROMPT,
                "messages" : [
                    {
                        "role"   : "user",
                        "content": (
                            f"Product: {row['product_name']}\n"
                            f"Category: {row['category']}\n"
                            f"Review: {row['review_text']}"
                        )
                    }
                ]
            }
        })

    print(f"\n  Built {len(requests)} independent batch requests.")
    print(f"\n  📌 Key design decisions:")
    print(f"     custom_id  → 'review-R001' ... 'review-R020'")
    print(f"                  This is YOUR key to map result back to row")
    print(f"     max_tokens → {MAX_TOKENS} (small — we only need a JSON object back)")
    print(f"     model      → {MODEL} (fast + cheapest for classification)")
    print(f"\n  💡 Each request context = system_prompt + 1 review only.")
    print(f"     No other reviews bleed into another request's context.")

    print(f"\n  📋 Sample request structure:")
    sample = requests[0]
    print(f"     custom_id : {sample['custom_id']}")
    print(f"     model     : {sample['params']['model']}")
    print(f"     user msg  : {sample['params']['messages'][0]['content'][:120]}...")

    return requests


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — SUBMIT BATCH TO CLAUDE API
# ──────────────────────────────────────────────────────────────────────────────
def step4_submit_batch(requests):
    print("\n" + "═" * 65)
    print("  STEP 4 — Submit Batch to Claude API")
    print("═" * 65)

    print(f"\n  Submitting {len(requests)} requests as ONE batch call...")

    batch = client.messages.batches.create(requests=requests)

    print(f"\n  ✅ Batch submitted successfully!")
    print(f"     Batch ID  : {batch.id}")
    print(f"     Status    : {batch.processing_status}")
    print(f"     Created   : {batch.created_at}")
    print(f"     Expires   : {batch.expires_at}")
    print(f"     Requests  : {batch.request_counts.processing} queued")

    # Save batch_id so we can come back to it later
    with open(BATCH_IDS_PATH, "w") as f:
        json.dump([batch.id], f)
    print(f"\n  💾 Batch ID saved to {BATCH_IDS_PATH}")
    print(f"     (In production: save this and poll separately — don't block!)")

    return batch.id


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 — POLL BATCH STATUS
# Keep checking until status = "ended"
# ──────────────────────────────────────────────────────────────────────────────
def step5_poll_status(batch_id):
    print("\n" + "═" * 65)
    print("  STEP 5 — Poll Batch Status")
    print("═" * 65)

    print(f"\n  Polling every {POLL_INTERVAL_SECS}s until batch completes...")
    print(f"  Possible statuses: in_progress → ended")
    print()

    attempt = 1
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        counts = batch.request_counts
        ts = datetime.now().strftime("%H:%M:%S")

        print(f"  [{ts}] Attempt {attempt:>2} | Status: {batch.processing_status:<12} | "
              f"Processing: {counts.processing:<4} | "
              f"Succeeded: {counts.succeeded:<4} | "
              f"Errored: {counts.errored:<4}")

        if batch.processing_status == "ended":
            print(f"\n  ✅ Batch complete!")
            print(f"     Ended at   : {batch.ended_at}")
            print(f"     Succeeded  : {counts.succeeded}")
            print(f"     Errored    : {counts.errored}")
            print(f"     Expired    : {counts.expired}")
            print(f"     Canceled   : {counts.canceled}")
            return batch

        attempt += 1
        time.sleep(POLL_INTERVAL_SECS)


# ──────────────────────────────────────────────────────────────────────────────
# STEP 6 — COLLECT & PARSE RESULTS
# Stream results, parse JSON from each response
# ──────────────────────────────────────────────────────────────────────────────
def step6_collect_results(batch_id):
    print("\n" + "═" * 65)
    print("  STEP 6 — Collect & Parse Results")
    print("═" * 65)

    print(f"\n  Streaming results from batch {batch_id}...\n")

    parsed_results = {}
    raw_errors = []

    for result in client.messages.batches.results(batch_id):
        # Strip our prefix to get the original review_id
        review_id = result.custom_id.replace("review-", "")

        if result.result.type == "succeeded":
            raw_text = result.result.message.content[0].text.strip()
            try:
                data = json.loads(raw_text)
                parsed_results[review_id] = {
                    "sentiment"  : data.get("sentiment",   "Unknown"),
                    "confidence" : data.get("confidence",  0.0),
                    "emotion"    : data.get("emotion",     "unknown"),
                    "key_issue"  : data.get("key_issue",   ""),
                    "status"     : "ok"
                }
                emoji = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}.get(
                    data.get("sentiment"), "⚪"
                )
                print(f"  {emoji} {result.custom_id:<20} → "
                      f"{data.get('sentiment'):<10} "
                      f"(conf: {data.get('confidence', 0):.2f}) "
                      f"| {data.get('key_issue', '')[:45]}")

            except json.JSONDecodeError:
                parsed_results[review_id] = {"status": "parse_error", "raw": raw_text}
                raw_errors.append(review_id)
                print(f"  ⚠️  {result.custom_id} → JSON parse failed: {raw_text[:60]}")

        elif result.result.type == "errored":
            parsed_results[review_id] = {"status": "api_error"}
            print(f"  ❌ {result.custom_id} → API error")

        elif result.result.type == "expired":
            parsed_results[review_id] = {"status": "expired"}
            print(f"  ⏰ {result.custom_id} → Expired (retry needed)")

    print(f"\n  Total parsed  : {len(parsed_results)}")
    print(f"  Errors        : {len(raw_errors)}")

    return parsed_results


# ──────────────────────────────────────────────────────────────────────────────
# STEP 7 — COMPILE & MERGE RESULTS BACK TO DATASET
# ──────────────────────────────────────────────────────────────────────────────
def step7_compile_results(df, parsed_results):
    print("\n" + "═" * 65)
    print("  STEP 7 — Compile Results Back to Dataset")
    print("═" * 65)

    def get_field(review_id, field, default="MISSING"):
        return parsed_results.get(str(review_id), {}).get(field, default)

    df["sentiment"]   = df["review_id"].apply(lambda r: get_field(r, "sentiment"))
    df["confidence"]  = df["review_id"].apply(lambda r: get_field(r, "confidence", 0.0))
    df["emotion"]     = df["review_id"].apply(lambda r: get_field(r, "emotion"))
    df["key_issue"]   = df["review_id"].apply(lambda r: get_field(r, "key_issue"))
    df["batch_status"]= df["review_id"].apply(lambda r: get_field(r, "status"))

    # Save final output
    df.to_csv(RESULTS_PATH, index=False)
    print(f"\n  💾 Final dataset saved → {RESULTS_PATH}")

    # ── Summary Stats ──
    print(f"\n  📊 SENTIMENT BREAKDOWN")
    print(f"  {'─'*40}")
    sentiment_counts = df["sentiment"].value_counts()
    for sentiment, count in sentiment_counts.items():
        bar = "█" * count
        pct = count / len(df) * 100
        print(f"  {sentiment:<12} {bar:<25} {count:>2} ({pct:.0f}%)")

    print(f"\n  📊 SENTIMENT BY CATEGORY")
    print(f"  {'─'*40}")
    pivot = df.groupby(["category", "sentiment"]).size().unstack(fill_value=0)
    print(tabulate(pivot, headers="keys", tablefmt="rounded_outline"))

    print(f"\n  📊 HIGH CONFIDENCE RESULTS (conf ≥ 0.85)")
    print(f"  {'─'*40}")
    high_conf = df[df["confidence"] >= 0.85][
        ["review_id", "product_name", "sentiment", "confidence", "key_issue"]
    ].sort_values("confidence", ascending=False)
    print(tabulate(
        high_conf.assign(
            confidence=high_conf["confidence"].map("{:.2f}".format)
        ),
        headers="keys", tablefmt="rounded_outline", showindex=False
    ))

    print(f"\n  📋 FULL COMPILED RESULTS")
    print(f"  {'─'*40}")
    display_df = df[[
        "review_id", "product_name", "category",
        "rating", "sentiment", "confidence", "emotion", "key_issue"
    ]].copy()
    display_df["confidence"] = display_df["confidence"].map(
        lambda x: f"{float(x):.2f}" if x != "MISSING" else x
    )
    print(tabulate(display_df, headers="keys",
                   tablefmt="rounded_outline", showindex=False))

    return df


# ──────────────────────────────────────────────────────────────────────────────
# MAIN — Run the complete pipeline
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print()
    print("╔" + "═" * 63 + "╗")
    print("║  HANDS-ON LESSON: Batch Sentiment Analysis with Claude API  ║")
    print("╚" + "═" * 63 + "╝")
    print(f"  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Step 1 — Load
    df = step1_load_data()

    # Step 2 — Pre-process
    df = step2_preprocess(df)

    # Step 3 — Build requests
    requests = step3_build_requests(df)

    # Step 4 — Submit batch
    batch_id = step4_submit_batch(requests)

    # Step 5 — Poll until done
    step5_poll_status(batch_id)

    # Step 6 — Collect results
    parsed_results = step6_collect_results(batch_id)

    # Step 7 — Compile & save
    final_df = step7_compile_results(df, parsed_results)

    print("\n" + "═" * 65)
    print("  ✅ PIPELINE COMPLETE")
    print("═" * 65)
    print(f"  Input  : {DATASET_PATH}  ({len(df)} reviews)")
    print(f"  Output : {RESULTS_PATH} (with sentiment, confidence, emotion, key_issue)")
    print(f"  Batch  : {batch_id}")
    print(f"\n  KEY TAKEAWAYS FOR LESSON:")
    print(f"  1. Each review → own isolated request (no shared context)")
    print(f"  2. custom_id is the bridge between input and output")
    print(f"  3. 50% cost saving on top of smaller per-request context")
    print(f"  4. Fire-and-forget: submit → do other work → collect")
    print(f"  5. Always handle: succeeded / errored / expired results")
    print()


if __name__ == "__main__":
    main()
