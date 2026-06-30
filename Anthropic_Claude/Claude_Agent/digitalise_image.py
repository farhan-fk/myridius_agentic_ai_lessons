"""
===============================================================================
DOCUMENT DIGITIZER — IMAGE  (Anthropic Claude Vision)
===============================================================================

Extract structured data from an insurance claim image using Claude's
multimodal capability. No external vision API needed — Claude reads
images natively via base64-encoded content blocks.

Anthropic image format (differs from OpenAI):
  OpenAI:    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
  Anthropic: {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "..."}}

===============================================================================
"""

import os
import json
import base64
import mimetypes
import pandas as pd
from datetime import datetime
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

MODEL = "claude-haiku-4-5-20251001"


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def encode_image(image_path: str) -> str:
    """Encode image file to base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_media_type(image_path: str) -> str:
    """Detect MIME type from file extension."""
    mime, _ = mimetypes.guess_type(image_path)
    return mime if mime else "image/jpeg"


def get_completion_with_image(prompt: str, image_path: str) -> str:
    """
    Call Claude with an image using the Anthropic multimodal format.

    The image is passed as a base64-encoded content block alongside the
    text prompt. Claude reads both together in one API call.
    """
    base64_image = encode_image(image_path)
    media_type   = get_media_type(image_path)

    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        temperature=0,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type":       "base64",
                            "media_type": media_type,
                            "data":       base64_image
                        }
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]
    )

    return response.content[0].text


# ============================================================================
# EXTRACTION FUNCTION
# ============================================================================

def extract_claim_data(image_path: str, max_retries: int = 2) -> dict:
    """
    Extract structured data from a claim document image.
    Retries up to max_retries times if JSON parsing fails.

    Args:
        image_path  (str): Path to the claim image (.png / .jpg / .jpeg)
        max_retries (int): Max retry attempts on parse failure

    Returns:
        dict: Extracted claim data
    """
    prompt = """
Extract ALL information from this insurance claim document.

Return ONLY valid JSON with these exact fields (use null if not found):

{
  "insurance_company": "company name",
  "police_report_available": "YES/NO/null",
  "total_claim_amount": number,
  "injury_claim": number,
  "property_claim": number,
  "vehicle_claim": number,
  "vehicle_make": "text",
  "vehicle_model": "text",
  "vehicle_year": number,
  "extraction_timestamp": "ISO timestamp"
}

IMPORTANT:
- Extract text EXACTLY as shown
- Convert amounts to numbers (remove $, commas)
- Use null for missing fields
- Return only JSON, no extra text
"""

    previous_response = None

    for attempt in range(max_retries + 1):
        if previous_response:
            retry_prompt = (
                f"Your previous response was INVALID JSON.\n\n"
                f"PREVIOUS RESPONSE (INCORRECT):\n{previous_response}\n\n"
                f"Try again. Return ONLY valid JSON matching the schema. No markdown, no extra text."
            )
            print(f"  Retry attempt {attempt}/{max_retries}...")
            response_text = get_completion_with_image(retry_prompt, image_path)
        else:
            response_text = get_completion_with_image(prompt, image_path)

        try:
            cleaned = response_text.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]

            result = json.loads(cleaned.strip())

            required_fields = [
                "insurance_company", "police_report_available",
                "total_claim_amount", "injury_claim", "property_claim",
                "vehicle_claim", "vehicle_make", "vehicle_model",
                "vehicle_year", "extraction_timestamp"
            ]
            missing = [f for f in required_fields if f not in result]

            if missing and attempt < max_retries:
                print(f"  Missing fields: {missing}")
                previous_response = response_text
                continue

            if attempt > 0:
                print(f"  Success on retry {attempt}!")

            return result

        except json.JSONDecodeError as e:
            print(f"  JSON parse error: {e}")
            if attempt < max_retries:
                previous_response = response_text
            else:
                print(f"  All {max_retries + 1} attempts failed.")
                return {"error": "Parse failed after retries", "raw_response": response_text}


# ============================================================================
# EXCEL EXPORT
# ============================================================================

def export_to_excel(claims_data: list, output_file: str = "claims_extracted.xlsx"):
    """
    Export extracted claim data to Excel.
    Appends to existing file if present.
    """
    new_df = pd.DataFrame(claims_data)

    if os.path.exists(output_file):
        print(f"Found existing file: {output_file} — appending...")
        try:
            existing_df = pd.read_excel(output_file, sheet_name="Claims")
            df = pd.concat([existing_df, new_df], ignore_index=True)
            print(f"  Previous rows: {len(existing_df)} | New rows: {len(new_df)} | Total: {len(df)}")
        except Exception as e:
            print(f"  Could not read existing file ({e}) — creating fresh.")
            df = new_df
    else:
        print(f"Creating new file: {output_file}")
        df = new_df

    column_mapping = {
        "insurance_company":      "Insurance Company",
        "police_report_available":"Police Report",
        "total_claim_amount":     "Total Amount",
        "injury_claim":           "Injury Claim",
        "property_claim":         "Property Claim",
        "vehicle_claim":          "Vehicle Claim",
        "vehicle_make":           "Vehicle Make",
        "vehicle_model":          "Vehicle Model",
        "vehicle_year":           "Vehicle Year",
        "extraction_timestamp":   "Extracted On"
    }
    df = df.rename(columns=column_mapping)

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Claims", index=False)
        ws = writer.sheets["Claims"]

        from openpyxl.styles import Font, PatternFill
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")

        for col in ws.columns:
            max_len = max((len(str(cell.value)) for cell in col if cell.value), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 40)

    print(f"Excel saved: {output_file}  ({len(claims_data)} row(s))")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("DOCUMENT DIGITIZER — IMAGE  (Anthropic Claude)")
    print("="*70)

    # Auto-detect image
    image_file = None
    for name in ["sample_claim.png", "sample_claim.jpg", "sample_claim.jpeg",
                 "sample_claimM.png"]:
        candidate = os.path.join(os.path.dirname(__file__), name)
        if os.path.exists(candidate):
            image_file = candidate
            break

    if not image_file:
        print("\nNo claim image found.")
        print("Add a file named sample_claim.png/jpg to this folder.")
        exit(1)

    print(f"\nProcessing: {os.path.basename(image_file)}")
    extracted = extract_claim_data(image_file)

    print("\nExtracted Data:")
    print(json.dumps(extracted, indent=2))

    print("\nExporting to Excel...")
    export_to_excel(
        [extracted],
        output_file=os.path.join(os.path.dirname(__file__), "claims_extracted.xlsx")
    )

    print("\nDone! Check 'claims_extracted.xlsx'")
    print("="*70)
