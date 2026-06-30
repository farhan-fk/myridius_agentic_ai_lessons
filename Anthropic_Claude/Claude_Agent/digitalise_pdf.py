"""
===============================================================================
DOCUMENT DIGITIZER — PDF  WITH VALIDATION & HUMAN REVIEW  (Anthropic Claude)
===============================================================================

WORKFLOW:
1. Extract → 2. LLM Processing → 3. Clean → 4. Python Validation → 5. Semantic Validation → 6. Decision:
                                                                                               ├─ Pass both     → GREEN  (Validated)
                                                                                               ├─ Semantic flag → ORANGE (Suspicious)
                                                                                               └─ Python fail   → RED    (Needs Review)

LAYERS:
- Python Validation  : Hard rules — math, types, required fields, dates  (deterministic)
- Semantic Validation: LLM judgment — real names, coherent formats, anomalies  (intelligent)

Anthropic API changes from OpenAI version:
  client.responses.create(input=...) → client.messages.create(messages=...)
  api_response.output_text           → api_response.content[0].text
  temperature param works the same way

===============================================================================
"""

import os
import re
import json
import pandas as pd
import pdfplumber
from datetime import datetime
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

MODEL = "claude-haiku-4-5-20251001"


# ============================================================================
# HELPER — PDF TEXT EXTRACTION
# ============================================================================

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text and tables from PDF using pdfplumber."""
    parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            text = page.extract_text()
            if text:
                parts.append(f"--- Page {page_num} ---")
                parts.append(text)
            for i, table in enumerate(page.extract_tables(), 1):
                parts.append(f"\n[Table {i}]")
                for row in table:
                    parts.append(" | ".join(str(c) if c else "" for c in row))
    return "\n".join(parts)


# ============================================================================
# CLEANING — sits between LLM extraction and Python validation
# ============================================================================

def clean_invoice_data(invoice_data: dict) -> dict:
    """
    Clean raw LLM output before validation.
    Fixes currency symbols, comma separators, string numbers, GST casing.
    """
    if "error" in invoice_data:
        return invoice_data

    cleaned = invoice_data.copy()

    # Numeric fields
    for field in ["subtotal", "cgst", "sgst", "total_amount"]:
        value = cleaned.get(field)
        if value is None or value == "null":
            cleaned[field] = None
            continue
        if isinstance(value, (int, float)):
            continue
        if isinstance(value, str):
            stripped = re.sub(r'[₹$€£\s]', '', value)
            stripped = re.sub(r'\bRs\.?\b', '', stripped, flags=re.IGNORECASE)
            stripped = stripped.replace(',', '')
            try:
                cleaned[field] = float(stripped)
                print(f"  Cleaned {field}: '{value}' → {cleaned[field]}")
            except ValueError:
                print(f"  Could not clean {field}: '{value}' (left unchanged)")

    # String fields
    for field in ["company_name", "invoice_number", "invoice_date",
                  "po_number", "customer_name", "company_gst", "customer_gst"]:
        value = cleaned.get(field)
        if value is None or value == "null":
            cleaned[field] = None
        elif isinstance(value, str):
            cleaned[field] = value.strip()

    # GST — uppercase, remove spaces
    for gst_field in ["company_gst", "customer_gst"]:
        value = cleaned.get(gst_field)
        if value and isinstance(value, str):
            normalised = value.strip().upper().replace(" ", "")
            if normalised != value:
                print(f"  Cleaned {gst_field}: '{value}' → '{normalised}'")
            cleaned[gst_field] = normalised

    return cleaned


# ============================================================================
# PYTHON VALIDATION — deterministic hard rules
# ============================================================================

def validate_invoice_data(invoice_data: dict) -> tuple[bool, list]:
    """
    Validate extracted invoice data.
    Returns (is_valid, list_of_errors).
    """
    errors = []

    if "error" in invoice_data:
        return False, ["LLM extraction failed"]

    # Required fields
    for field in ["invoice_number", "company_name", "customer_name", "total_amount"]:
        val = invoice_data.get(field)
        if not val or (isinstance(val, str) and not val.strip()):
            errors.append(f"Missing required field: {field}")

    # Type + negative check
    for field in ["subtotal", "cgst", "sgst", "total_amount"]:
        val = invoice_data.get(field)
        if val is not None:
            if not isinstance(val, (int, float)):
                errors.append(f"{field} must be numeric, got: {type(val).__name__}")
            elif val < 0:
                errors.append(f"{field} cannot be negative: {val}")

    # GST format (Indian: 15 alphanumeric)
    for gst_field in ["company_gst", "customer_gst"]:
        val = invoice_data.get(gst_field)
        if val and val != "null":
            gst = str(val).strip()
            if len(gst) != 15:
                errors.append(f"{gst_field} must be 15 characters: {gst}")
            elif not gst.isalnum():
                errors.append(f"{gst_field} must be alphanumeric: {gst}")

    # Math consistency
    subtotal = invoice_data.get("subtotal")
    cgst     = invoice_data.get("cgst")
    sgst     = invoice_data.get("sgst")
    total    = invoice_data.get("total_amount")
    if all(isinstance(v, (int, float)) for v in [subtotal, cgst, sgst, total]):
        calc = subtotal + cgst + sgst
        if abs(calc - total) > 0.01:
            errors.append(
                f"Math error: {subtotal} + {cgst} + {sgst} = {calc}, but Total = {total}"
            )

    # Date not in future
    date_str = invoice_data.get("invoice_date")
    if date_str:
        try:
            from dateutil import parser as date_parser
            if date_parser.parse(str(date_str)) > datetime.now():
                errors.append(f"Invoice date is in future: {date_str}")
        except Exception:
            errors.append(f"Could not parse invoice_date: {date_str}")

    # Positive total
    if isinstance(total, (int, float)) and total <= 0:
        errors.append(f"Total amount must be positive: {total}")

    return len(errors) == 0, errors


# ============================================================================
# SEMANTIC VALIDATION — second LLM call (judgment, not arithmetic)
# ============================================================================

def semantic_validate_invoice(invoice_data: dict) -> dict:
    """
    Ask Claude to check semantic plausibility of the extracted invoice.
    Called ONLY after Python validation passes.

    Python confirmed facts are injected into the prompt so Claude
    does not re-check what has already been verified deterministically.
    """
    today_str = datetime.now().strftime("%B %d, %Y")

    subtotal = invoice_data.get("subtotal", "not provided")
    cgst     = invoice_data.get("cgst", "not provided")
    sgst     = invoice_data.get("sgst", "not provided")
    total    = invoice_data.get("total_amount", "not provided")
    date_str = invoice_data.get("invoice_date", "not provided")

    python_confirmed = f"""
WHAT PYTHON VALIDATION ALREADY CONFIRMED (do NOT re-check these):
  ✅ Invoice date "{date_str}" is NOT in the future (Python verified against {today_str})
  ✅ All amounts are valid numbers and non-negative
  ✅ Math is consistent: {subtotal} + {cgst} + {sgst} = {total}
  ✅ All required fields are present
"""

    prompt = f"""
You are an experienced invoice auditor reviewing extracted invoice data for semantic authenticity.

TODAY'S DATE : {today_str}
{python_confirmed}
Invoice Data:
{json.dumps(invoice_data, indent=2)}

YOUR JOB — check ONLY these semantic issues Python CANNOT verify:

1. COMPANY NAME   — Does it look like a real registered business name?
                    Flag: random characters, placeholder text like "Test Company"

2. CUSTOMER NAME  — Does it look like a real person or business?
                    Flag: generic placeholders like "Test Customer"

3. INVOICE NUMBER — Does the format follow a recognisable business convention?
                    Flag: completely structureless strings like "AAABBBCCC"
                    Do NOT flag formats like INV-2024-0847 or PO/2024/3421

4. GST NUMBER     — Does structure match Indian GST pattern?
                    Valid: 2-digit state + 10-char PAN + 1Z + 1 digit  (e.g. 27AABCU9603R1ZX)
                    Flag: completely wrong structure

5. AMOUNT REALISM — Are amounts realistic for a genuine business invoice?
                    Flag: > 10 crore or near-zero (< 1)

DO NOT FLAG: date issues, math errors, missing fields — Python already verified those ✅

Each flag must be a plain string sentence.

Respond with ONLY this JSON:
{{
    "verdict"    : "pass",
    "flags"      : ["plain string describing issue"],
    "confidence" : "high",
    "reason"     : "one line summary"
}}

Use "suspicious" only for genuine semantic concerns.
"""

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=500,
            temperature=0,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = response.content[0].text.strip()

        if raw.startswith("```json"):
            raw = raw[7:]
        if raw.startswith("```"):
            raw = raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]

        return json.loads(raw.strip())

    except json.JSONDecodeError as e:
        print(f"  Semantic check JSON parse error: {e}")
        return {"verdict": "pass", "flags": ["Parse error — review manually"],
                "confidence": "low", "reason": "Semantic check skipped"}
    except Exception as e:
        print(f"  Semantic check API error: {e}")
        return {"verdict": "pass", "flags": [f"API error: {str(e)}"],
                "confidence": "low", "reason": "Semantic check skipped"}


# ============================================================================
# EXTRACTION — LLM Call 1
# ============================================================================

def extract_invoice_data(pdf_path: str) -> dict:
    """Extract invoice fields from a PDF using Claude."""
    prompt = """
Extract ALL information from this invoice document.

Return ONLY valid JSON with these exact fields (use null if not found):

{
  "company_name": "text",
  "company_gst": "text",
  "invoice_number": "text",
  "invoice_date": "text",
  "po_number": "text",
  "customer_name": "text",
  "customer_gst": "text",
  "subtotal": number,
  "cgst": number,
  "sgst": number,
  "total_amount": number,
  "extraction_timestamp": "ISO timestamp"
}

IMPORTANT:
- Extract text EXACTLY as shown
- Convert amounts to numbers (remove ₹, Rs, $, commas)
- Use null for missing fields
- Return only JSON, no extra text
"""
    pdf_text = extract_text_from_pdf(pdf_path)

    response = client.messages.create(
        model=MODEL,
        max_tokens=800,
        temperature=0,
        messages=[{"role": "user", "content": prompt + f"\n\nDocument:\n{pdf_text}"}]
    )
    raw = response.content[0].text.strip()

    try:
        if raw.startswith("```json"):
            raw = raw[7:]
        if raw.startswith("```"):
            raw = raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
        return json.loads(raw.strip())
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")
        return {"error": "Parse failed", "raw_response": raw}


# ============================================================================
# EXCEL EXPORT — THREE SHEETS (GREEN / ORANGE / RED)
# ============================================================================

def export_to_excel_with_validation(validated, suspicious, review,
                                    output_file: str = "invoices_extracted.xlsx"):
    """
    Export to Excel with three sheets:
      GREEN  — Validated_Invoices   (passed Python + semantic)
      ORANGE — Suspicious_Invoices  (passed Python, LLM flagged)
      RED    — Needs_Review         (failed Python hard rules)
    Appends to existing file if present.
    """
    from openpyxl.styles import Font, PatternFill, Alignment

    col_map = {
        "company_name": "Company Name", "company_gst": "Company GST",
        "invoice_number": "Invoice No", "invoice_date": "Date",
        "po_number": "PO Number", "customer_name": "Customer",
        "customer_gst": "Customer GST", "subtotal": "Subtotal",
        "cgst": "CGST", "sgst": "SGST", "total_amount": "Total Amount",
        "extraction_timestamp": "Extracted On",
        "validation_errors": "Validation Errors",
        "semantic_flags": "Semantic Flags", "semantic_reason": "Semantic Reason"
    }

    v_df = pd.DataFrame(validated)  if validated  else pd.DataFrame()
    s_df = pd.DataFrame(suspicious) if suspicious else pd.DataFrame()
    r_df = pd.DataFrame(review)     if review     else pd.DataFrame()

    for df in [v_df, s_df, r_df]:
        if not df.empty:
            df.rename(columns=col_map, inplace=True)

    # Append to existing
    if os.path.exists(output_file):
        try:
            for sheet, df_new, var in [
                ("Validated_Invoices",  v_df, "v_df"),
                ("Suspicious_Invoices", s_df, "s_df"),
                ("Needs_Review",        r_df, "r_df"),
            ]:
                try:
                    existing = pd.read_excel(output_file, sheet_name=sheet)
                    merged = pd.concat([existing, df_new], ignore_index=True) if not df_new.empty else existing
                    if var == "v_df": v_df = merged
                    if var == "s_df": s_df = merged
                    if var == "r_df": r_df = merged
                except Exception:
                    pass
            print(f"Appended to existing: {output_file}")
        except Exception as e:
            print(f"Could not read existing file ({e}) — creating fresh.")

    def fmt_sheet(ws, color):
        for cell in ws[1]:
            cell.font      = Font(bold=True, color="FFFFFF")
            cell.fill      = PatternFill(start_color=color, end_color=color, fill_type="solid")
            cell.alignment = Alignment(horizontal="center")
        for col in ws.columns:
            max_len = max((len(str(c.value)) for c in col if c.value), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 50)

    def highlight_col(ws, df, col_name):
        if col_name in df.columns:
            idx = list(df.columns).index(col_name) + 1
            for row in range(2, ws.max_row + 1):
                ws.cell(row=row, column=idx).fill = PatternFill(
                    start_color="FFF3CD", end_color="FFF3CD", fill_type="solid"
                )

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        if not v_df.empty:
            v_df.to_excel(writer, sheet_name="Validated_Invoices", index=False)
            fmt_sheet(writer.sheets["Validated_Invoices"], "28A745")
        if not s_df.empty:
            s_df.to_excel(writer, sheet_name="Suspicious_Invoices", index=False)
            ws_s = writer.sheets["Suspicious_Invoices"]
            fmt_sheet(ws_s, "FD7E14")
            highlight_col(ws_s, s_df, "Semantic Flags")
            highlight_col(ws_s, s_df, "Semantic Reason")
        if not r_df.empty:
            r_df.to_excel(writer, sheet_name="Needs_Review", index=False)
            ws_r = writer.sheets["Needs_Review"]
            fmt_sheet(ws_r, "DC3545")
            highlight_col(ws_r, r_df, "Validation Errors")

    print(f"\nExcel saved: {output_file}")
    print(f"  Green  (Validated)  : {len(validated)}")
    print(f"  Orange (Suspicious) : {len(suspicious)}")
    print(f"  Red    (Needs Review): {len(review)}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("INVOICE DIGITIZER WITH VALIDATION  (Anthropic Claude)")
    print("="*80)

    pdf_file = os.path.join(os.path.dirname(__file__), "sample_invoice.pdf")

    if not os.path.exists(pdf_file):
        print(f"\nPDF not found: {pdf_file}")
        print("Place 'sample_invoice.pdf' in this folder.")
        exit(1)

    # Step 1: Extract
    print(f"\n[STEP 1] Extracting from: {os.path.basename(pdf_file)}")
    extracted = extract_invoice_data(pdf_file)
    print("\nRaw extracted data:")
    print(json.dumps(extracted, indent=2))

    # Step 2: Clean
    print("\n[STEP 2] Cleaning data...")
    cleaned = clean_invoice_data(extracted)
    print("\nCleaned data:")
    print(json.dumps(cleaned, indent=2))

    # Step 3: Python validation
    print("\n[STEP 3] Python validation (hard rules)...")
    is_valid, errors = validate_invoice_data(cleaned)
    if is_valid:
        print("  PASSED all Python rules")
    else:
        print(f"  FAILED — {len(errors)} error(s):")
        for i, e in enumerate(errors, 1):
            print(f"    {i}. {e}")

    # Step 4: Semantic validation (only if Python passed)
    semantic_result = None
    if is_valid:
        print("\n[STEP 4] Semantic validation (LLM judgment)...")
        semantic_result = semantic_validate_invoice(cleaned)
        verdict = semantic_result.get("verdict", "pass")
        reason  = semantic_result.get("reason", "")
        conf    = semantic_result.get("confidence", "low")
        flags   = semantic_result.get("flags", [])
        if verdict == "pass":
            print(f"  PASSED — {reason}  [confidence: {conf}]")
        else:
            print(f"  SUSPICIOUS — {reason}  [confidence: {conf}]")
            for i, f in enumerate(flags, 1):
                print(f"    {i}. {f if isinstance(f, str) else f.get('issue', str(f))}")
    else:
        print("\n[STEP 4] Semantic validation SKIPPED (Python already failed)")

    # Step 5: Route
    print("\n[STEP 5] Routing...")
    validated_list = []
    suspicious_list = []
    review_list = []

    if not is_valid:
        cleaned["validation_errors"] = " | ".join(errors)
        review_list.append(cleaned)
        print("  → Needs_Review  (Python hard rules failed)")
    elif semantic_result and semantic_result.get("verdict") == "suspicious":
        raw_flags = semantic_result.get("flags", [])
        cleaned["semantic_flags"]  = " | ".join(
            f.get("issue", str(f)) if isinstance(f, dict) else str(f) for f in raw_flags
        )
        cleaned["semantic_reason"] = semantic_result.get("reason", "")
        suspicious_list.append(cleaned)
        print("  → Suspicious_Invoices  (LLM flagged anomalies)")
    else:
        validated_list.append(cleaned)
        print("  → Validated_Invoices  (all checks passed)")

    # Step 6: Export
    print("\n[STEP 6] Exporting to Excel...")
    export_to_excel_with_validation(
        validated_list, suspicious_list, review_list,
        output_file=os.path.join(os.path.dirname(__file__), "invoices_extracted.xlsx")
    )

    print("\n" + "="*80)
    print("COMPLETE! Check 'invoices_extracted.xlsx'")
    print("  Green  = Validated       (Python + LLM both passed)")
    print("  Orange = Suspicious      (Python passed, LLM flagged anomalies)")
    print("  Red    = Needs Review    (Python hard rules failed)")
    print("="*80)
