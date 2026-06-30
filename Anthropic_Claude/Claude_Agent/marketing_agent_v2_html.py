#!/usr/bin/env python
# coding: utf-8

"""
Multi-Agent Marketing Campaign Pipeline  (Anthropic Claude)
============================================================

Agents:
  1. Market Research Agent  — Claude Haiku + Tool Use  (Tavily + product catalog)
  2. Graphic Designer Agent — Claude writes prompt/caption; OpenAI generates image
                              (Anthropic has no image generation API — OpenAI kept for this step only)
  3. Copywriter Agent       — Claude multimodal vision  (reads generated image)
  4. Packaging Agent        — Claude refines summary → assembles HTML executive report

Why OpenAI for images only:
  Claude is a text-in / text-out model. It can READ and ANALYSE images but cannot
  CREATE or GENERATE them. OpenAI's gpt-5-nano image_generation tool is used for
  that single step; everything else runs on Anthropic.
"""

# ================================
# IMPORTS
# ================================
import os
import sys
import json
import re
import base64
from datetime import datetime
from io import BytesIO
from dotenv import load_dotenv

import requests
from tavily import TavilyClient
from anthropic import Anthropic
from openai import OpenAI          # kept only for image generation
from PIL import Image

# ================================
# SETUP
# ================================
load_dotenv()

claude        = Anthropic()        # all reasoning, analysis, writing
openai_client = OpenAI()           # image generation only

CLAUDE_MODEL  = "claude-haiku-4-5-20251001"

session = requests.Session()
session.headers.update(
    {"User-Agent": "Marketing-Agent/1.0 (mailto:your.email@example.com)"}
)


# ================================
# TOOL 1: TAVILY SEARCH
# ================================

tavily_search_tool_schema = {
    "name": "tavily_search_tool",
    "description": "Performs general-purpose web search to discover current fashion trends and market insights.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search keywords for retrieving fashion and market trend information."
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results to return.",
            }
        },
        "required": ["query"]
    }
}

def tavily_search_tool(query: str, max_results: int = 5) -> str:
    """Perform web search using Tavily API."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return json.dumps([{"error": "TAVILY_API_KEY not found"}])
    try:
        api_base_url = os.getenv("DLAI_TAVILY_BASE_URL")
        tc = TavilyClient(api_key=api_key, api_base_url=api_base_url)
        response = tc.search(query=query, max_results=max_results, include_images=False)
        results = [
            {"title": r.get("title", ""), "content": r.get("content", ""), "url": r.get("url", "")}
            for r in response.get("results", [])
        ]
        return json.dumps(results)
    except Exception as e:
        return json.dumps([{"error": str(e)}])


# ================================
# TOOL 2: PRODUCT CATALOG
# ================================

SUNGLASSES_CATALOG = [
    {"id": "SG001", "name": "Aviator Classic Gold",      "style": "aviator",    "color": "gold",      "price": 149.99, "stock": 45},
    {"id": "SG002", "name": "Round Vintage Tortoise",    "style": "round",      "color": "tortoise",  "price": 129.99, "stock": 32},
    {"id": "SG003", "name": "Cat-Eye Bold Black",        "style": "cat-eye",    "color": "black",     "price": 139.99, "stock": 28},
    {"id": "SG004", "name": "Sport Wraparound Blue",     "style": "sport",      "color": "blue",      "price": 169.99, "stock": 50},
    {"id": "SG005", "name": "Square Minimalist Clear",   "style": "square",     "color": "clear",     "price": 119.99, "stock": 38},
    {"id": "SG006", "name": "Oversized Glam Rose Gold",  "style": "oversized",  "color": "rose-gold", "price": 159.99, "stock": 22},
    {"id": "SG007", "name": "Wayfarer Heritage Black",   "style": "wayfarer",   "color": "black",     "price": 134.99, "stock": 55},
    {"id": "SG008", "name": "Geometric Modern Silver",   "style": "geometric",  "color": "silver",    "price": 144.99, "stock": 30},
]

product_catalog_tool_schema = {
    "name": "product_catalog_tool",
    "description": "Returns the internal sunglasses product catalog with name, style, price, and stock.",
    "input_schema": {
        "type": "object",
        "properties": {},
        "required": []
    }
}

def product_catalog_tool() -> str:
    return json.dumps(SUNGLASSES_CATALOG, indent=2)


# ================================
# TOOL REGISTRY
# ================================

tool_impls = {
    "tavily_search_tool":    tavily_search_tool,
    "product_catalog_tool":  product_catalog_tool,
}


# ================================
# UTILITY FUNCTIONS
# ================================

def print_agent_header(agent_name: str, emoji: str = "🤖"):
    print("\n" + "="*70)
    print(f"{emoji}  {agent_name}")
    print("="*70)

def print_tool_call(tool_name: str, args: dict):
    print(f"\n  Calling: {tool_name}")
    print(f"  Args: {json.dumps(args, indent=4)}")

def print_result(content: str, truncate: int = 500):
    display = content[:truncate] + "..." if len(content) > truncate else content
    print(f"\nResult: {display}\n")


# ================================
# AGENT 1: MARKET RESEARCH AGENT
# ================================

def market_research_agent(max_iterations: int = 10) -> str:
    """
    Uses Claude tool calling to:
      1. Search Tavily for current sunglasses fashion trends
      2. Fetch the internal product catalog
      3. Match trends to specific products and write a research report
    """
    print_agent_header("Market Research Agent", "🕵️")

    today = datetime.now()
    current_date_str  = today.strftime("%Y-%m-%d")
    current_year      = today.year
    current_month     = today.month

    if current_month in [6, 7, 8]:
        season = "summer"
    elif current_month in [3, 4, 5]:
        season = "spring/summer"
    elif current_month in [9, 10, 11]:
        season = "fall/winter"
    else:
        season = "winter/spring"

    system_prompt = f"""You are a fashion market research agent preparing a {season} sunglasses campaign.

IMPORTANT — use the tools in this order:
1. Call tavily_search_tool with current trend queries
2. Call product_catalog_tool to see available products
3. Match CURRENT trends to specific catalog products

TODAY: {current_date_str}  |  SEASON: {season.upper()}

Your final response MUST include:
- Top 2-3 latest sunglasses trends (with styles, colors, features)
- Specific product recommendations with IDs (e.g. SG001)
- Clear reasoning why these products match current trends"""

    user_prompt = f"""Research the LATEST sunglasses fashion trends as of {current_date_str}.

Step 1: tavily_search_tool — search for:
  - "sunglasses fashion trends {current_year}"
  - "eyewear trends {season} {current_year}"

Step 2: product_catalog_tool — see our available products

Step 3: Match trends to products and write a detailed report."""

    tools    = [tavily_search_tool_schema, product_catalog_tool_schema]
    messages = [{"role": "user", "content": user_prompt}]

    for iteration in range(1, max_iterations + 1):
        print(f"\n  Iteration {iteration}")

        response = claude.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=2000,
            system=system_prompt,
            tools=tools,
            messages=messages
        )

        # Final answer
        if response.stop_reason == "end_turn":
            print("\n  Market research complete")
            final = next((b.text for b in response.content if hasattr(b, "text")), "")
            print_result(final)
            return final

        # Tool use
        if response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    print_tool_call(block.name, block.input)
                    fn = tool_impls.get(block.name)
                    try:
                        result = fn(**block.input) if block.input else fn()
                    except TypeError:
                        result = fn()
                    print("     Done")
                    tool_results.append({
                        "type":        "tool_result",
                        "tool_use_id": block.id,
                        "content":     result
                    })
            messages.append({"role": "user", "content": tool_results})

    return "Max iterations reached — no final answer"


# ================================
# AGENT 2: GRAPHIC DESIGNER AGENT
# ================================

def graphic_designer_agent(
    trend_insights: str,
    caption_style: str = "short punchy",
    image_model: str = "gpt-5-nano"
) -> dict:
    """
    Step A — Claude generates a detailed image prompt and caption.
    Step B — OpenAI generates the actual image  (Claude cannot create images).

    Returns dict with image_path, prompt, caption, model.
    """
    print_agent_header("Graphic Designer Agent", "🎨")

    # ── Step A: Claude writes the image prompt and caption ───────────────
    system_prompt = """You are a visual marketing assistant specialising in fashion photography.
Based on trend insights, create detailed prompts for image generation.

The image MUST feature sunglasses as the main subject. Always include:
- "sunglasses" in the prompt
- Specific style  (aviator, cat-eye, round, oversized, etc.)
- Summer setting  (beach, poolside, city summer)
- Lighting details  (golden hour, bright daylight, professional photography)"""

    user_prompt = f"""Trend insights:
{trend_insights}

Create a detailed image prompt and caption for a premium SUNGLASSES campaign.
- Prompt MUST clearly describe sunglasses as the focal point
- Include specific style and color from trends
- Add summer context and lifestyle elements
- Caption should be {caption_style} and compelling

Return ONLY valid JSON:
{{"prompt": "...", "caption": "..."}}"""

    print("\n  Claude generating image prompt and caption...")

    resp = claude.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=400,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}]
    )

    content = resp.content[0].text.strip()

    try:
        match  = re.search(r'\{.*\}', content, re.DOTALL)
        parsed = json.loads(match.group(0)) if match else {}
    except Exception:
        parsed = {}

    prompt  = parsed.get("prompt",  "Professional photograph of stylish sunglasses on a sunny beach, golden hour lighting")
    caption = parsed.get("caption", "Summer style redefined")

    print(f"\n  Prompt : {prompt[:100]}...")
    print(f"  Caption: {caption}")

    # Ensure "sunglasses" is in the prompt
    if "sunglasses" not in prompt.lower():
        prompt = f"Professional fashion photograph of stylish sunglasses. {prompt}"

    # ── Step B: OpenAI generates the image ──────────────────────────────
    print(f"\n  Generating image with {image_model} (OpenAI — Anthropic has no image generation API)...")

    try:
        image_response = openai_client.responses.create(
            model=image_model,
            input=prompt,
            tools=[{"type": "image_generation"}],
        )

        image_data = None
        if hasattr(image_response, "output"):
            for item in image_response.output:
                if hasattr(item, "type") and item.type == "image_generation_call":
                    image_data = getattr(item, "result", None)
                    break

        if not image_data:
            raise Exception("No image_generation_call found in response output")

        img_bytes  = base64.b64decode(image_data)
        img        = Image.open(BytesIO(img_bytes))
        timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_path = os.path.join(os.getcwd(), f"campaign_image_{timestamp}.png")
        img.save(image_path)

        print(f"\n  Image saved: {image_path}  ({img.size})")
        return {"image_path": image_path, "prompt": prompt, "caption": caption, "model": image_model}

    except Exception as e:
        print(f"\n  {image_model} failed: {e}")
        print("  Falling back to gpt-image-2...")
        try:
            ir = openai_client.images.generate(
                model="gpt-image-2",
                prompt=prompt,
                size="1024x1024",
                quality="high",
                n=1,
                response_format="b64_json"
            )
            img_bytes  = base64.b64decode(ir.data[0].b64_json)
            img        = Image.open(BytesIO(img_bytes))
            timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_path = os.path.join(os.getcwd(), f"campaign_image_fallback_{timestamp}.png")
            img.save(image_path)
            print(f"\n  Fallback image saved: {image_path}")
            return {"image_path": image_path, "prompt": prompt, "caption": caption, "model": "gpt-image-2 (fallback)"}

        except Exception as fe:
            print(f"\n  Fallback also failed: {fe}")
            return {"image_path": None, "prompt": prompt, "caption": caption, "model": image_model, "error": str(e)}


# ================================
# AGENT 3: COPYWRITER AGENT
# ================================

def copywriter_agent(image_path: str, trend_summary: str) -> dict:
    """
    Claude analyses the generated campaign image (multimodal vision) and
    writes a compelling marketing quote with justification.
    """
    print_agent_header("Copywriter Agent", "✍️")

    if not image_path or not os.path.exists(image_path):
        print(f"  Image not found: {image_path}")
        return {
            "quote": "Summer style redefined",
            "justification": "Image not available for analysis",
            "image_path": image_path
        }

    print(f"\n  Loading image: {image_path}")

    with open(image_path, "rb") as f:
        b64_img = base64.b64encode(f.read()).decode("utf-8")

    system_prompt = """You are an expert copywriter specialising in luxury fashion marketing.
Analyse the campaign image and trend data to craft the perfect marketing message.
Respond with elegant, sophisticated language suited for a premium audience."""

    user_text = f"""Analyse this campaign image and the market trends below to create a compelling marketing quote.

Trend summary:
\"\"\"{trend_summary}\"\"\"

Return ONLY valid JSON:
{{
  "quote": "A sophisticated campaign phrase — 8 to 12 words maximum",
  "justification": "Why this quote matches the image and trends (2-3 sentences)"
}}

The quote should evoke luxury, style, and the summer lifestyle."""

    print("\n  Claude analysing image with multimodal vision...")

    response = claude.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=400,
        system=system_prompt,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type":       "base64",
                            "media_type": "image/png",
                            "data":       b64_img
                        }
                    },
                    {
                        "type": "text",
                        "text": user_text
                    }
                ]
            }
        ]
    )

    content = response.content[0].text.strip()

    try:
        match  = re.search(r'\{.*\}', content, re.DOTALL)
        parsed = json.loads(match.group(0)) if match else {}
    except Exception:
        parsed = {}

    parsed.setdefault("quote",         "See the world in style")
    parsed.setdefault("justification", "Premium eyewear for the summer lifestyle")
    parsed["image_path"] = image_path

    print(f"\n  Quote         : {parsed['quote']}")
    print(f"  Justification : {parsed['justification'][:80]}...")
    return parsed


# ================================
# AGENT 4: PACKAGING AGENT  (HTML Report)
# ================================

def packaging_agent(
    trend_summary: str,
    image_path: str,
    quote: str,
    justification: str
) -> str:
    """
    Claude refines the trend summary for C-suite readability, then assembles
    a self-contained HTML executive report with the embedded campaign image.
    """
    print_agent_header("Packaging Agent (HTML Report)", "📦")

    # ── Claude beautifies the trend summary ─────────────────────────────
    print("\n  Refining trend summary for executive audience...")

    resp = claude.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=1000,
        system=(
            "You are an elite marketing communication expert writing polished campaign "
            "summaries for C-suite executives. Use <strong> for emphasis and "
            "<ul><li> for structured lists. Keep it clear, compelling, and decision-ready."
        ),
        messages=[{
            "role": "user",
            "content": f"Transform this trend summary into an executive-ready HTML brief:\n\n\"\"\"{trend_summary.strip()}\"\"\""
        }]
    )

    beautified_summary = resp.content[0].text.strip()
    print("  Summary refined")

    # ── Encode image as base64 for self-contained HTML ───────────────────
    print("\n  Encoding image for HTML embedding...")

    image_base64 = ""
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")
        print(f"  Image encoded ({len(image_base64)//1024} KB base64)")
    else:
        print(f"  Image not found — report will render without image")

    # ── Build HTML ───────────────────────────────────────────────────────
    timestamp   = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_path = os.path.join(os.getcwd(), f"campaign_summary_{timestamp}.html")

    img_tag = (
        f'<img src="data:image/png;base64,{image_base64}" alt="Campaign Image" class="campaign-image">'
        if image_base64
        else '<p style="color:#999;text-align:center;padding:20px;">Image not available</p>'
    )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Summer Sunglasses Campaign - Executive Summary</title>
    <style>
        * {{ margin:0; padding:0; box-sizing:border-box; }}
        html {{ scroll-behavior:smooth; }}
        body {{
            font-family:'Segoe UI',Tahoma,Geneva,Verdana,sans-serif;
            background:linear-gradient(135deg,#667eea 0%,#764ba2 100%);
            padding:20px; line-height:1.6; color:#333;
        }}
        .container {{
            max-width:1000px; margin:0 auto; background:white;
            border-radius:25px; box-shadow:0 30px 80px rgba(0,0,0,0.35);
            overflow:hidden; animation:slideIn 0.6s ease-out;
        }}
        @keyframes slideIn {{ from {{ opacity:0; transform:translateY(20px); }} to {{ opacity:1; transform:translateY(0); }} }}
        .header {{
            background:linear-gradient(135deg,#f093fb 0%,#f5576c 100%);
            padding:70px 40px; text-align:center; color:white; position:relative; overflow:hidden;
        }}
        .header::before {{
            content:''; position:absolute; top:0; left:0; right:0; bottom:0;
            background:radial-gradient(circle at 20% 50%,rgba(255,255,255,0.1) 0%,transparent 50%);
            pointer-events:none;
        }}
        .header-content {{ position:relative; z-index:1; }}
        .header h1 {{ font-size:3.2em; margin-bottom:10px; text-shadow:2px 4px 8px rgba(0,0,0,0.2); font-weight:700; }}
        .header .subtitle {{ font-size:1.3em; opacity:0.95; font-weight:300; letter-spacing:1px; }}
        .content {{ padding:60px 50px; background:#fafbfc; }}
        .section {{ margin-bottom:60px; animation:fadeIn 0.8s ease-out; }}
        @keyframes fadeIn {{ from {{ opacity:0; }} to {{ opacity:1; }} }}
        .section-title {{
            font-size:2.2em; color:#667eea; margin-bottom:25px; padding-bottom:15px;
            border-bottom:4px solid #f093fb; display:inline-block; font-weight:600;
        }}
        .visual-section {{
            text-align:center;
            background:linear-gradient(135deg,#f5f7fa 0%,#c3cfe2 100%);
            padding:45px; border-radius:20px; box-shadow:inset 0 0 30px rgba(0,0,0,0.05); margin-top:20px;
        }}
        .campaign-image {{
            max-width:100%; width:100%; height:auto; max-height:600px; object-fit:contain;
            border-radius:20px; box-shadow:0 20px 60px rgba(0,0,0,0.25);
            transition:all 0.4s cubic-bezier(0.175,0.885,0.32,1.275);
        }}
        .campaign-image:hover {{ transform:scale(1.03); box-shadow:0 30px 80px rgba(0,0,0,0.35); }}
        .quote-section {{
            background:linear-gradient(135deg,#a8edea 0%,#fed6e3 100%);
            padding:60px 50px; border-radius:20px; text-align:center; margin:50px 0;
            box-shadow:0 15px 50px rgba(0,0,0,0.15); position:relative; overflow:hidden;
        }}
        .quote {{
            font-size:2.2em; font-weight:700; color:#333; font-style:italic;
            margin:20px 0; line-height:1.5;
        }}
        .quote::before {{ content:'"'; font-size:2em; color:#667eea; margin-right:5px; }}
        .quote::after  {{ content:'"'; font-size:2em; color:#667eea; margin-left:5px; }}
        .trends-insights {{
            background:white; padding:40px; border-radius:20px;
            border-left:6px solid #667eea; box-shadow:0 10px 40px rgba(0,0,0,0.1);
            margin-top:20px; line-height:1.9;
        }}
        .trends-insights strong {{ color:#f5576c; display:block; margin-top:20px; margin-bottom:10px; font-size:1.1em; }}
        .trends-insights ul {{ padding-left:25px; margin:15px 0; }}
        .trends-insights li {{ margin:12px 0; line-height:1.7; }}
        .justification-box {{
            background:linear-gradient(135deg,#e0c3fc 0%,#8ec5fc 100%);
            padding:45px; border-radius:20px; border-left:6px solid #667eea;
            font-size:1.05em; line-height:1.9; color:#333;
            box-shadow:0 15px 50px rgba(0,0,0,0.1); margin-top:20px;
        }}
        .justification-box h3 {{ color:#667eea; margin-bottom:15px; font-size:1.4em; }}
        .footer {{
            background:linear-gradient(135deg,#2c3e50 0%,#34495e 100%);
            color:white; padding:40px; text-align:center; font-size:0.95em;
        }}
        .footer .timestamp {{ opacity:0.85; margin-top:15px; font-size:0.9em; border-top:1px solid rgba(255,255,255,0.2); padding-top:15px; }}
        @media (max-width:768px) {{
            .header h1 {{ font-size:2.2em; }}
            .quote {{ font-size:1.6em; }}
            .content {{ padding:30px 20px; }}
            .section-title {{ font-size:1.6em; }}
            .header {{ padding:50px 20px; }}
            .campaign-image {{ max-height:400px; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="header-content">
                <h1>🕶️ Summer Sunglasses Campaign</h1>
                <div class="subtitle">Executive Marketing Report</div>
            </div>
        </div>
        <div class="content">
            <div class="section">
                <h2 class="section-title">🎯 Campaign Visual</h2>
                <div class="visual-section">{img_tag}</div>
            </div>
            <div class="section">
                <h2 class="section-title">💡 Campaign Message</h2>
                <div class="quote-section">
                    <div class="quote">{quote.strip()}</div>
                </div>
            </div>
            <div class="section">
                <h2 class="section-title">📊 Market Trend Insights</h2>
                <div class="trends-insights">{beautified_summary}</div>
            </div>
            <div class="section">
                <h2 class="section-title">✅ Strategic Rationale</h2>
                <div class="justification-box">
                    <h3>Why This Quote Works</h3>
                    <p>{justification.strip()}</p>
                </div>
            </div>
        </div>
        <div class="footer">
            <div>Marketing Campaign Report | Professional Analytics Division</div>
            <div class="timestamp">Generated on {datetime.now().strftime('%B %d, %Y at %I:%M:%S %p')}</div>
        </div>
    </div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"\n  HTML report saved : {output_path}")
    print(f"  File size         : {len(html_content)//1024} KB")
    print(f"  Image embedded    : {'YES' if image_base64 else 'NO'}")
    return output_path


# ================================
# PIPELINE ORCHESTRATION
# ================================

def run_sunglasses_campaign_pipeline() -> dict:
    """Run the complete 4-agent marketing campaign pipeline."""

    print("\n" + "="*70)
    print("  SUMMER SUNGLASSES CAMPAIGN PIPELINE")
    print("  Powered by Anthropic Claude  (image generation via OpenAI)")
    print("="*70)
    print(f"\n  Working directory : {os.getcwd()}")
    print(f"  Started           : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    start_time = datetime.now()

    # ── Step 1: Market Research ──────────────────────────────────────────
    print("\n STEP 1: Market Research")
    trend_summary = market_research_agent()

    if not trend_summary or "max iterations" in trend_summary.lower():
        print("\n  Market research incomplete — using fallback trend data")
        trend_summary = """
**Summer Sunglasses Trends:**

1. **Retro Aviators**: Classic aviator styles returning with modern twists.
   Gold and silver frames popular for versatility and timeless appeal.

2. **Oversized Frames**: Bold cat-eye and geometric shapes trending heavily.
   Statement pieces with excellent sun protection.

3. **Sustainable Materials**: Eco-friendly frames gaining traction among
   environmentally conscious luxury consumers.

**Product Recommendations:**
- SG001 (Aviator Classic Gold)     — matches retro aviator trend  $149.99  Stock: 45
- SG006 (Oversized Glam Rose Gold) — matches oversized trend       $159.99  Stock: 22
- SG003 (Cat-Eye Bold Black)       — statement oversized piece     $139.99  Stock: 28
"""

    # ── Step 2: Visual Design ────────────────────────────────────────────
    print("\n STEP 2: Visual Design")
    visual_result = graphic_designer_agent(trend_insights=trend_summary)
    image_path    = visual_result.get("image_path")

    if not image_path or not os.path.exists(image_path):
        print("\n  Image generation failed — creating placeholder")
        try:
            from PIL import ImageDraw
            img  = Image.new("RGB", (1024, 1024), color=(240, 150, 160))
            draw = ImageDraw.Draw(img)
            draw.text((400, 480), "Campaign Image", fill=(255, 255, 255))
            image_path = os.path.join(os.getcwd(), "placeholder_campaign.png")
            img.save(image_path)
            print(f"  Placeholder saved: {image_path}")
        except Exception as e:
            print(f"  Could not create placeholder: {e}")
            image_path = None

    # ── Step 3: Copywriting ──────────────────────────────────────────────
    print("\n STEP 3: Copywriting")
    if image_path:
        quote_result = copywriter_agent(image_path=image_path, trend_summary=trend_summary)
    else:
        quote_result = {"quote": "Summer style redefined", "justification": "Image unavailable"}

    quote         = quote_result.get("quote", "Summer style")
    justification = quote_result.get("justification", "")

    # ── Step 4: Packaging ────────────────────────────────────────────────
    print("\n STEP 4: HTML Report")
    html_path = packaging_agent(
        trend_summary=trend_summary,
        image_path=image_path or "",
        quote=quote,
        justification=justification
    )

    duration = (datetime.now() - start_time).total_seconds()

    print("\n" + "="*70)
    print("  PIPELINE COMPLETE")
    print("="*70)
    print(f"  Market Research : Done")
    print(f"  Image           : {image_path or 'Not generated'}")
    print(f"  Campaign Quote  : {quote}")
    print(f"  HTML Report     : {html_path}")
    print(f"  Total Time      : {duration:.2f} seconds")
    print("="*70 + "\n")
    print("  Open the HTML file in your browser to view the report.")

    return {
        "trend_summary": trend_summary,
        "visual":        visual_result,
        "quote":         quote_result,
        "html_path":     html_path,
        "execution_time":duration
    }


# ================================
# ENTRY POINT
# ================================

if __name__ == "__main__":
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

    results = run_sunglasses_campaign_pipeline()
