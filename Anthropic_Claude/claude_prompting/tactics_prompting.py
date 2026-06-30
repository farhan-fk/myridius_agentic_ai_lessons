# Prompting Principle 1: Write clear and specific instructions
# (Not necessarily short — longer prompts give more context and yield better responses)
#
# Tactics covered:
#   1. Use delimiters to separate instructions from content
#   2. Ask for structured output (JSON)
#   3. Ask the model to check whether conditions are met
#   4. Few-shot prompting (commented — uncomment to explore)

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

def get_completion(prompt, model="claude-haiku-4-5-20251001"):
    response = client.messages.create(
        model=model,
        max_tokens=600,
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text


# ─────────────────────────────────────────────────────────────────────────────
# Tactic 1: Use delimiters to clearly separate instructions from content
# ─────────────────────────────────────────────────────────────────────────────
# Delimiters tell the model exactly where your instruction ends and the
# content to be processed begins. Without them, the model may treat part
# of your content as an instruction (prompt injection risk).
#
# Common delimiters:
#   Triple backticks: ```
#   Triple quotes:    """
#   XML tags:         <transcript> </transcript>
#   Triple dashes:    ---
#
# Use case: Meeting Transcript Summarizer

meeting_transcript = """
Attendees: Sarah (Product Manager), Dev (Engineering Lead), Priya (Designer), Marcus (QA Lead)
Date: November 14, 2024

Sarah: Alright everyone, let's get started. Main agenda today — Q4 release planning and
the onboarding redesign. Dev, where are we with the backend API changes?

Dev: So the authentication refactor is done, merged yesterday. The new dashboard endpoints
are about 70% complete. I'd say we need another 8–10 days to be fully code-complete. The
main blocker right now is the user permissions model — we need a decision on whether guest
users get read-only access or no access at all.

Sarah: Good point. I'll send a Slack message to the product stakeholders today and get that
decision by EOD tomorrow. Let's not block Dev's team on that.

Priya: From the design side, the new onboarding flow mockups are ready. I shared them in
Figma yesterday — link is in the team channel. I just need 30 minutes with Dev to walk
through the micro-interaction specs before his team starts implementation.

Dev: Sure, let's do that Thursday morning — I'll send a calendar invite.

Sarah: Great. Marcus, what's the QA situation looking like?

Marcus: We're fine on capacity. I do want to flag one thing though — we haven't done any
performance testing on the new dashboard endpoints yet. If Dev's team can get me a staging
build by November 22nd, we'll have enough time to run load tests before the release freeze
on the 29th. If it slips past the 22nd, we'll be cutting it very close.

Dev: November 22nd is tight but doable. I'll make it a priority.

Sarah: Let's lock that in. Dev — staging build to Marcus by November 22nd. Anything else
before we wrap up?

Priya: Just a reminder — the updated brand guidelines drop next Monday. Some of the new
button styles may affect the onboarding screens. I'll review and flag anything that needs
a quick design update.

Sarah: Perfect. I'll schedule a 15-minute check-in next Wednesday to review any changes
from the brand update. Okay, I think we're good. I'll send out the notes.
"""

prompt = f"""
Summarize the meeting transcript delimited by triple backticks.

Your summary must include:
- Key decisions made
- Action items (owner + deadline if mentioned)
- Open blockers or risks

Format clearly with bullet points under each section. Be concise.

```{meeting_transcript}```
"""

response = get_completion(prompt)
print("TACTIC 1 — MEETING SUMMARY:")
print(response)
print("\n" + "="*70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Tactic 2: Ask for structured output
# ─────────────────────────────────────────────────────────────────────────────
# JSON output can be directly saved to project management tools, databases,
# or dashboards. Eliminates manual data entry and enables automation.
#
# Use case: Extract structured project status from a manager's update email

status_email = """
From: Rohan Verma <rohan.verma@company.com>
To: leadership@company.com
Subject: Weekly Project Update — Customer Portal v2.0

Hi team,

Quick update on the Customer Portal v2.0 project for this week.

We're currently at about 65% overall completion. The frontend UI is fully done and
handed off to QA. Backend integration is the active workstream right now — we finished
the payment gateway module on Tuesday but the notifications service is running 3 days
behind schedule due to a third-party API issue with our SMS provider.

On the risk side, the SMS provider delay could push our go-live from December 10th to
December 13th if not resolved by Monday. I've already escalated to the vendor and
expect a response today.

Action items this week:
- Ananya to complete QA test cases for payment module by Nov 18
- Rohan to follow up with SMS vendor and confirm fix ETA by Nov 15
- David to prepare deployment runbook draft by Nov 20

Overall confidence level: Medium. Project is on track if the SMS issue resolves by
early next week.

Regards,
Rohan
"""

prompt = f"""
Extract the key information from the project status email and return it as JSON \
with the following fields:
- project_name: string
- completion_percentage: integer
- overall_status: string (choose: "On Track" or "At Risk" or "Delayed")
- confidence_level: string (choose: "High" or "Medium" or "Low")
- active_risk: string (one sentence describing the main risk, or "None")
- go_live_date: string
- action_items: array of objects, each with "owner", "task", and "due_date" fields

Return only valid JSON, no additional text.

```{status_email}```
"""

response = get_completion(prompt)
print("TACTIC 2 — STRUCTURED PROJECT STATUS:")
print(response)
print("\n" + "="*70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Tactic 3: Ask the model to check whether conditions are met
# ─────────────────────────────────────────────────────────────────────────────
# The model evaluates multiple conditions and routes to the right outcome:
#   Condition met → approve / proceed
#   Partially met → flag for review
#   Not met → reject / escalate
#
# Use case: Employee Expense Reimbursement Policy Checker

expense_policy = """
{
  "policies": [
    {"category": "Travel (flights, train, taxi)",   "limit_inr": 15000, "receipt_required": true,  "manager_approval": false},
    {"category": "Accommodation",                   "limit_inr": 8000,  "receipt_required": true,  "manager_approval": false},
    {"category": "Business Meals",                  "limit_inr": 2000,  "receipt_required": true,  "manager_approval": false},
    {"category": "Training and Courses",            "limit_inr": 20000, "receipt_required": true,  "manager_approval": true},
    {"category": "Equipment and Peripherals",       "limit_inr": 10000, "receipt_required": true,  "manager_approval": true},
    {"category": "Internet and Phone Bills",        "limit_inr": 1500,  "receipt_required": false, "manager_approval": false}
  ]
}
"""

expense_request = """
Employee: Kavya Nair
Department: Data Analytics
Expense Category: Training and Courses
Amount: INR 18,500
Description: Python for Data Science — Coursera Professional Certificate (6-month subscription)
Receipt Attached: Yes
Manager Approval Email: Not attached
"""

prompt = f"""
You are an expense reimbursement checking system.

You will be provided with:
1) The company expense reimbursement policy
2) An employee expense claim

Your task:
- Check if the claimed amount is within the policy limit for that category
- Check if all required documents are attached (receipt, manager approval if needed)
- If all conditions met: Approve the claim
- If amount exceeds limit but documents are present: Flag for CFO review
- If required documents are missing: Reject with a clear reason

Respond in this format:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXPENSE CLAIM DECISION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Employee: <name>
Category: <category>
Amount Claimed: <amount>
Policy Limit: <limit>
Status: <APPROVED / FLAGGED FOR REVIEW / REJECTED>
Reason: <clear explanation>
Next Steps: <what the employee or approver should do>
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

--- EXPENSE POLICY ---
{expense_policy}

--- EXPENSE CLAIM ---
{expense_request}
"""

response = get_completion(prompt)
print("TACTIC 3 — EXPENSE CLAIM DECISION:")
print(response)
print("\n" + "="*70 + "\n")


# # ─────────────────────────────────────────────────────────────────────────────
# # Tactic 4: Few-shot prompting
# # ─────────────────────────────────────────────────────────────────────────────
# # Few-shot examples teach the model domain-specific rules that general
# # language understanding alone would get wrong.
# #
# # Use case: Workplace email tone classifier
# #
# # WHY FEW-SHOT MATTERS:
# # WITHOUT: Model reads "just checking in" as polite → NEUTRAL or POSITIVE
# # WITH:    Model learns "as per my previous email" = passive-aggressive → NEGATIVE
# # The examples override generic sentiment with professional communication norms.

# prompt = """
# You are classifying the tone of workplace emails for a communication coaching tool.

# In professional communication, tone classification has SPECIFIC RULES:
# - "As per my previous email" signals passive aggression — ALWAYS NEGATIVE
# - "Just wanted to follow up again" after no response — ALWAYS NEGATIVE
# - "Please find attached" with no context — NEUTRAL (informational)
# - "Happy to jump on a call" — ALWAYS POSITIVE (proactive and collaborative)
# - Exclamation marks alone do NOT make an email positive if the content is a complaint

# Classify the tone as: POSITIVE, NEGATIVE, or NEUTRAL

# <example_1>
# Email: "Hi team, happy to share that the Q3 report is ready! Great effort from everyone."
# Tone: POSITIVE
# Reason: Genuine appreciation and good news delivery
# </example_1>

# <example_2>
# Email: "As per my previous email sent on Monday, I'm still waiting for the data files."
# Tone: NEGATIVE
# Reason: "As per my previous email" signals frustration and passive aggression
# </example_2>

# <example_3>
# Email: "Please find attached the updated project plan for your review."
# Tone: NEUTRAL
# Reason: Straightforward informational message, no sentiment expressed
# </example_3>

# <example_4>
# Email: "I'm happy to jump on a 15-minute call this week to walk you through the changes."
# Tone: POSITIVE
# Reason: Proactive offer to help, collaborative in nature
# </example_4>

# <example_5>
# Email: "Just following up again on the approval — this is the third time I'm asking!"
# Tone: NEGATIVE
# Reason: Explicit frustration over repeated follow-ups
# </example_5>

# Now classify this email:
# Email: "Just wanted to follow up again on the budget sheet I shared last week.
#         I know everyone is busy but we really do need this before the deadline!"
# """

# response = get_completion(prompt)
# print("\n" + "="*60)
# print("WITH FEW-SHOT EXAMPLES (Professional norms aware)")
# print("="*60)
# print(response)


# # Without few-shot — generic sentiment
# prompt_without_examples = """
# Classify the tone of this workplace email as: POSITIVE, NEGATIVE, or NEUTRAL

# Email: "Just wanted to follow up again on the budget sheet I shared last week.
#         I know everyone is busy but we really do need this before the deadline!"

# Tone:
# """

# response_no_examples = get_completion(prompt_without_examples)
# print("\n" + "="*60)
# print("WITHOUT FEW-SHOT EXAMPLES (Generic sentiment)")
# print("="*60)
# print(response_no_examples)

# # Key takeaway:
# # WITHOUT few-shot: "I know everyone is busy" reads as understanding → NEUTRAL
# # WITH few-shot:    "following up again" after no response is passive-aggressive → NEGATIVE
# # Few-shot teaches professional norms the model wouldn't infer from tone alone.
