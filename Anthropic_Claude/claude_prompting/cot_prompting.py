# Principle 2: Give the model time to think
# Chain-of-Thought (CoT) prompting and self-evaluation
#
# Real-world use case: Automated Customer Call Quality Analysis for EXL Services
#
# Business Value:
# - Analyze 1000+ daily client service calls automatically
# - Identify high-priority escalations requiring immediate action
# - Track sentiment trends across clients/agents/time periods
# - Reduce manual QA workload by 80%
# - Catch poor interactions early for agent coaching
#
# Without CoT: Model may rush to judgment and misclassify urgency or miss escalation needs
# With CoT:    Model reasons through each aspect systematically, producing better analysis

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
client = Anthropic()

MODEL = "claude-haiku-4-5-20251001"

def get_completion(prompt):
    response = client.messages.create(
        model=MODEL,
        max_tokens=1500,
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text


# ============================================================================
# PART 1: Simple Chain-of-Thought Introduction
# ============================================================================
print("="*70)
print("PART 1: SIMPLE CHAIN-OF-THOUGHT DEMONSTRATION")
print("="*70)

simple_call = """
Agent: EXL Services helpline, how can I help?
Customer: My insurance claim CL-2024-8821 has been pending for 5 days!
Agent: Let me check... it's on hold for additional documentation review.
Customer: This is completely unacceptable! I need it resolved today!
"""

simple_cot_prompt = f"""
Analyze this customer service call and classify it.

Follow these steps:
1. Identify the customer's main issue
2. Assess the customer's emotional state
3. Determine urgency level (low/medium/high)
4. Decide if escalation is needed

Show your reasoning for each step, then provide final classification.

Call transcript:
{simple_call}

Provide output as:
REASONING:
Step 1 - Issue: [your analysis]
Step 2 - Emotion: [your analysis]
Step 3 - Urgency: [your analysis]
Step 4 - Escalation: [your analysis]

FINAL CLASSIFICATION:
- Issue Type: [complaint/inquiry/request]
- Urgency: [low/medium/high]
- Escalation Needed: [yes/no]
"""

response = get_completion(simple_cot_prompt)
print("\n📋 SIMPLE CALL ANALYSIS (With Chain-of-Thought):")
print(response)
print("\n" + "="*70 + "\n")


# ============================================================================
# PART 2: Enterprise Chain-of-Thought Application
# ============================================================================
print("="*70)
print("PART 2: ENTERPRISE-GRADE CALL ANALYSIS")
print("="*70)

detailed_call_transcript = """\
Agent: Thank you for calling EXL Revenue Cycle Management, this is Priya. How may I help you today?
Customer: I'm honestly very frustrated! A batch of 150 claims we submitted two weeks ago has been rejected, and no one has given us any reason why!
Agent: I'm sorry to hear that. Could you provide your client ID and batch reference so I can check the status?
Customer: It's CLIENT-4492, batch REF-20241101. I've emailed your team three times and nobody responds!
Agent: I understand how frustrating that must be. Let me pull up your account... I can see the batch is on hold due to a coding validation error in the diagnosis codes.
Customer: Coding error? We followed the exact format you specified! Our billing team is very experienced. Are you saying they made a mistake?
Agent: I can see that certain ICD-10 codes in the batch don't match the current payer guidelines — it's a common issue when payer rules are updated mid-cycle.
Customer: Nobody told us the guidelines changed! My hospital is losing $85,000 in reimbursements because of this delay. Patients are being billed for it!
Agent: I completely understand the financial impact. I can escalate this to our coding specialist team, but a rework may take 3–5 business days.
Customer: 3–5 days?! That's completely unacceptable! I need this resolved by end of week or I'm escalating to your account director.
Agent: I will mark this as high priority and escalate to our senior operations manager immediately. Would you like me to connect you now?
Customer: Yes, right now. This is urgent and I expect a senior person, not just apologies.
Agent: Understood. I'll transfer you to the senior operations manager now. Please hold while I brief them on your case.
"""

enterprise_prompt = """
You are analyzing a customer service call transcript. Follow these steps in order to produce a structured JSON report.

IMPORTANT: Include a "reasoning" section showing your step-by-step thought process.

<transcript>
{call_transcript}
</transcript>

## Analysis Steps

**Step 1: Validate Data Sufficiency**
Return INSUFFICIENT_DATA if ANY of these are true:
- Fewer than 3 meaningful exchanges
- Customer's issue is completely unclear
- Transcript is severely garbled or incomplete

If insufficient, output ONLY:
{{
  "status": "INSUFFICIENT_DATA",
  "reason": "brief explanation"
}}

**Step 2: Analyze Sentiment & Tone**
- Overall sentiment trajectory
- Customer's emotional state
- Agent's tone and approach

**Step 3: Classify the Interaction**
- Interaction type, customer intent, key topics
- Urgency, severity, escalation need
- Presence of inappropriate language

**Step 4: Summarize Key Information**
- Core issue, resolution provided, follow-up needed

## Output Requirements
- Exclude all PII (names, emails, account numbers)
- Keep each text field under 100 characters
- Return ONLY valid JSON, no markdown or extra text

## JSON Structure

{{
  "reasoning": {{
    "step1_validation": "your validation reasoning",
    "step2_sentiment_analysis": "your sentiment reasoning",
    "step3_classification_logic": "your classification reasoning",
    "step4_summary_basis": "your summary reasoning"
  }},
  "sentiment": {{
    "overall": "positive|neutral|negative|mixed",
    "customerEmotion": "concise description",
    "agentTone": "concise description"
  }},
  "classification": {{
    "interactionType": "complaint|inquiry|request|feedback|technical_support|other",
    "customerIntent": "brief phrase",
    "topics": ["topic1", "topic2", "topic3"],
    "urgency": "low|medium|high",
    "severity": "low|medium|high",
    "escalationSuggested": true,
    "escalationReason": "why escalation helps, or null",
    "toxicLanguage": false
  }},
  "summary": {{
    "customerIssue": "concise problem statement",
    "resolution": "what was done, or null if unresolved",
    "followUpRequired": true,
    "followUpDetails": "specific next steps, or null"
  }},
  "status": "COMPLETE",
  "ambiguities": ["unclear points or gaps, empty array if none"]
}}

## Reference Examples

**Example 1 - Resolved Analytics Inquiry:**
{{
  "reasoning": {{
    "step1_validation": "6+ exchanges, client issue is clear (report delivery inquiry)",
    "step2_sentiment_analysis": "Starts concerned, becomes satisfied once timeline confirmed",
    "step3_classification_logic": "Inquiry — client seeks information, not complaining about failure",
    "step4_summary_basis": "Issue: overdue report. Resolution: delivery date confirmed"
  }},
  "sentiment": {{
    "overall": "neutral",
    "customerEmotion": "initially concerned, then satisfied",
    "agentTone": "helpful and methodical"
  }},
  "classification": {{
    "interactionType": "inquiry",
    "customerIntent": "confirm analytics report delivery timeline",
    "topics": ["reporting", "delivery", "analytics"],
    "urgency": "medium",
    "severity": "low",
    "escalationSuggested": false,
    "escalationReason": null,
    "toxicLanguage": false
  }},
  "summary": {{
    "customerIssue": "Client needs ETA on overdue analytics report",
    "resolution": "Agent confirmed delivery date and sent tracking notification",
    "followUpRequired": true,
    "followUpDetails": "Proactive update if report is further delayed"
  }},
  "status": "COMPLETE",
  "ambiguities": ["exact cause of delay not specified"]
}}

**Example 2 - Escalated Claims Issue:**
{{
  "reasoning": {{
    "step1_validation": "10+ exchanges with clear complaint about claim batch rejection",
    "step2_sentiment_analysis": "Strong negative — 'frustrated', 'unacceptable', 'losing money'",
    "step3_classification_logic": "Complaint due to service failure + financial loss = high urgency",
    "step4_summary_basis": "Claim batch rejected without notice, $85K at risk, escalation needed"
  }},
  "sentiment": {{
    "overall": "negative",
    "customerEmotion": "frustrated and impatient",
    "agentTone": "empathetic but limited by process"
  }},
  "classification": {{
    "interactionType": "complaint",
    "customerIntent": "resolve claim rejection and recover reimbursements",
    "topics": ["claims", "coding", "rejection", "financial impact"],
    "urgency": "high",
    "severity": "high",
    "escalationSuggested": true,
    "escalationReason": "senior operations manager needed for priority rework",
    "toxicLanguage": false
  }},
  "summary": {{
    "customerIssue": "150-claim batch rejected due to coding error, $85K at risk",
    "resolution": "Escalated to senior operations manager",
    "followUpRequired": true,
    "followUpDetails": "Coding specialist to rework batch on priority by EOD"
  }},
  "status": "COMPLETE",
  "ambiguities": ["specific ICD-10 codes causing rejection not listed"]
}}

Now analyze the transcript provided above.
"""

final_prompt = enterprise_prompt.replace("{call_transcript}", detailed_call_transcript)

response = get_completion(final_prompt)
print("\n📋 ENTERPRISE CALL ANALYSIS (With Reasoning Visible):")
print(response)
print("\n" + "="*70 + "\n")


# # ============================================================================
# # PART 3: Math Self-Evaluation with Chain-of-Thought
# # ============================================================================
# print("="*70)
# print("PART 3: SELF-EVALUATION - WHY CHAIN-OF-THOUGHT MATTERS")
# print("="*70)

# math_problem = """
# Question:
# EXL is processing insurance claims for a client. Total claims in today's batch: 500.
# 60% are medical claims (each takes 8 minutes), 40% are pharmacy claims (each takes 5 minutes).
# The team has 12 analysts, each working an 8-hour shift (480 minutes/day).
# Can the team process all 500 claims today?
#
# Student's Solution:
# 500 claims × 8 minutes = 4000 minutes needed
# 4000 > 480 minutes per analyst
# Therefore: NO, the team CANNOT process all claims today.
# """

# # WITHOUT Chain-of-Thought (Model rushes to judgment)
# print("\n❌ WITHOUT CHAIN-OF-THOUGHT:")
# print("-" * 70)

# prompt_without_cot = f"""
# Determine if the student's solution is correct or not.
# {math_problem}
# """
# response_no_cot = get_completion(prompt_without_cot)
# print(response_no_cot)

# # WITH Chain-of-Thought (Model thinks step-by-step)
# print("\n✅ WITH CHAIN-OF-THOUGHT:")
# print("-" * 70)

# prompt_with_cot = f"""
# First, work out your own solution step by step.
# Then compare to the student's solution and evaluate if they are correct.
# Do NOT decide if the student is correct until you have solved it yourself.

# {math_problem}

# Structure:
# 1. MY SOLUTION: Calculate step-by-step
# 2. STUDENT'S REVIEW: Identify errors
# 3. VERDICT: CORRECT or INCORRECT, and why
# """
# response_with_cot = get_completion(prompt_with_cot)
# print(response_with_cot)

# print("\n" + "="*70)
# print("KEY TAKEAWAY:")
# print("="*70)
# print("""
# Without CoT: Model may agree with student — they applied 8 min to ALL 500 claims (wrong)
# With CoT: Model calculates correctly:
#   Medical:  60% × 500 = 300 claims × 8 min  = 2400 min
#   Pharmacy: 40% × 500 = 200 claims × 5 min  = 1000 min
#   Total needed: 3400 minutes
#   Team capacity: 12 analysts × 480 min = 5760 minutes
#   5760 > 3400 → Team CAN process all claims ✅  (student was WRONG)
#
# Chain-of-Thought forces systematic reasoning and prevents premature conclusions.
# """)
