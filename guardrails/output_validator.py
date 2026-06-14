import re
import json
import requests
from config.settings import settings, OutputValidationError
from logging_.audit_logger import log_guardrail, audit_log
from llm.router import get_router

REQUIRED_SECTIONS = [
    "Executive Summary",
    "Key Findings",
    "Detailed Analysis",
    "Conclusion"
]

def check_required_sections(report: str) -> list[str]:
    """Checks if the report contains all four required sections."""
    missing = []
    # Standardize string for case-insensitive lookup
    report_lower = report.lower()
    
    for section in REQUIRED_SECTIONS:
        # Match headings like "1. Executive Summary" or "## Executive Summary" or "Executive Summary:"
        # Simple case-insensitive substring match is standard and very flexible
        if section.lower() not in report_lower:
            missing.append(section)
            
    return missing

def check_azure_content_safety_output(report: str) -> list[str]:
    """
    Sends report to Azure Content Safety API if enabled in production mode.
    Returns list of issues if severity >= 2, else empty list.
    """
    if not settings.CONTENT_SAFETY_ENABLED or settings.ENV_MODE == "local":
        return []
        
    endpoint = settings.AZURE_CONTENT_SAFETY_ENDPOINT.rstrip("/")
    key = settings.AZURE_CONTENT_SAFETY_KEY
    
    url = f"{endpoint}/contentsafety/text:analyze?api-version=2023-10-01"
    headers = {
        "Ocp-Apim-Subscription-Key": key,
        "Content-Type": "application/json"
    }
    
    # Split text if it's too long for a single Content Safety API call (limit is 10k characters)
    chunks = [report[i:i+9000] for i in range(0, len(report), 9000)]
    issues = []
    
    for chunk in chunks:
        data = {
            "text": chunk,
            "categories": ["Hate", "SelfHarm", "Sexual", "Violence"]
        }
        try:
            response = requests.post(url, headers=headers, json=data, timeout=10)
            response.raise_for_status()
            res_json = response.json()
            
            for analysis in res_json.get("categoriesAnalysis", []):
                category = analysis.get("category")
                severity = analysis.get("severity", 0)
                if severity >= 2:
                    issues.append(f"Azure Content Safety flagged category '{category}' with severity {severity}")
        except Exception as e:
            raise RuntimeError(f"Azure Content Safety API for output failed: {e}")
            
    return list(set(issues))

def parse_critic_json(response: str) -> dict:
    """Parses JSON from critic response, extracting it from markdown code blocks if necessary."""
    cleaned = response.strip()
    
    # Match markdown code block ```json ... ```
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if match:
        cleaned = match.group(1)
        
    # Attempt parsing
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback to searching for first '{' and last '}'
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx != -1:
            try:
                return json.loads(cleaned[start_idx : end_idx + 1])
            except json.JSONDecodeError:
                pass
        raise OutputValidationError(f"Quality checker LLM did not return valid JSON. Response: '{response}'")

def run_critic_llm_pass(report: str) -> tuple[bool, list[str]]:
    """Runs a critic LLM pass to check for report quality/accuracy."""
    prompt = f"""You are a quality checker. Review the report below and answer only with valid JSON:
{{"passes": true/false, "issues": ["list of issues if any"]}}

Report:
{report}"""

    # Quality check uses the 'reasoning' route (more capable model)
    client = get_router("reasoning")
    response_text = client.complete(prompt, max_tokens=1000)
    
    try:
        res_json = parse_critic_json(response_text)
        passes = res_json.get("passes", False)
        issues = res_json.get("issues", [])
        if not isinstance(issues, list):
            issues = [str(issues)]
        return passes, issues
    except Exception as e:
        # If parsing fails or client crashes, log it and assume failure (safety first)
        audit_log("critic_pass_error", {"error": str(e), "response": response_text})
        return False, [f"Quality checker run failed or returned invalid response: {e}"]

def validate_output(report: str) -> None:
    """
    Validates final report content against structure, word count,
    critic LLM, and content safety.
    Raises OutputValidationError if checks fail.
    """
    if not report:
        log_guardrail("output", "", blocked=True, reason="Report is empty or None")
        raise OutputValidationError("Generated report is empty.")
        
    # 1. Check required sections
    missing_sections = check_required_sections(report)
    if missing_sections:
        reason = f"Missing required sections: {', '.join(missing_sections)}"
        log_guardrail("output", report, blocked=True, reason=reason)
        raise OutputValidationError(reason)
        
    # 2. Check word count
    words = report.split()
    word_count = len(words)
    if word_count < 200:
        reason = f"Report too short: {word_count} words (minimum 200)"
        log_guardrail("output", report, blocked=True, reason=reason)
        raise OutputValidationError(reason)
        
    if word_count > 3000:
        reason = f"Report too long: {word_count} words (maximum 3000)"
        log_guardrail("output", report, blocked=True, reason=reason)
        raise OutputValidationError(reason)
        
    # 3. Check Azure Content Safety
    safety_issues = check_azure_content_safety_output(report)
    if safety_issues:
        reason = f"Content safety issues flagged: {'; '.join(safety_issues)}"
        log_guardrail("output", report, blocked=True, reason=reason)
        raise OutputValidationError(reason)
        
    # 4. Run critic LLM pass
    critic_passes, critic_issues = run_critic_llm_pass(report)
    if not critic_passes:
        reason = f"Critic quality check failed: {'; '.join(critic_issues)}"
        log_guardrail("output", report, blocked=True, reason=reason)
        raise OutputValidationError(reason)
        
    # If all pass, log success
    log_guardrail("output", report, blocked=False, reason="Passed all output guardrails")
