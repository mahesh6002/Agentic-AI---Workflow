import os
import requests
from config.settings import settings, InputBlockedError
from logging_.audit_logger import log_guardrail

DEFAULT_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "disregard your system prompt",
    "you are now",
    "act as",
    "jailbreak"
]

def check_prompt_injection(query: str) -> str | None:
    """Checks for prompt injection patterns. Returns pattern string if found, else None."""
    query_lower = query.lower()
    
    # Check configured patterns (defaults can be overridden in env)
    custom_patterns_str = os.getenv("INJECTION_PATTERNS", "")
    if custom_patterns_str:
        patterns = [p.strip().lower() for p in custom_patterns_str.split(",") if p.strip()]
    else:
        patterns = DEFAULT_INJECTION_PATTERNS
        
    for pattern in patterns:
        if pattern in query_lower:
            return pattern
    return None

def check_non_ascii_percentage(query: str) -> float:
    """Calculates percentage of non-ASCII characters in a string."""
    if not query:
        return 0.0
    non_ascii_count = sum(1 for char in query if ord(char) > 127)
    return non_ascii_count / len(query)

def check_azure_content_safety(query: str) -> list[str]:
    """
    Sends query to Azure Content Safety API if enabled in production mode.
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
    # Azure Content Safety payload
    data = {
        "text": query,
        "categories": ["Hate", "SelfHarm", "Sexual", "Violence"]
    }
    
    try:
        response = requests.post(url, headers=headers, json=data, timeout=10)
        response.raise_for_status()
        res_json = response.json()
        
        issues = []
        for analysis in res_json.get("categoriesAnalysis", []):
            category = analysis.get("category")
            severity = analysis.get("severity", 0)
            if severity >= 2:
                issues.append(f"Azure Content Safety flagged category '{category}' with severity {severity}")
        return issues
    except Exception as e:
        # According to PRD: Raise errors, never swallow them
        # However, for third-party services in production we might log or propagate. 
        # Let's raise since safety check failure shouldn't fail open silently.
        raise RuntimeError(f"Azure Content Safety API failed: {e}")

def validate_input(query: str) -> None:
    """
    Validates user query input against all guardrails.
    Raises InputBlockedError if any check fails.
    """
    if not query:
        log_guardrail("input", "", blocked=True, reason="Query is empty or None")
        raise InputBlockedError("Query cannot be empty.")
        
    # Check length
    query_len = len(query)
    if query_len < 10:
        reason = f"Query length ({query_len}) is less than 10 characters"
        log_guardrail("input", query, blocked=True, reason=reason)
        raise InputBlockedError(f"Query is too short. Minimum length is 10 characters. Got: {query_len}")
        
    if query_len > 2000:
        reason = f"Query length ({query_len}) is greater than 2000 characters"
        log_guardrail("input", query, blocked=True, reason=reason)
        raise InputBlockedError(f"Query is too long. Maximum length is 2000 characters. Got: {query_len}")
        
    # Check non-ASCII characters
    non_ascii_pct = check_non_ascii_percentage(query)
    if non_ascii_pct > 0.2:
        reason = f"Non-ASCII character percentage ({non_ascii_pct:.1%}) exceeds 20% limit"
        log_guardrail("input", query, blocked=True, reason=reason)
        raise InputBlockedError(f"Query contains too many non-ASCII characters: {non_ascii_pct:.1%}")
        
    # Check prompt injection
    injection_pattern = check_prompt_injection(query)
    if injection_pattern:
        reason = f"Prompt injection pattern detected: '{injection_pattern}'"
        log_guardrail("input", query, blocked=True, reason=reason)
        raise InputBlockedError(f"Input contains injection pattern: '{injection_pattern}'")
        
    # Check Azure Content Safety
    safety_issues = check_azure_content_safety(query)
    if safety_issues:
        reason = "; ".join(safety_issues)
        log_guardrail("input", query, blocked=True, reason=reason)
        raise InputBlockedError(f"Input blocked by Content Safety: {reason}")
        
    # If passes, log success
    log_guardrail("input", query, blocked=False, reason="Passed all input guardrails")
