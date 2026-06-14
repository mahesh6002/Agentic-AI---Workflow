import json
import logging
import os
import time
from datetime import datetime, timezone
from threading import Lock
from config.settings import settings

# Setup standard logging for terminal output
logger = logging.getLogger("agentic_system")
logger.setLevel(logging.getLevelName(settings.LOG_LEVEL))

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.getLevelName(settings.LOG_LEVEL))
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Lock for concurrent writing to JSONL file
log_lock = Lock()

def audit_log(event_type: str, data: dict) -> None:
    """Appends a structured JSON log entry to the configured audit log path."""
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "event_type": event_type,
        **data
    }
    
    # Standard logging
    message = f"[{event_type}] {json.dumps(data)}"
    if event_type in ("error", "guardrail_trigger"):
        logger.warning(message)
    else:
        logger.info(message)
        
    # Write to audit.jsonl
    log_path = settings.LOG_OUTPUT_PATH
    log_dir = os.path.dirname(log_path)
    
    with log_lock:
        try:
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)
            
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception as e:
            # Fallback if log writing fails
            logger.error(f"Failed to write to audit log: {e}")

def log_llm_call(model: str, task_type: str, prompt_tokens: int, completion_tokens: int, latency: float, success: bool, error: str = "") -> None:
    audit_log("llm_call", {
        "model": model,
        "task_type": task_type,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "latency_seconds": latency,
        "success": success,
        "error": error
    })

def log_agent_action(agent_name: str, input_summary: str, output_summary: str, duration: float) -> None:
    audit_log("agent_action", {
        "agent_name": agent_name,
        "input_summary": input_summary,
        "output_summary": output_summary,
        "duration_seconds": duration
    })

def log_routing(task_type: str, selected_backend: str, reason: str) -> None:
    audit_log("routing_decision", {
        "task_type": task_type,
        "selected_backend": selected_backend,
        "reason": reason
    })

def log_guardrail(type_: str, query_or_report: str, blocked: bool, reason: str) -> None:
    if blocked:
        audit_log("guardrail_trigger", {
            "type": type_,
            "data_preview": query_or_report[:100] + "..." if len(query_or_report) > 100 else query_or_report,
            "blocked": blocked,
            "reason": reason
        })
    else:
        audit_log("guardrail_pass", {
            "type": type_,
            "blocked": blocked
        })
