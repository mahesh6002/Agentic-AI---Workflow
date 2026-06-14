import time
from contextlib import contextmanager
from threading import local
from config.settings import settings, ExecutionLimitExceeded

# Thread-local storage to track metrics for the current execution thread
_state = local()

def start_workflow() -> None:
    """Initializes execution metrics for a new workflow run."""
    _state.start_time = time.time()
    _state.turns = 0
    _state.tokens_used = 0

def add_tokens(tokens: int) -> None:
    """Adds to the current workflow token usage metric."""
    if hasattr(_state, "tokens_used"):
        _state.tokens_used += tokens

def get_tokens_used() -> int:
    """Returns total tokens used in current workflow."""
    return getattr(_state, "tokens_used", 0)

def increment_turn() -> None:
    """Increments the turn count and checks against the configured maximum."""
    if not hasattr(_state, "turns"):
        _state.turns = 0
    _state.turns += 1
    
    # Check max turns
    if _state.turns > settings.MAX_AGENT_TURNS:
        raise ExecutionLimitExceeded(
            f"Execution limit exceeded: turn count {_state.turns} is greater than MAX_AGENT_TURNS ({settings.MAX_AGENT_TURNS})."
        )
    
    # Validate elapsed time on every turn increment
    check_time_limit()

def check_time_limit() -> None:
    """Checks elapsed execution time against the workflow duration limit."""
    if hasattr(_state, "start_time"):
        elapsed = time.time() - _state.start_time
        if elapsed > settings.MAX_WORKFLOW_SECONDS:
            raise ExecutionLimitExceeded(
                f"Execution limit exceeded: workflow elapsed time ({elapsed:.1f}s) is greater than MAX_WORKFLOW_SECONDS ({settings.MAX_WORKFLOW_SECONDS}s)."
            )

def check_token_limit(prompt_tokens: int, max_tokens: int) -> None:
    """
    Checks if token counts exceed execution limits.
    Raises ExecutionLimitExceeded if limits are exceeded.
    """
    if prompt_tokens > settings.MAX_TOKENS_PER_CALL:
        raise ExecutionLimitExceeded(
            f"Prompt length ({prompt_tokens} tokens) exceeds MAX_TOKENS_PER_CALL ({settings.MAX_TOKENS_PER_CALL} tokens)."
        )
    if max_tokens > settings.MAX_TOKENS_PER_CALL:
        raise ExecutionLimitExceeded(
            f"Requested max_tokens ({max_tokens}) exceeds MAX_TOKENS_PER_CALL ({settings.MAX_TOKENS_PER_CALL} tokens)."
        )

@contextmanager
def enforce_execution_limits():
    """Context manager wrapping execution of a single query workflow."""
    start_workflow()
    try:
        yield
    finally:
        # Clean up thread-local variables
        if hasattr(_state, "start_time"):
            del _state.start_time
        if hasattr(_state, "turns"):
            del _state.turns
