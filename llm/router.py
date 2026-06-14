from config.settings import settings
from llm.base_client import LLMClient
from llm.ollama_client import OllamaClient
from llm.foundry_client import FoundryClient
from llm.bedrock_client import BedrockClient
from logging_.audit_logger import log_routing, audit_log

class FallbackClient(LLMClient):
    """Wrapper that tries primary LLM client and falls back to backup if primary fails."""
    
    def __init__(self, primary: LLMClient, backup: LLMClient, primary_name: str, backup_name: str) -> None:
        self.primary = primary
        self.backup = backup
        self.primary_name = primary_name
        self.backup_name = backup_name

    def complete(self, prompt: str, max_tokens: int = 1000) -> str:
        try:
            return self.primary.complete(prompt, max_tokens)
        except Exception as e:
            # Log primary failure and fallback trigger
            audit_log("fallback_trigger", {
                "message": f"Primary client '{self.primary_name}' failed. Falling back to '{self.backup_name}'.",
                "primary_backend": self.primary_name,
                "backup_backend": self.backup_name,
                "error": str(e)
            })
            return self.backup.complete(prompt, max_tokens)

def get_router(task_type: str, estimated_tokens: int = 0) -> LLMClient:
    """
    Returns an LLMClient instance based on ENV_MODE, task_type, and estimated token count.
    
    Args:
        task_type: The type of task ("reasoning", "report_generation", "summarization", etc.)
        estimated_tokens: Optional token length estimation.
        
    Returns:
        An implementation of LLMClient.
    """
    if settings.ENV_MODE == "local":
        log_routing(task_type, "ollama", "ENV_MODE is local")
        return OllamaClient(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.OLLAMA_MODEL
        )
        
    # Production mode routing rules
    reason = f"task_type is '{task_type}'"
    
    if estimated_tokens > 8000:
        reason += f" and estimated tokens ({estimated_tokens}) > 8000"
        log_routing(task_type, "azure_foundry", reason)
        primary = FoundryClient()
        backup = BedrockClient()
        return FallbackClient(primary, backup, "azure_foundry", "aws_bedrock")
        
    if task_type in ("reasoning", "report_generation"):
        log_routing(task_type, "azure_foundry", reason)
        primary = FoundryClient()
        backup = BedrockClient()
        return FallbackClient(primary, backup, "azure_foundry", "aws_bedrock")
        
    elif task_type in ("summarization", "retrieval_rerank"):
        log_routing(task_type, "aws_bedrock", reason)
        primary = BedrockClient()
        backup = FoundryClient()
        return FallbackClient(primary, backup, "aws_bedrock", "azure_foundry")
        
    else:
        # Default routing fallback
        log_routing(task_type, "azure_foundry", f"unknown task_type '{task_type}', defaulting to azure_foundry")
        primary = FoundryClient()
        backup = BedrockClient()
        return FallbackClient(primary, backup, "azure_foundry", "aws_bedrock")
