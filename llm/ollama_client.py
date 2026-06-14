import time
import requests
import tiktoken
from llm.base_client import LLMClient
from logging_.audit_logger import log_llm_call
from guardrails.execution_limits import check_token_limit, add_tokens

class OllamaClient(LLMClient):
    """Local LLM client using Ollama's OpenAI-compatible API. Used in ENV_MODE=local only."""

    def __init__(self, base_url: str, model: str):
        self.base_url = base_url
        self.model = model

    def complete(self, prompt: str, max_tokens: int = 1000) -> str:
        start_time = time.time()
        
        # Token counting for prompt
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            encoding = tiktoken.encoding_for_model("gpt-4")
        prompt_tokens = len(encoding.encode(prompt))
        
        # Check token limits
        check_token_limit(prompt_tokens, max_tokens)
        
        success = False
        completion_text = ""
        error_msg = ""
        completion_tokens = 0
        
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                },
                timeout=60,
            )
            response.raise_for_status()
            res_json = response.json()
            completion_text = res_json["choices"][0]["message"]["content"]
            success = True
            
            usage = res_json.get("usage", {})
            completion_tokens = usage.get("completion_tokens", len(encoding.encode(completion_text)))
            return completion_text
        except Exception as e:
            error_msg = str(e)
            raise e
        finally:
            latency = time.time() - start_time
            add_tokens(prompt_tokens + completion_tokens)
            log_llm_call(
                model=self.model,
                task_type="local_ollama",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency=latency,
                success=success,
                error=error_msg
            )
