import time
import tiktoken
from openai import AzureOpenAI
from llm.base_client import LLMClient
from logging_.audit_logger import log_llm_call
from config.settings import settings
from guardrails.execution_limits import check_token_limit, add_tokens

class FoundryClient(LLMClient):
    """Client for Azure AI Foundry (using OpenAI's Azure API SDK)."""

    def __init__(self) -> None:
        self.endpoint = settings.AZURE_FOUNDRY_ENDPOINT
        self.api_key = settings.AZURE_FOUNDRY_API_KEY
        self.deployment_name = settings.AZURE_FOUNDRY_DEPLOYMENT_NAME
        
        # Initialize Azure OpenAI Client
        # Standard API version for Azure OpenAI chat completions
        self.client = AzureOpenAI(
            azure_endpoint=self.endpoint,
            api_key=self.api_key,
            api_version="2024-02-15-preview"
        )

    def complete(self, prompt: str, max_tokens: int = 1000) -> str:
        max_retries = 3
        backoff_factor = 2.0
        
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            encoding = tiktoken.encoding_for_model("gpt-4")
        prompt_tokens = len(encoding.encode(prompt))
        
        # Check token limits
        check_token_limit(prompt_tokens, max_tokens)
        
        last_error = None
        for attempt in range(max_retries):
            start_time = time.time()
            success = False
            completion_text = ""
            completion_tokens = 0
            
            try:
                response = self.client.chat.completions.create(
                    model=self.deployment_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens
                )
                completion_text = response.choices[0].message.content
                completion_tokens = response.usage.completion_tokens
                success = True
                
                latency = time.time() - start_time
                log_llm_call(
                    model=self.deployment_name,
                    task_type="azure_foundry",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency=latency,
                    success=True
                )
                return completion_text
            except Exception as e:
                last_error = e
                latency = time.time() - start_time
                log_llm_call(
                    model=self.deployment_name,
                    task_type="azure_foundry",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    latency=latency,
                    success=False,
                    error=str(e)
                )
                if attempt < max_retries - 1:
                    sleep_time = backoff_factor ** attempt
                    time.sleep(sleep_time)
            finally:
                add_tokens(prompt_tokens + completion_tokens)
                    
        if last_error:
            raise last_error
        raise RuntimeError("Azure Foundry client failed all retries.")
