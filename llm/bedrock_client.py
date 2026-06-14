import json
import time
import tiktoken
import boto3
from llm.base_client import LLMClient
from logging_.audit_logger import log_llm_call
from config.settings import settings
from guardrails.execution_limits import check_token_limit, add_tokens

class BedrockClient(LLMClient):
    """AWS Bedrock LLM client wrapper supporting Claude and Titan models."""

    def __init__(self) -> None:
        self.model_id = settings.BEDROCK_MODEL_ID
        self.region = settings.AWS_REGION
        self.aws_access_key = settings.AWS_ACCESS_KEY_ID
        self.aws_secret_key = settings.AWS_SECRET_ACCESS_KEY
        
        # Initialize boto3 client
        self.client = boto3.client(
            service_name="bedrock-runtime",
            region_name=self.region,
            aws_access_key_id=self.aws_access_key,
            aws_secret_access_key=self.aws_secret_key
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
        
        # Prepare body based on model family
        if "anthropic.claude" in self.model_id:
            # Claude 3 Messages API format
            body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": prompt}]}
                ]
            })
        elif "amazon.titan" in self.model_id:
            # Titan Text configuration format
            body = json.dumps({
                "inputText": prompt,
                "textGenerationConfig": {
                    "maxTokenCount": max_tokens,
                    "stopSequences": [],
                    "temperature": 0.7,
                    "topP": 0.9
                }
            })
        else:
            body = json.dumps({
                "prompt": prompt,
                "max_tokens": max_tokens
            })
            
        last_error = None
        for attempt in range(max_retries):
            start_time = time.time()
            success = False
            completion_text = ""
            completion_tokens = 0
            
            try:
                response = self.client.invoke_model(
                    body=body,
                    modelId=self.model_id,
                    accept="application/json",
                    contentType="application/json"
                )
                response_body = json.loads(response.get("body").read())
                
                if "anthropic.claude" in self.model_id:
                    completion_text = response_body["content"][0]["text"]
                    completion_tokens = response_body.get("usage", {}).get("output_tokens", len(encoding.encode(completion_text)))
                elif "amazon.titan" in self.model_id:
                    completion_text = response_body["results"][0]["outputText"]
                    completion_tokens = response_body.get("inputTextTokenCount", len(encoding.encode(completion_text)))
                else:
                    completion_text = str(response_body)
                    completion_tokens = len(encoding.encode(completion_text))
                    
                success = True
                latency = time.time() - start_time
                log_llm_call(
                    model=self.model_id,
                    task_type="aws_bedrock",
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
                    model=self.model_id,
                    task_type="aws_bedrock",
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
        raise RuntimeError("Bedrock client failed all retries.")
