import os
from dotenv import load_dotenv

# Define all custom exceptions required by PRD
class ConfigurationError(Exception):
    """Raised when application configuration is missing or invalid."""
    pass

class InputBlockedError(Exception):
    """Raised when an input query fails guardrail checks."""
    pass

class OutputValidationError(Exception):
    """Raised when LLM output fails structure or safety validations."""
    pass

class ExecutionLimitExceeded(Exception):
    """Raised when token limits, execution time, or other limits are exceeded."""
    pass

class MaxStepsExceeded(Exception):
    """Raised when the agent orchestrator exceeds the maximum allowed steps."""
    pass


class Settings:
    def __init__(self) -> None:
        # Load environment variables
        load_dotenv()
        
        self.ENV_MODE = os.getenv("ENV_MODE", "local").lower()
        
        # Ollama configuration
        self.OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self.OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
        
        # Azure AI Foundry configuration
        self.AZURE_FOUNDRY_ENDPOINT = os.getenv("AZURE_FOUNDRY_ENDPOINT", "")
        self.AZURE_FOUNDRY_API_KEY = os.getenv("AZURE_FOUNDRY_API_KEY", "")
        self.AZURE_FOUNDRY_DEPLOYMENT_NAME = os.getenv("AZURE_FOUNDRY_DEPLOYMENT_NAME", "")
        
        # AWS Bedrock configuration
        self.AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
        self.AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
        self.AWS_REGION = os.getenv("AWS_REGION", "")
        self.BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "")
        
        # Azure Databricks configuration
        self.DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "")
        self.DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")
        self.DATABRICKS_CLUSTER_ID = os.getenv("DATABRICKS_CLUSTER_ID", "")
        
        # Spark Master configuration
        self.SPARK_MASTER = os.getenv("SPARK_MASTER", "local[*]")
        
        # Data paths
        self.RAW_DATA_PATH = os.getenv("RAW_DATA_PATH", "./data/raw/")
        self.PROCESSED_DATA_PATH = os.getenv("PROCESSED_DATA_PATH", "./data/processed/")
        self.FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "./data/faiss/corpus.index")
        self.CHUNK_MAP_PATH = os.getenv("CHUNK_MAP_PATH", "./data/faiss/chunk_map.json")
        
        # Embeddings configuration
        self.EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
        try:
            self.EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "384"))
        except ValueError:
            self.EMBEDDING_DIMENSION = 384
            
        # Content safety configuration
        self.CONTENT_SAFETY_ENABLED = os.getenv("CONTENT_SAFETY_ENABLED", "false").lower() == "true"
        self.AZURE_CONTENT_SAFETY_ENDPOINT = os.getenv("AZURE_CONTENT_SAFETY_ENDPOINT", "")
        self.AZURE_CONTENT_SAFETY_KEY = os.getenv("AZURE_CONTENT_SAFETY_KEY", "")
        
        # Execution limits
        try:
            self.MAX_TOKENS_PER_CALL = int(os.getenv("MAX_TOKENS_PER_CALL", "4000"))
            self.MAX_AGENT_TURNS = int(os.getenv("MAX_AGENT_TURNS", "10"))
            self.MAX_WORKFLOW_SECONDS = int(os.getenv("MAX_WORKFLOW_SECONDS", "120"))
            self.MAX_FAISS_RESULTS = int(os.getenv("MAX_FAISS_RESULTS", "10"))
        except ValueError as e:
            raise ConfigurationError(f"Invalid integer limit value: {e}")
            
        # Logging configuration
        self.LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
        self.LOG_OUTPUT_PATH = os.getenv("LOG_OUTPUT_PATH", "./logs/audit.jsonl")
        
        # Validate settings
        self.validate()

    def validate(self) -> None:
        if self.ENV_MODE not in ("local", "production"):
            raise ConfigurationError(f"Invalid ENV_MODE: '{self.ENV_MODE}'. Must be 'local' or 'production'.")
            
        # Basic validation for local mode
        if self.ENV_MODE == "local":
            if not self.OLLAMA_BASE_URL:
                raise ConfigurationError("OLLAMA_BASE_URL is required in local mode.")
            if not self.OLLAMA_MODEL:
                raise ConfigurationError("OLLAMA_MODEL is required in local mode.")
                
        # Stringent validation for production mode
        elif self.ENV_MODE == "production":
            # Check Azure AI Foundry setup
            if not self.AZURE_FOUNDRY_ENDPOINT:
                raise ConfigurationError("AZURE_FOUNDRY_ENDPOINT is required in production mode.")
            if not self.AZURE_FOUNDRY_API_KEY:
                raise ConfigurationError("AZURE_FOUNDRY_API_KEY is required in production mode.")
            if not self.AZURE_FOUNDRY_DEPLOYMENT_NAME:
                raise ConfigurationError("AZURE_FOUNDRY_DEPLOYMENT_NAME is required in production mode.")
                
            # Check AWS Bedrock setup
            if not self.AWS_ACCESS_KEY_ID:
                raise ConfigurationError("AWS_ACCESS_KEY_ID is required in production mode.")
            if not self.AWS_SECRET_ACCESS_KEY:
                raise ConfigurationError("AWS_SECRET_ACCESS_KEY is required in production mode.")
            if not self.AWS_REGION:
                raise ConfigurationError("AWS_REGION is required in production mode.")
            if not self.BEDROCK_MODEL_ID:
                raise ConfigurationError("BEDROCK_MODEL_ID is required in production mode.")
                
            # Check Databricks setup if master is databricks
            if self.SPARK_MASTER == "databricks":
                if not self.DATABRICKS_HOST:
                    raise ConfigurationError("DATABRICKS_HOST is required when SPARK_MASTER is set to 'databricks'.")
                if not self.DATABRICKS_TOKEN:
                    raise ConfigurationError("DATABRICKS_TOKEN is required when SPARK_MASTER is set to 'databricks'.")
                if not self.DATABRICKS_CLUSTER_ID:
                    raise ConfigurationError("DATABRICKS_CLUSTER_ID is required when SPARK_MASTER is set to 'databricks'.")

            # Check Azure Content Safety if enabled
            if self.CONTENT_SAFETY_ENABLED:
                if not self.AZURE_CONTENT_SAFETY_ENDPOINT:
                    raise ConfigurationError("AZURE_CONTENT_SAFETY_ENDPOINT is required when CONTENT_SAFETY_ENABLED is true.")
                if not self.AZURE_CONTENT_SAFETY_KEY:
                    raise ConfigurationError("AZURE_CONTENT_SAFETY_KEY is required when CONTENT_SAFETY_ENABLED is true.")

# Create settings singleton
settings = Settings()
