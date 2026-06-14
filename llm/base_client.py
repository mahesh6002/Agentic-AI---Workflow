from abc import ABC, abstractmethod

class LLMClient(ABC):
    """Abstract base class for all LLM clients."""
    
    @abstractmethod
    def complete(self, prompt: str, max_tokens: int = 1000) -> str:
        """Sends a completion request to the LLM backend.
        
        Args:
            prompt: The string prompt to send.
            max_tokens: The maximum tokens to generate.
            
        Returns:
            The generated text string response.
        """
        pass
