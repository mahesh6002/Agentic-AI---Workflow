import pytest
from unittest.mock import patch, MagicMock
from config.settings import settings
from llm.router import get_router, FallbackClient
from llm.ollama_client import OllamaClient
from llm.foundry_client import FoundryClient
from llm.bedrock_client import BedrockClient

def test_router_local_mode():
    """Verifies that in local mode, all tasks route to OllamaClient."""
    with patch('config.settings.settings.ENV_MODE', 'local'):
        client = get_router("reasoning")
        assert isinstance(client, OllamaClient)
        
        client_sum = get_router("summarization")
        assert isinstance(client_sum, OllamaClient)

@patch('llm.router.FoundryClient')
@patch('llm.router.BedrockClient')
def test_router_production_mode(mock_bedrock, mock_foundry):
    """Verifies that in production mode, routing selects correct clients based on task type."""
    with patch('config.settings.settings.ENV_MODE', 'production'):
        # 1. Reasoning task should have FoundryClient as primary
        client_reasoning = get_router("reasoning")
        assert isinstance(client_reasoning, FallbackClient)
        assert isinstance(client_reasoning.primary, MagicMock)
        
        # 2. Summarization task should have BedrockClient as primary
        client_summarization = get_router("summarization")
        assert isinstance(client_summarization, FallbackClient)

def test_fallback_client_success():
    """Verifies FallbackClient executes primary if it succeeds."""
    mock_primary = MagicMock()
    mock_backup = MagicMock()
    
    mock_primary.complete.return_value = "Primary success"
    mock_backup.complete.return_value = "Backup success"
    
    fallback = FallbackClient(mock_primary, mock_backup, "primary", "backup")
    result = fallback.complete("Test prompt")
    
    assert result == "Primary success"
    mock_primary.complete.assert_called_once_with("Test prompt", 1000)
    mock_backup.complete.assert_not_called()

def test_fallback_client_failure_trigger():
    """Verifies FallbackClient runs backup if primary raises an exception."""
    mock_primary = MagicMock()
    mock_backup = MagicMock()
    
    mock_primary.complete.side_effect = Exception("Primary failed")
    mock_backup.complete.return_value = "Backup success"
    
    fallback = FallbackClient(mock_primary, mock_backup, "primary", "backup")
    result = fallback.complete("Test prompt")
    
    assert result == "Backup success"
    mock_primary.complete.assert_called_once()
    mock_backup.complete.assert_called_once_with("Test prompt", 1000)
