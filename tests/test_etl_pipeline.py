import pytest
from unittest.mock import patch, MagicMock
from pipeline.etl_pipeline import split_into_chunks_udf, get_spark_session

def test_split_into_chunks_udf_direct():
    """Tests the chunking UDF function directly with raw inputs."""
    # Under-the-hood function wrapped by PySpark UDF is accessible via .func
    text = "This is a simple raw input text snippet for checking chunk sizes."
    chunks = split_into_chunks_udf.func(text)
    assert len(chunks) == 1
    assert chunks[0] == text

def test_split_into_chunks_large():
    """Tests that texts exceeding 512 tokens are segmented into multiple chunks."""
    large_text = "word " * 800
    chunks = split_into_chunks_udf.func(large_text)
    assert len(chunks) > 1
    
    # Check that individual chunks are non-empty and reconstruct raw text words approximately
    reconstructed = " ".join(chunks)
    assert "word" in reconstructed

@patch('pipeline.etl_pipeline.SparkSession')
def test_get_spark_session_local(mock_spark_class):
    """Verifies SparkSession builder is configured correctly in local mode."""
    mock_builder = MagicMock()
    mock_spark_class.builder = mock_builder
    mock_builder.appName.return_value = mock_builder
    mock_builder.master.return_value = mock_builder
    mock_builder.config.return_value = mock_builder
    mock_builder.getOrCreate.return_value = MagicMock()
    
    with patch('config.settings.settings.ENV_MODE', 'local'):
        get_spark_session()
        
    mock_builder.appName.assert_called_with("AgenticAI-ETL")
    mock_builder.master.assert_called_with("local[*]")
