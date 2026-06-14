import pytest
from unittest.mock import patch, MagicMock
import os
from config.settings import settings
from agents.research_agent import ResearchAgent
from agents.summary_agent import SummaryAgent
from agents.report_agent import ReportAgent
from agents.orchestrator import run_workflow

# ── Research Agent Tests ──────────────────────────────────────

@patch('agents.research_agent.SentenceTransformer')
@patch('agents.research_agent.faiss.read_index')
@patch('agents.research_agent.open')
@patch('agents.research_agent.os.path.exists')
def test_research_agent_search(mock_exists, mock_open, mock_read_index, mock_transformer_class):
    # Mock existence of files
    mock_exists.return_value = True
    
    # Mock open mapping file
    mock_file = MagicMock()
    mock_file.__enter__.return_value = mock_file
    mock_file.read.return_value = '{"0": {"chunk_id": "c1", "source_file": "s1.txt", "chunk_text": "Battery tech info"}}'
    mock_open.return_value = mock_file
    
    # Mock FAISS search index
    mock_index = MagicMock()
    mock_index.search.return_value = (None, [[0]])
    mock_read_index.return_value = mock_index
    
    # Mock embedding encoder
    mock_transformer = MagicMock()
    mock_transformer.encode.return_value = MagicMock()
    mock_transformer_class.return_value = mock_transformer
    
    agent = ResearchAgent()
    results = agent.search("solid-state batteries")
    
    assert len(results) == 1
    assert results[0] == "Battery tech info"

# ── Summary Agent Tests ───────────────────────────────────────

@patch('agents.summary_agent.get_router')
def test_summary_agent_run(mock_get_router):
    mock_client = MagicMock()
    mock_client.complete.return_value = "Detailed summary result."
    mock_get_router.return_value = mock_client
    
    agent = SummaryAgent()
    summary = agent.run("Query text", ["Chunk excerpt 1", "Chunk excerpt 2"])
    
    assert summary == "Detailed summary result."
    mock_client.complete.assert_called_once()
    assert "Query: Query text" in mock_client.complete.call_args[0][0]

def test_summary_agent_no_chunks():
    agent = SummaryAgent()
    summary = agent.run("Query text", [])
    assert "Insufficient data" in summary

# ── Report Agent Tests ────────────────────────────────────────

@patch('agents.report_agent.get_router')
def test_report_agent_run(mock_get_router):
    mock_client = MagicMock()
    mock_client.complete.return_value = "Executive Summary\nKey Findings\nDetailed Analysis\nConclusion"
    mock_get_router.return_value = mock_client
    
    agent = ReportAgent()
    report = agent.run("Query text", "Summary text details")
    
    assert report == "Executive Summary\nKey Findings\nDetailed Analysis\nConclusion"
    mock_client.complete.assert_called_once()
    assert "Summary: Summary text details" in mock_client.complete.call_args[0][0]

# ── Orchestrator Workflow Tests ───────────────────────────────

@patch('agents.orchestrator.os.makedirs')
@patch('agents.orchestrator.open')
@patch('agents.orchestrator.ResearchAgent')
@patch('agents.orchestrator.SummaryAgent')
@patch('agents.orchestrator.ReportAgent')
@patch('agents.orchestrator.enforce_execution_limits')
def test_orchestrator_run_workflow(mock_limits, mock_report_agent_class, mock_summary_agent_class, mock_research_agent_class, mock_open, mock_makedirs):
    # Setup mock agents
    mock_research = MagicMock()
    mock_research.run.return_value = ["Relevant excerpt data"]
    mock_research_agent_class.return_value = mock_research
    
    mock_summary = MagicMock()
    mock_summary.run.return_value = "Summarized information"
    mock_summary_agent_class.return_value = mock_summary
    
    mock_report_agent = MagicMock()
    mock_report_agent.run.return_value = "Section 1: Executive Summary\nSection 2: Key Findings\nSection 3: Detailed Analysis\nSection 4: Conclusion"
    mock_report_agent_class.return_value = mock_report_agent
    
    # Mock file writing of report
    mock_file = MagicMock()
    mock_open.return_value = mock_file
    mock_file.__enter__.return_value = mock_file
    
    path, content = run_workflow("Summarize the latest battery technology trends.")
    
    assert "Conclusion" in content
    assert "reports" in path
    mock_research.run.assert_called_once()
    mock_summary.run.assert_called_once()
    mock_report_agent.run.assert_called_once()
