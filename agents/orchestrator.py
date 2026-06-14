import os
import time
from datetime import datetime
from autogen import ConversableAgent

try:
    from crewai import Agent as CrewAgent
except Exception:
    # Safe fallback for Python 3.14 where CrewAI/ChromaDB fails to load due to Pydantic v1 issues
    class CrewAgent:
        def __init__(self, role: str, goal: str, backstory: str, verbose: bool = False, allow_delegation: bool = False) -> None:
            self.role = role
            self.goal = goal
            self.backstory = backstory
            self.verbose = verbose
            self.allow_delegation = allow_delegation
from config.settings import settings, MaxStepsExceeded
from guardrails.execution_limits import enforce_execution_limits, increment_turn
from agents.research_agent import ResearchAgent
from agents.summary_agent import SummaryAgent
from agents.report_agent import ReportAgent

def run_workflow(query: str) -> tuple[str, str]:
    """
    Orchestrates the multi-agent workflow:
    1. Defines agent roles using CrewAI metadata.
    2. Runs execution sequence using AutoGen-style step progression.
    3. Enforces execution limits (time, turns) and step budgets.
    4. Writes final report to disk.
    
    Args:
        query: The user research query.
        
    Returns:
        A tuple of (saved_file_path, report_content).
    """
    reports_dir = os.path.join(os.getcwd(), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    
    steps = 0
    max_steps = 10
    
    def track_step(agent_name: str) -> None:
        nonlocal steps
        steps += 1
        if steps > max_steps:
            raise MaxStepsExceeded(
                f"Orchestration exceeded maximum steps: {steps} (max allowed: {max_steps})."
            )
        # Ensure we increment execution limit turns
        increment_turn()

    # Enforce execution limits via context manager
    with enforce_execution_limits():
        # 1. Define CrewAI Agent Meta-attributes
        research_def = CrewAgent(
            role="Research Specialist",
            goal="Locate and retrieve the most relevant text segments from the vector corpus.",
            backstory="An expert at indexing and semantic search who queries the FAISS database.",
            verbose=True,
            allow_delegation=False
        )
        
        summary_def = CrewAgent(
            role="Summary Analyst",
            goal="Synthesize raw document segments into a cohesive summary.",
            backstory="A detail-oriented analyst who excels at drawing factual insights without exaggerating.",
            verbose=True,
            allow_delegation=False
        )
        
        report_def = CrewAgent(
            role="Technical Writer",
            goal="Format the summary into a publication-ready structured report.",
            backstory="A seasoned report author who structures information clearly using standard formats.",
            verbose=True,
            allow_delegation=False
        )
        
        # 2. Initialize AutoGen ConversableAgents (without LLM configs because routing is handled by clients)
        # These represent the agent entities communicating in the pipeline
        user_proxy = ConversableAgent(
            name="UserProxy",
            llm_config=False,
            human_input_mode="NEVER"
        )
        
        agent_researcher = ConversableAgent(
            name=research_def.role.replace(" ", ""),
            system_message=research_def.backstory,
            llm_config=False,
            human_input_mode="NEVER"
        )
        
        agent_summarizer = ConversableAgent(
            name=summary_def.role.replace(" ", ""),
            system_message=summary_def.backstory,
            llm_config=False,
            human_input_mode="NEVER"
        )
        
        agent_report_writer = ConversableAgent(
            name=report_def.role.replace(" ", ""),
            system_message=report_def.backstory,
            llm_config=False,
            human_input_mode="NEVER"
        )
        
        # 3. Execution sequence
        # Step 1: Research Phase
        track_step(agent_researcher.name)
        researcher = ResearchAgent()
        # Message passing representation
        user_proxy.send(
            recipient=agent_researcher,
            message=f"Find relevant details for: '{query}'",
            request_reply=False
        )
        chunks = researcher.run(query)
        agent_researcher.send(
            recipient=user_proxy,
            message=f"Retrieved {len(chunks)} chunks.",
            request_reply=False
        )
        
        # Step 2: Summarization Phase
        track_step(agent_summarizer.name)
        summarizer = SummaryAgent()
        user_proxy.send(
            recipient=agent_summarizer,
            message=f"Summarize the following excerpts regarding: '{query}'",
            request_reply=False
        )
        summary = summarizer.run(query, chunks)
        agent_summarizer.send(
            recipient=user_proxy,
            message=summary,
            request_reply=False
        )
        
        # Step 3: Report Phase
        track_step(agent_report_writer.name)
        reporter = ReportAgent()
        user_proxy.send(
            recipient=agent_report_writer,
            message=f"Draft report based on summary: '{summary}'",
            request_reply=False
        )
        report = reporter.run(query, summary)
        agent_report_writer.send(
            recipient=user_proxy,
            message=report,
            request_reply=False
        )
        
        # 4. Save report to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"report_{timestamp}.txt"
        report_path = os.path.join(reports_dir, report_filename)
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
            
        return report_path, report
