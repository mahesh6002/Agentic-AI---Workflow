import time
from llm.router import get_router
from logging_.audit_logger import log_agent_action

class ReportAgent:
    """Agent responsible for writing and formatting the structured final report."""

    def __init__(self) -> None:
        # Prompt template required by PRD
        self.prompt_template = (
            "You are a professional report writer. Given the query and research summary below,\n"
            "produce a well-structured report with the following sections:\n"
            "1. Executive Summary (2-3 sentences)\n"
            "2. Key Findings (bullet points)\n"
            "3. Detailed Analysis (2-4 paragraphs)\n"
            "4. Conclusion\n\n"
            "Do not add facts not present in the summary. If a section cannot be filled,\n"
            "write \"Insufficient data\" rather than fabricating content.\n\n"
            "Query: {query}\n"
            "Summary: {summary}\n\n"
            "Report:"
        )

    def generate_report(self, query: str, summary: str) -> str:
        """
        Generates the structured final report based on the query and summary.
        
        Args:
            query: The research query.
            summary: The summarized findings.
            
        Returns:
            The generated report text.
        """
        start_time = time.time()
        
        prompt = self.prompt_template.format(query=query, summary=summary)
        
        # Route LLM call with task type 'report_generation'
        client = get_router(task_type="report_generation")
        report = client.complete(prompt)
        
        duration = time.time() - start_time
        log_agent_action(
            agent_name="Report Agent",
            input_summary=f"Query: '{query[:50]}...', Summary length: {len(summary)} chars",
            output_summary=f"Generated report ({len(report.split())} words)",
            duration=duration
        )
        
        return report

    def run(self, query: str, summary: str) -> str:
        """Runs the report agent workflow."""
        return self.generate_report(query, summary)
