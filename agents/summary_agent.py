import time
from llm.router import get_router
from logging_.audit_logger import log_agent_action

class SummaryAgent:
    """Agent responsible for summarizing retrieved document excerpts."""

    def __init__(self) -> None:
        # Prompt template required by PRD
        self.prompt_template = (
            "You are a research summarizer. Given the following document excerpts, produce a\n"
            "concise, factual summary of the key points. Do not add information not present\n"
            "in the excerpts. If the excerpts are insufficient to answer the query, say so explicitly.\n\n"
            "Query: {query}\n"
            "Excerpts:\n"
            "{chunks}\n\n"
            "Summary:"
        )

    def summarize(self, query: str, chunks: list[str]) -> str:
        """
        Summarizes the provided chunks relative to the query.
        
        Args:
            query: The research query.
            chunks: A list of text chunks.
            
        Returns:
            The generated summary string.
        """
        start_time = time.time()
        
        if not chunks:
            summary = "Insufficient data: No document excerpts were retrieved by the research phase."
            log_agent_action(
                agent_name="Summary Agent",
                input_summary=f"Query: '{query[:50]}...', Chunks: 0",
                output_summary="Returned default 'Insufficient data' summary",
                duration=time.time() - start_time
            )
            return summary
            
        # Format the segments
        excerpts_formatted = "\n---\n".join(chunks)
        prompt = self.prompt_template.format(query=query, chunks=excerpts_formatted)
        
        # Route LLM call with task type 'summarization'
        client = get_router(task_type="summarization")
        summary = client.complete(prompt)
        
        duration = time.time() - start_time
        log_agent_action(
            agent_name="Summary Agent",
            input_summary=f"Query: '{query[:50]}...', Chunks: {len(chunks)}",
            output_summary=f"Generated summary ({len(summary.split())} words)",
            duration=duration
        )
        
        return summary

    def run(self, query: str, chunks: list[str]) -> str:
        """Runs the summary agent workflow."""
        return self.summarize(query, chunks)
