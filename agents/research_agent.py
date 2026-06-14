import os
import time
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from config.settings import settings
from logging_.audit_logger import audit_log, log_agent_action

class ResearchAgent:
    """Agent responsible for querying the offline FAISS vector index."""

    def __init__(self) -> None:
        self.index_path = settings.FAISS_INDEX_PATH
        self.map_path = settings.CHUNK_MAP_PATH
        
        # Load embedding model (same model as the index generation)
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
        
        # Check if FAISS files exist
        if not os.path.exists(self.index_path) or not os.path.exists(self.map_path):
            raise FileNotFoundError(
                f"FAISS index or chunk map not found. Index path: {self.index_path}, Chunk map path: {self.map_path}. "
                "Please run Phase 1 pipeline/build_index.py first."
            )
            
        # Read index and map
        self.index = faiss.read_index(self.index_path)
        with open(self.map_path, "r", encoding="utf-8") as f:
            self.chunk_map = json.load(f)

    def search(self, query: str, top_k: int = 5) -> list[str]:
        """
        Embeds the query and searches the FAISS index for top-k matching chunks.
        
        Args:
            query: The research query string.
            top_k: Number of chunks to retrieve.
            
        Returns:
            A list of matching chunk texts.
        """
        start_time = time.time()
        
        # Use configurable limits
        max_results = min(top_k, settings.MAX_FAISS_RESULTS)
        
        # Embed query
        query_vector = self.model.encode([query]).astype(np.float32)
        
        # Query FAISS
        distances, indices = self.index.search(query_vector, max_results)
        
        # Retrieve chunk texts
        results = []
        for idx in indices[0]:
            if idx == -1:
                continue
            idx_str = str(idx)
            if idx_str in self.chunk_map:
                results.append(self.chunk_map[idx_str]["chunk_text"])
                
        duration = time.time() - start_time
        
        # Handle warnings/empty results
        if not results:
            audit_log("research_warning", {
                "message": f"No text chunks matched query: '{query}' in index."
            })
            
        log_agent_action(
            agent_name="Research Agent",
            input_summary=f"FAISS query: '{query[:100]}'",
            output_summary=f"Retrieved {len(results)} chunks",
            duration=duration
        )
        
        return results

    def run(self, query: str) -> list[str]:
        """Runs the research agent workflow."""
        return self.search(query)
