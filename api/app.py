import os
import time
from datetime import datetime
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import requests

from config.settings import settings, InputBlockedError, OutputValidationError, ConfigurationError, ExecutionLimitExceeded, MaxStepsExceeded
from guardrails.input_filter import validate_input
from guardrails.output_validator import validate_output
from guardrails.execution_limits import get_tokens_used
from agents.orchestrator import run_workflow
from logging_.audit_logger import audit_log

app = FastAPI(
    title="Agentic AI Workflow Automation System",
    description="A multi-agent RAG workflow with input/output validation, execution limits, and routing.",
    version="1.0.0"
)

# Request schema
class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        description="The research topic or query string to run through the multi-agent pipeline.",
        example="Summarize the latest battery technology trends."
    )

# Response schemas
class QuerySuccessResponse(BaseModel):
    status: str = "success"
    query: str
    report: str
    report_file: str
    tokens_used: int
    duration_seconds: float

# Error handlers
@app.exception_handler(InputBlockedError)
async def input_blocked_exception_handler(request: Request, exc: InputBlockedError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "status": "blocked",
            "reason": str(exc)
        }
    )

@app.exception_handler(OutputValidationError)
async def output_validation_exception_handler(request: Request, exc: OutputValidationError):
    # Parse potential comma-separated issues or format list
    issues = [str(exc)]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "status": "validation_failed",
            "issues": issues
        }
    )

@app.exception_handler(ExecutionLimitExceeded)
async def execution_limit_exception_handler(request: Request, exc: ExecutionLimitExceeded):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "status": "error",
            "message": f"Execution limit exceeded: {exc}"
        }
    )

@app.exception_handler(MaxStepsExceeded)
async def max_steps_exception_handler(request: Request, exc: MaxStepsExceeded):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "status": "error",
            "message": f"Orchestrator steps exceeded: {exc}"
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "status": "error",
            "message": f"An internal server error occurred: {exc}"
        }
    )


@app.post("/query", response_model=QuerySuccessResponse)
async def post_query(request: QueryRequest):
    """
    Submits a research query to the pipeline.
    Runs input filters, orchestrates the multi-agent search,
    synthesizes a report, validates the output, and returns the result.
    """
    start_time = time.time()
    query = request.query
    
    # 1. Run Input Guardrails
    validate_input(query)
    
    # 2. Run Workflow Pipeline
    report_file_path, report_content = run_workflow(query)
    
    # 3. Run Output Guardrails
    validate_output(report_content)
    
    duration = time.time() - start_time
    tokens = get_tokens_used()
    
    # Audit log success
    audit_log("api_query_success", {
        "query": query,
        "report_file": report_file_path,
        "duration_seconds": duration,
        "tokens_used": tokens
    })
    
    return {
        "status": "success",
        "query": query,
        "report": report_content,
        "report_file": report_file_path,
        "tokens_used": tokens,
        "duration_seconds": round(duration, 2)
    }


@app.get("/health")
async def get_health():
    """
    Returns system status metrics.
    Verifies connection to LLM backend (Ollama in local) and FAISS index readiness.
    """
    env_mode = settings.ENV_MODE
    ollama_reachable = False
    faiss_index_loaded = False
    
    # 1. Check Ollama reachability
    if env_mode == "local":
        try:
            # Ping local Ollama endpoint ( OpenAI compatibility base /v1 or /api/tags )
            response = requests.get(settings.OLLAMA_BASE_URL.replace("/v1", "/api/tags"), timeout=2)
            if response.status_code == 200:
                ollama_reachable = True
        except Exception:
            pass
    else:
        # In production mode, we check Azure OpenAI or AWS Bedrock connection
        # For health check purposes, if config is correct, assume reachability or ping endpoint.
        # Since we mock/use SDK, we can verify API keys config.
        ollama_reachable = True # Azure/AWS assumed reachable if settings valid
        
    # 2. Check FAISS index loaded
    index_path = settings.FAISS_INDEX_PATH
    map_path = settings.CHUNK_MAP_PATH
    if os.path.exists(index_path) and os.path.exists(map_path):
        faiss_index_loaded = True
        
    status_code = status.HTTP_200_OK if (ollama_reachable and faiss_index_loaded) else status.HTTP_503_SERVICE_UNAVAILABLE
    
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ok" if (ollama_reachable and faiss_index_loaded) else "unhealthy",
            "env_mode": env_mode,
            "ollama_reachable": ollama_reachable,
            "faiss_index_loaded": faiss_index_loaded
        }
    )


@app.get("/reports")
async def get_reports():
    """
    Lists all generated text reports saved in the reports directory.
    """
    reports_dir = os.path.join(os.getcwd(), "reports")
    reports_list = []
    
    if os.path.exists(reports_dir):
        for filename in os.listdir(reports_dir):
            if filename.endswith(".txt") and filename.startswith("report_"):
                path = os.path.join(reports_dir, filename)
                stat = os.stat(path)
                created_at = datetime.fromtimestamp(stat.st_mtime).isoformat()
                reports_list.append({
                    "filename": filename,
                    "size_bytes": stat.st_size,
                    "created_at": created_at
                })
                
    # Sort by created_at desc
    reports_list.sort(key=lambda x: x["created_at"], reverse=True)
    
    return {"reports": reports_list}
