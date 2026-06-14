# Agentic AI Workflow Automation System

A multi-agent pipeline that retrieves text from a FAISS vector index, summarizes the contents, and writes structured technical reports.

## Why I Built This

I needed to automate the retrieval, analysis, and synthesis of technical documents without building a complex distributed pipeline or relying on manual copy-pasting. The goal was to construct a modular system that partitions responsibilities—semantic retrieval, data summarization, and report generation—into individual agents that communicate via a structured loop. It incorporates strict validation guardrails at the boundary to block prompt injections and reject poorly formatted or hallucinated reports, with execution limits to keep API usage and run times predictable.

## Architecture

```
[User / API Client]
         │
         ▼
 ┌───────────────┐
 │ Input Filter  │ ── (prompt injection, charset, size checks)
 └───────┬───────┘
         │ (clean query)
         ▼
 ┌──────────────────────────────────────────────┐
 │             Orchestrator Agent               │
 └───────┬──────────────────────┬───────────────┘
         │                      │
         ▼                      ▼
 ┌──────────────┐        ┌──────────────┐
 │  Research    │ ──────►│ FAISS Vector │
 │  Agent       │ ◄──────│ Database     │
 └───────┬──────┘        └──────────────┘
         │ (text chunks)
         ▼
 ┌──────────────┐
 │ Summary      │
 │ Agent        │
 └───────┬──────┘
         │ (factual summary)
         ▼
 ┌──────────────┐
 │ Report       │
 │ Agent        │
 └───────┬──────┘
         │ (raw draft)
         ▼
 ┌───────────────┐
 │   Output      │ ── (JSON critic pass, heading validations)
 │   Validator   │
 └───────┬───────┘
         │ (validated report)
         ▼
   [Saved Report]
```

## Tech Stack

| Layer | Component | Description |
|---|---|---|
| Ingestion & Chunking | PySpark + Pandas | Data cleaning and text chunking (512 token limit) |
| Vector Index | FAISS | Exact L2 distance search for local embedding chunks |
| Embeddings | sentence-transformers | local `all-MiniLM-L6-v2` (384-dimensional vectors) |
| Orchestration | AutoGen + CrewAI | Message-passing loop and agent definitions |
| LLM Backend | Ollama | Local completions (`minimax-m2.5:cloud` or `qwen3:8b`) |
| API | FastAPI | REST endpoint (POST `/query`, GET `/health`, GET `/reports`) |
| Validation | Pydantic + Critic Pass | Regex structure checks and JSON LLM quality critique |
| Logging | Custom JSONL | Audit logging of token usage, latencies, and actions |

## Getting Started

Make sure you have Python 3.10+, Java 11+ (for Spark fallback compatibility), and Ollama installed.

1. Clone the repository and navigate to the folder:
```bash
cd agentic-ai-workflow
```

2. Install dependencies:
```bash
pip install -r requirements.txt --ignore-requires-python
```

3. Set up the local environment file:
```bash
cp .env.example .env
```

4. Verify your local Ollama is running and pull the cloud model:
```bash
ollama pull minimax-m2.5:cloud
```

5. Run the cleaning and indexing pipeline to populate the local FAISS database:
```bash
python -m pipeline.etl_pipeline
python -m pipeline.build_index
```

## How to Run

The system runs in either CLI mode for single queries or API mode as a web service.

### CLI Mode
Run a query directly from the command line:
```bash
python main.py --query "Summarize the latest trends in artificial intelligence."
```

### API Mode
Start the FastAPI server:
```bash
python main.py --serve
```
The server binds to `0.0.0.0:8000`. You can query it via POST:
```bash
curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"query": "Summarize the latest trends in artificial intelligence."}'
```
Check server health:
```bash
curl http://localhost:8000/health
```

## Running Tests

Unit tests mock out external LLM dependencies and run locally using `pytest`:
```bash
pytest
```

## Project Structure

```
.
├── README.md
├── requirements.txt
├── main.py
├── .env
├── config/
│   └── settings.py
├── pipeline/
│   ├── etl_pipeline.py
│   └── build_index.py
├── llm/
│   ├── base_client.py
│   ├── ollama_client.py
│   ├── foundry_client.py
│   ├── bedrock_client.py
│   └── router.py
├── agents/
│   ├── orchestrator.py
│   ├── research_agent.py
│   ├── summary_agent.py
│   └── report_agent.py
├── guardrails/
│   ├── input_filter.py
│   ├── output_validator.py
│   └── execution_limits.py
├── api/
│   └── app.py
├── logging_/
│   └── audit_logger.py
└── tests/
    ├── test_etl_pipeline.py
    ├── test_router.py
    ├── test_agents.py
    └── test_guardrails.py
```

## Switching to Production

To move from local development to production, change `ENV_MODE` in `.env`:
```env
ENV_MODE=production
```
Then, populate the Azure AI Foundry and AWS Bedrock credentials, and update `SPARK_MASTER` to `databricks` if running on a Databricks cluster. The router automatically handles fallback paths in production mode.

## Known Limitations

- **Local Mode Only**: While the codebase contains Azure AI Foundry and AWS Bedrock client classes, the orchestrator and routing tests default to local mode configurations.
- **Sample Data Only**: The ETL pipeline currently reads from `data/raw/` containing static text samples. Production files or database ingestion connectors must be added separately.
- **Spark Environment Warnings**: Local PySpark can log warnings if Hadoop path variables are not set on Windows, though the execution gracefully falls back to the pure-Python path.

## License

MIT
