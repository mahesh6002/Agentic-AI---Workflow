import argparse
import sys
import uvicorn
from config.settings import settings, InputBlockedError, OutputValidationError, ExecutionLimitExceeded, MaxStepsExceeded
from guardrails.input_filter import validate_input
from guardrails.output_validator import validate_output
from agents.orchestrator import run_workflow
from guardrails.execution_limits import get_tokens_used

def run_cli(query: str) -> None:
    """Executes a single query from the command line, printing the resulting report."""
    print(f"[*] Processing query: '{query}'")
    
    try:
        # 1. Input Guardrails
        validate_input(query)
        
        # 2. Execute Orchestration
        report_file, report_content = run_workflow(query)
        
        # 3. Output Guardrails
        validate_output(report_content)
        
        tokens = get_tokens_used()
        
        print("\n" + "=" * 50)
        print("FINAL REPORT")
        print("=" * 50)
        print(report_content)
        print("=" * 50)
        print(f"[+] Saved to: {report_file}")
        print(f"[+] Total Tokens Used: {tokens}")
        print("=" * 50 + "\n")
        
    except InputBlockedError as e:
        print(f"\n[!] Input Blocked: {e}", file=sys.stderr)
        sys.exit(1)
    except OutputValidationError as e:
        print(f"\n[!] Output Validation Failed: {e}", file=sys.stderr)
        sys.exit(1)
    except ExecutionLimitExceeded as e:
        print(f"\n[!] Execution Limit Exceeded: {e}", file=sys.stderr)
        sys.exit(1)
    except MaxStepsExceeded as e:
        print(f"\n[!] Orchestrator Max Steps Exceeded: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n[!] System Error: {e}", file=sys.stderr)
        sys.exit(1)

def main() -> None:
    """Main entrypoint routing command line inputs."""
    parser = argparse.ArgumentParser(
        description="Agentic AI Workflow Automation System",
        add_help=False
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--query", 
        type=str, 
        help="Run a research query through the pipeline and print the report."
    )
    group.add_argument(
        "--serve", 
        action="store_true", 
        help="Start the FastAPI REST API web server."
    )
    parser.add_argument(
        "--help", 
        action="help", 
        help="Show this help message and exit."
    )
    
    args = parser.parse_args()
    
    if args.serve:
        print("[*] Starting REST API Server...")
        # Run FastAPI via uvicorn
        uvicorn.run("api.app:app", host="0.0.0.0", port=8000, log_level="info")
    elif args.query:
        run_cli(args.query)

if __name__ == "__main__":
    main()
