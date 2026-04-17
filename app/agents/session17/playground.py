"""
agents/session17/playground.py
--------------------------------
Session 17: Adaptive Systems Playground
"""

import sys
import json
from app.agents.session17.orchestrator import Orchestrator
from app.agents.session16.models import FinalResponse, ExecutionTrace
from app.agents.session17.memory import ExecutionMemory

# We patch the executor tools just for the demo to show control flow
from app.agents.session15.executor import TOOL_REGISTRY

# 1. Retry flow (fail -> retry -> success)
flaky_count = 0
def mock_flakey_policy_info(**kwargs):
    global flaky_count
    flaky_count += 1
    if flaky_count == 1:
        return {} # Soft failure
    return {"policy": "Successful policy retrieval on try 2!"}

# 2. Skip after max retries
def mock_always_fail_policy(**kwargs):
    return {} # Always soft failure -> max retries -> skip

# 3. Stop on critical failure
def mock_critical_crash(**kwargs):
    return None # Critical failure -> stop

DEMO_SCENARIOS: list[dict] = [
    {
        "label": "DEMO 1 — Retry Flow (fail → retry → success)",
        "description": "Tool fails on try 1 (empty dict), Control layer retries it, succeeds on try 2.",
        "query": "What is the annual leave policy at Acme Corp?",
        "mock_tool": mock_flakey_policy_info,
        "tool_name": "get_policy_info"
    },
    {
        "label": "DEMO 2 — Skip After Max Retries",
        "description": "Tool consistently returns empty dict. Control retries once, then skips.",
        "query": "What is the annual leave policy at Acme Corp?",
        "mock_tool": mock_always_fail_policy,
        "tool_name": "get_policy_info"
    },
    {
        "label": "DEMO 3 — Stop on Critical Failure",
        "description": "Tool returns None (simulating hard crash/timeout). Control issues STOP.",
        "query": "What is the annual leave policy at Acme Corp?",
        "mock_tool": mock_critical_crash,
        "tool_name": "get_policy_info"
    },
]

_WIDTH = 70

def _banner(title: str) -> None:
    print("\n" + "#" * _WIDTH)
    print(f"#  {title}")
    print("#" * _WIDTH)

def _demo_header(label: str, description: str, query: str) -> None:
    print("\n" + "=" * _WIDTH)
    print(f"  {label}")
    print("=" * _WIDTH)
    print(f"  Description : {description}")
    print(f"  Query       : {query}")
    print("-" * _WIDTH)

def _print_final_summary(response: FinalResponse) -> None:
    status = "✓ SUCCESS" if response.success else "✗ FAILED"
    print(f"\n  ┌── POST-RUN SUMMARY {'─' * 46}┐")
    print(f"  │  Status          : {status}")
    print(f"  │  Plan summary    : {response.plan_summary[:55]}")
    print(f"  │  Steps executed  : {len(response.executed_steps)}")
    for result in response.executed_steps:
        step_icon = "✓" if result.success else "✗"
        print(f"  │    {step_icon} {result.step_id}: {result.tool_name or 'no-tool'}")
    if response.error:
        print(f"  │  Error           : {response.error[:55]}")
    print(f"  └{'─' * 67}┘")

def _print_memory_summary(memory: ExecutionMemory) -> None:
    print("\n" + "─" * _WIDTH)
    print("  ★ EXECUTION MEMORY SUMMARY")
    print("─" * _WIDTH)
    print(memory.summary())
    print("─" * _WIDTH)

def run_demo(orchestrator: Orchestrator) -> None:
    _banner("SESSION 17: ADAPTIVE SYSTEMS (CONTROL LAYER) — DEMO")
    
    # Save original tool
    original_tool = TOOL_REGISTRY["get_policy_info"]

    for scenario in DEMO_SCENARIOS:
        _demo_header(scenario["label"], scenario["description"], scenario["query"])
        
        # Inject mock tool
        global flaky_count
        flaky_count = 0 
        TOOL_REGISTRY[scenario["tool_name"]] = scenario["mock_tool"]
        
        try:
            response, trace, memory = orchestrator.run(scenario["query"])
            _print_final_summary(response)
            _print_memory_summary(memory)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"\n  [UNEXPECTED ERROR] {exc}")
            
    # Restore
    TOOL_REGISTRY["get_policy_info"] = original_tool

def run_single_query(orchestrator: Orchestrator, query: str) -> None:
    _banner("SESSION 17: ADAPTIVE SYSTEMS — AD-HOC QUERY")
    print(f"\n  Query: {query}\n")
    try:
        response, trace, memory = orchestrator.run(query)
        _print_final_summary(response)
        _print_memory_summary(memory)
    except Exception as exc:
        print(f"\n  [UNEXPECTED ERROR] {exc}")

def main() -> None:
    args = sys.argv[1:]
    orchestrator = Orchestrator()

    if "--query" in args:
        idx = args.index("--query")
        query = args[idx + 1]
        run_single_query(orchestrator, query)
    else:
        run_demo(orchestrator)

if __name__ == "__main__":
    main()
