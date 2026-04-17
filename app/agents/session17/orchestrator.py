"""
agents/session17/orchestrator.py
--------------------------------
Session 17: Orchestrator with Adaptive Control Loop
"""

from app.agents.session16.models import (
    Plan,
    PlanStep,
    ExecutionResult,
    ValidationResult,
    FinalResponse,
    StepTrace,
    ExecutionTrace,
)
from app.agents.session16.evaluation import Evaluator, StepEvaluation
from app.agents.session15.planner import PlannerAgent, print_plan
from app.agents.session15.executor import ExecutorAgent
from app.agents.session15.validator import ValidatorAgent

from app.agents.session17.memory import ExecutionMemory
from app.agents.session17.control import ControlDecision
from app.agents.session17.policy import control_policy

def _section(tag: str, message: str) -> None:
    print(f"  [{tag}] {message}")

def _divider(char: str = "-") -> None:
    print(char * 70)

def _indent(text: str, spaces: int = 6) -> None:
    for line in str(text).strip().splitlines():
        print(" " * spaces + line)

class Orchestrator:
    def __init__(self) -> None:
        self.planner = PlannerAgent()
        self.executor = ExecutorAgent()
        self.validator = ValidatorAgent()
        self.evaluator = Evaluator()

    def run(self, user_query: str) -> tuple[FinalResponse, ExecutionTrace, ExecutionMemory]:
        _divider("=")
        print(f"  ORCHESTRATOR — Query: {user_query}")
        _divider("=")

        plan: Plan = self.planner.plan(user_query)
        print_plan(plan)

        executed_steps: list[ExecutionResult] = []
        prior_results: dict[str, ExecutionResult] = {}
        failed_step_ids: set[str] = set()

        execution_trace = ExecutionTrace()
        memory = ExecutionMemory()  # NEW — Control loop memory

        step_idx = 0
        while step_idx < len(plan.steps):
            step = plan.steps[step_idx]

            print()
            _divider()
            retries = memory.retry_count(step.step_id)
            attempt_label = f" (Retry {retries})" if retries > 0 else ""
            _section("EXECUTE", f"{step.step_id}{attempt_label} — {step.tool_name or 'no-tool'}")
            _indent(step.description)

            blocked_by = [d for d in step.depends_on if d in failed_step_ids]
            if blocked_by:
                _section("EXECUTE", f"SKIPPED — blocked by failed dependency: {blocked_by}")
                skip_result = ExecutionResult(
                    step_id=step.step_id, step_type=step.step_type, success=False,
                    tool_name=step.tool_name, input={}, output={"skipped": True, "reason": f"Blocked by: {blocked_by}"},
                    error=f"Dependency failed: {blocked_by}. Step not executed."
                )
                executed_steps.append(skip_result)
                failed_step_ids.add(step.step_id)
                
                step_trace = StepTrace(step_id=step.step_id, input_data={}, output_data=None, status="failed", error=skip_result.error)
                execution_trace.append(step_trace)
                _print_trace(step_trace)
                
                eval_result = self.evaluator.evaluate_step(step_trace)
                _print_eval(eval_result)
                
                step_idx += 1
                continue

            captured_input: dict = step.input.copy()

            result: ExecutionResult = self.executor.execute(step, prior_results)
            
            # If retry, replace the previous execution result for this step.
            if retries > 0:
                for i in range(len(executed_steps)-1, -1, -1):
                    if executed_steps[i].step_id == step.step_id:
                        executed_steps[i] = result
                        break
                else:
                    executed_steps.append(result)
            else:
                executed_steps.append(result)
                
            prior_results[step.step_id] = result

            _section("EXECUTE", f"success={result.success}")
            if result.output:
                _indent(str(result.output)[:300])

            if result.success:
                step_trace = StepTrace(
                    step_id=step.step_id if retries == 0 else f"{step.step_id}_retry_{retries}",
                    input_data=captured_input,
                    output_data=result.output if result.output is not None else None,
                    status="success",
                    error=None,
                )
            else:
                step_trace = StepTrace(
                    step_id=step.step_id if retries == 0 else f"{step.step_id}_retry_{retries}",
                    input_data=captured_input,
                    output_data=None,
                    status="failed",
                    error=result.error,
                )
            execution_trace.append(step_trace)
            _print_trace(step_trace)

            # Evaluate
            eval_result = self.evaluator.evaluate_step(step_trace)
            _print_eval(eval_result)

            # Validate (we keep this for ineligibility checks)
            validation: ValidationResult = self.validator.validate(result)
            _section("VALIDATE", f"approved={validation.approved} — {validation.reason[:80]}")

            # Control Layer
            # Map trace step_id to actual step_id for memory
            eval_result.step_id = step.step_id 
            memory.record_eval(step.step_id, eval_result)
            decision: ControlDecision = control_policy(eval_result, memory)
            
            _section("CONTROL", f"action={decision.action.upper()} — {decision.reason}")

            if decision.action == "retry":
                memory.increment_retry(step.step_id)
                # Do NOT increment step_idx so the while loop runs this step again
                continue
                
            elif decision.action == "skip":
                failed_step_ids.add(step.step_id)
                step_idx += 1
                continue
                
            elif decision.action == "stop":
                failed_step_ids.add(step.step_id)
                _section("CONTROL", f"HARD STOP on {step.step_id} — pipeline terminated.")
                response = self._build_error_response(plan, executed_steps, step.step_id, decision.reason)
                return response, execution_trace, memory
                
            elif decision.action == "continue":
                if (not validation.approved and result.tool_name == "check_leave_eligibility" 
                        and result.success and not result.output.get("eligible", True)):
                    _section("VALIDATE", "Employee is not eligible — stopping pipeline cleanly.")
                    response = self._build_response(True, plan, executed_steps, "Employee is not eligible for the requested leave.")
                    return response, execution_trace, memory
                    
                step_idx += 1
                continue

        response = self._build_response(True, plan, executed_steps)
        return response, execution_trace, memory

    def _build_response(self, success: bool, plan: Plan, executed_steps: list[ExecutionResult], note: str | None = None) -> FinalResponse:
        final_output: dict = {}
        for result in reversed(executed_steps):
            if not result.success or not result.output:
                continue
            if result.tool_name in ("draft_leave_email", "check_leave_eligibility", "get_policy_info"):
                final_output = result.output
                break

        summary = _plan_summary(plan)
        if note:
            summary = f"{summary} — {note}"

        response = FinalResponse(success=success, plan_summary=summary, executed_steps=executed_steps, final_output=final_output)

        print()
        _divider("=")
        _section("FINAL", f"success={response.success}")
        _section("FINAL", f"plan_summary: {response.plan_summary}")
        if final_output:
            print()
            print("  Key output:")
            _indent(str(final_output)[:600])
        _divider("=")

        return response
        
    def _build_error_response(self, plan: Plan, executed_steps: list, step_id: str, reason: str) -> FinalResponse:
        response = FinalResponse(
            success=False,
            plan_summary=_plan_summary(plan),
            executed_steps=executed_steps,
            final_output={},
            error=f"Pipeline stopped at {step_id}: {reason}",
        )
        return response

def _print_trace(trace: StepTrace) -> None:
    print()
    _divider(".")
    _section("TRACE", f"{trace.step_id}")
    print(f"      Input  : {str(trace.input_data)[:120]}")
    print(f"      Output : {str(trace.output_data)[:120]}")
    print(f"      Status : {trace.status}")
    if trace.error:
        print(f"      Error  : {trace.error[:100]}")
    _divider(".")

def _print_eval(evaluation: StepEvaluation) -> None:
    success_icon = "✓" if evaluation.is_successful else "✗"
    _section("EVAL", f"{evaluation.step_id} | {success_icon} success={evaluation.is_successful} | score={evaluation.score:.1f} | {evaluation.feedback}")

def _plan_summary(plan: Plan) -> str:
    tool_names = [s.tool_name for s in plan.steps if s.tool_name]
    if not tool_names:
        return "No tools required."
    return " → ".join(tool_names)
