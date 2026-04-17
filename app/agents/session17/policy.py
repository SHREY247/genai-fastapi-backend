"""
agents/session17/policy.py
--------------------------
Session 17: Control Policy

Deterministic control logic mapping StepEvaluation -> ControlDecision.
No LLMs involved.
"""

from app.agents.session16.evaluation import StepEvaluation
from app.agents.session17.memory import ExecutionMemory
from app.agents.session17.control import ControlDecision

def control_policy(
    evaluation: StepEvaluation,
    memory: ExecutionMemory,
    max_retries: int = 1
) -> ControlDecision:
    """
    Pure function that determines the next action.
    """
    step_id = evaluation.step_id
    retries = memory.retry_count(step_id)

    # 1. Critical Failure: Hard failure / Crash (simulated by score 0.0)
    # E.g. Output is None.
    if evaluation.score == 0.0:
        return ControlDecision(
            action="stop",
            reason=f"Critical failure (score {evaluation.score}). Stopping pipeline."
        )
        
    # 2. Success: Step produced valid data (score 1.0)
    if evaluation.is_successful:
        return ControlDecision(
            action="continue",
            reason="Step evaluated as successful."
        )
        
    # 3. Soft Failure (e.g. Empty output, score 0.2)
    if retries < max_retries:
        return ControlDecision(
            action="retry",
            reason=f"Soft failure (score {evaluation.score}). Retrying ({retries+1}/{max_retries})."
        )
        
    # 4. Out of retries
    return ControlDecision(
        action="skip",
        reason=f"Max retries ({max_retries}) reached. Skipping step."
    )
