# filename: orchestration_exceptions_workflow_v1.py
from app.orchestration.exceptions.base import OrchestrationError

class WorkflowError(OrchestrationError):
    """Base exception for errors in the overall pipeline routing and state management."""
    pass

class WorkflowStateError(WorkflowError):
    """
    Raised when the pipeline attempts an invalid phase transition.
    Example: Trying to run Phase 3 (Audio Extraction) before Phase 2 (Ingest) is complete.
    """
    pass

class WorkflowExecutionError(WorkflowError):
    """
    Raised when the Director itself fails (e.g., inability to connect
    to the underlying JobManager to lock the pipeline).
    """
    pass

class IngestionCancelled(WorkflowError):
    """
    Raised by a batch pipeline at the first checkpoint after its cancel token was set. Carries the phase results
    gathered so far (`partial_results`), so the engine can still report what the batch did. Never wrapped in
    WorkflowExecutionError: a stop is not a failure.
    """
    def __init__(self, message: str, partial_results=None):
        super().__init__(message)
        self.partial_results = partial_results or {}
