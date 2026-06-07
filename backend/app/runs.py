from __future__ import annotations

from datetime import UTC, datetime
from threading import RLock
from uuid import uuid4

from fastapi import BackgroundTasks

from backend.app.models import RunCreateResponse, RunRecord, SimulationInput
from backend.app.simulator import run_simulation


class RunStore:
    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}
        self._lock = RLock()

    def create(self, request: SimulationInput, background_tasks: BackgroundTasks) -> RunCreateResponse:
        run_id = uuid4().hex
        now = datetime.now(UTC)
        record = RunRecord(
            run_id=run_id,
            status="pending",
            input=request,
            message="Run queued.",
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._runs[run_id] = record
        background_tasks.add_task(self._execute, run_id)
        return RunCreateResponse(run_id=run_id, status="pending")

    def get(self, run_id: str) -> RunRecord | None:
        with self._lock:
            record = self._runs.get(run_id)
            return record.model_copy(deep=True) if record is not None else None

    def _set_status(self, run_id: str, status: str, message: str) -> None:
        with self._lock:
            record = self._runs[run_id]
            record.status = status
            record.message = message
            record.updated_at = datetime.now(UTC)

    def _execute(self, run_id: str) -> None:
        request = self.get(run_id).input

        def progress(message: str) -> None:
            self._set_status(run_id, "running", message)

        self._set_status(run_id, "running", "Starting simulation.")
        try:
            result = run_simulation(request, progress=progress)
        except Exception as exc:  # noqa: BLE001 - surface user-readable run errors through API.
            with self._lock:
                record = self._runs[run_id]
                record.status = "failed"
                record.error = str(exc)
                record.message = "Run failed."
                record.updated_at = datetime.now(UTC)
            return
        with self._lock:
            record = self._runs[run_id]
            record.status = "completed"
            record.result = result
            record.warnings = result.warnings
            record.message = "Run completed."
            record.updated_at = datetime.now(UTC)


run_store = RunStore()

