"""FastAPI application for task management and authenticated worker actions.

Configure Worker authentication with ``AI_MANAGER_WORKER_TOKENS`` as a JSON
object mapping worker IDs to individual bearer tokens, for example:
``{"worker-1":"secret-from-your-environment"}``.
"""

from __future__ import annotations

import hmac
import json
import os
import sqlite3
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.models import (
    ClaimRequest,
    CompleteRequest,
    CreateTaskRequest,
    FailRequest,
    HeartbeatRequest,
    TaskResponse,
)
from app.tasks import (
    InvalidTaskTransitionError,
    Task,
    TaskConflictError,
    TaskNotFoundError,
    TaskStore,
)


def _task_response(task: Task) -> TaskResponse:
    result: Any = None
    if task.result_json is not None:
        result = json.loads(task.result_json)
    return TaskResponse(
        id=task.id,
        title=task.title,
        task_type=task.task_type,
        task=task.task,
        status=task.status,
        created_at=task.created_at,
        updated_at=task.updated_at,
        worker_id=task.worker_id,
        lease_expires_at=task.lease_expires_at,
        lease_token=task.lease_token,
        result=result,
        error_message=task.error_message,
    )


def _authorize_worker(request: Request, worker_id: str) -> None:
    authorization = request.headers.get("Authorization", "")
    scheme, separator, supplied_token = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not supplied_token:
        raise HTTPException(
            status_code=401,
            detail="Worker authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token_map_json = os.environ.get("AI_MANAGER_WORKER_TOKENS")
    if not token_map_json:
        raise HTTPException(
            status_code=503,
            detail="Worker authentication is not configured",
        )
    try:
        token_map = json.loads(token_map_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Worker authentication is not configured correctly",
        ) from exc
    if (
        not isinstance(token_map, dict)
        or not token_map
        or any(
            not isinstance(key, str)
            or not key
            or not isinstance(value, str)
            or not value
            for key, value in token_map.items()
        )
    ):
        raise HTTPException(
            status_code=503,
            detail="Worker authentication is not configured correctly",
        )

    expected_token = token_map.get(worker_id)
    if expected_token is None or not hmac.compare_digest(
        expected_token.encode("utf-8"), supplied_token.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid worker credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _authorize_admin(request: Request) -> None:
    expected_token = os.environ.get("AI_MANAGER_ADMIN_TOKEN")
    if not expected_token:
        raise HTTPException(
            status_code=503,
            detail="Manager authentication is not configured",
        )

    authorization = request.headers.get("Authorization", "")
    scheme, separator, supplied_token = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not supplied_token:
        raise HTTPException(
            status_code=401,
            detail="Manager authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not hmac.compare_digest(
        expected_token.encode("utf-8"), supplied_token.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid manager credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _store_for_request(request: Request) -> TaskStore:
    store = request.app.state.task_store
    if store is None:
        store = TaskStore()
        request.app.state.task_store = store
    return store


def create_app(task_store: TaskStore | None = None) -> FastAPI:
    application = FastAPI(title="AI-Manager API", version="1.0.0")
    application.state.task_store = task_store

    @application.exception_handler(TaskNotFoundError)
    async def task_not_found_handler(
        request: Request, exc: TaskNotFoundError
    ) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.exception_handler(TaskConflictError)
    async def task_conflict_handler(
        request: Request, exc: TaskConflictError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @application.exception_handler(InvalidTaskTransitionError)
    async def invalid_transition_handler(
        request: Request, exc: InvalidTaskTransitionError
    ) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @application.exception_handler(sqlite3.Error)
    async def database_error_handler(
        request: Request, exc: sqlite3.Error
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": "Task storage is temporarily unavailable"},
        )

    @application.get("/health")
    def health(request: Request) -> dict[str, str]:
        _store_for_request(request).list_tasks()
        return {"status": "ok"}

    @application.post(
        "/api/v1/tasks", response_model=TaskResponse, status_code=201
    )
    def create_task(
        body: CreateTaskRequest, request: Request
    ) -> TaskResponse:
        _authorize_admin(request)
        task = _store_for_request(request).create_task(
            body.title,
            task_type=body.task_type,
            task=body.task,
        )
        return _task_response(task)

    @application.post(
        "/api/v1/worker/claim", response_model=TaskResponse | None
    )
    def claim_task(body: ClaimRequest, request: Request) -> TaskResponse | None:
        _authorize_worker(request, body.worker_id)
        task = _store_for_request(request).claim_next_task(
            body.worker_id,
            lease_seconds=body.lease_seconds,
            task_type=body.task_type,
        )
        return _task_response(task) if task is not None else None

    @application.post(
        "/api/v1/worker/heartbeat", response_model=TaskResponse
    )
    def heartbeat(body: HeartbeatRequest, request: Request) -> TaskResponse:
        _authorize_worker(request, body.worker_id)
        task = _store_for_request(request).heartbeat_task(
            str(body.task_id),
            worker_id=body.worker_id,
            lease_token=body.lease_token.get_secret_value(),
            lease_seconds=body.lease_seconds,
        )
        return _task_response(task)

    @application.post(
        "/api/v1/worker/complete", response_model=TaskResponse
    )
    def complete(body: CompleteRequest, request: Request) -> TaskResponse:
        _authorize_worker(request, body.worker_id)
        result_json = json.dumps(
            body.result,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        task = _store_for_request(request).update_status(
            str(body.task_id),
            "completed",
            worker_id=body.worker_id,
            lease_token=body.lease_token.get_secret_value(),
            result_json=result_json,
        )
        return _task_response(task)

    @application.post("/api/v1/worker/fail", response_model=TaskResponse)
    def fail(body: FailRequest, request: Request) -> TaskResponse:
        _authorize_worker(request, body.worker_id)
        task = _store_for_request(request).update_status(
            str(body.task_id),
            "failed",
            worker_id=body.worker_id,
            lease_token=body.lease_token.get_secret_value(),
            error_message=body.error,
        )
        return _task_response(task)

    return application


app = create_app()

