"""Pydantic request and response models for the HTTP API."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from app.tasks import TaskStatus


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CreateTaskRequest(InputModel):
    title: str = Field(min_length=1, max_length=500)
    task_type: str | None = Field(default=None, min_length=1, max_length=100)
    task: str | None = Field(default=None, min_length=1)

    @field_validator("title")
    @classmethod
    def title_must_contain_non_whitespace(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("title must not be blank")
        return value

    @field_validator("task_type")
    @classmethod
    def task_type_must_contain_non_whitespace(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("task_type must not be blank")
        return value

    @field_validator("task")
    @classmethod
    def task_must_contain_non_whitespace(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("task must not be blank")
        return value

    @model_validator(mode="after")
    def task_fields_must_be_provided_together(self) -> CreateTaskRequest:
        if (self.task_type is None) != (self.task is None):
            raise ValueError("task_type and task must be provided together")
        return self


class WorkerRequest(InputModel):
    worker_id: str = Field(min_length=1, max_length=128)

    @field_validator("worker_id")
    @classmethod
    def worker_id_must_contain_non_whitespace(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("worker_id must not be blank")
        return value


class ClaimRequest(WorkerRequest):
    lease_seconds: float = Field(default=60.0, gt=0, le=3600)
    task_type: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("task_type")
    @classmethod
    def task_type_must_contain_non_whitespace(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("task_type must not be blank")
        return value


class OwnedTaskRequest(WorkerRequest):
    task_id: UUID
    lease_token: SecretStr = Field(min_length=1, max_length=128)


class HeartbeatRequest(OwnedTaskRequest):
    lease_seconds: float = Field(default=60.0, gt=0, le=3600)


class CompleteRequest(OwnedTaskRequest):
    result: dict[str, Any]


class FailRequest(OwnedTaskRequest):
    error: str = Field(min_length=1, max_length=4000)

    @field_validator("error")
    @classmethod
    def error_must_contain_non_whitespace(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("error must not be blank")
        return value


class TaskResponse(BaseModel):
    id: UUID
    title: str
    task_type: str | None
    task: str | None
    status: TaskStatus
    created_at: str
    updated_at: str
    worker_id: str | None
    lease_expires_at: str | None
    lease_token: str | None
    result: dict[str, Any] | None = None
    error_message: str | None = None

