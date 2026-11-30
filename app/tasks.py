"""Persistent task management backed by SQLite."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Iterator


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TaskError(Exception):
    """Base class for task operation errors."""


class TaskNotFoundError(TaskError):
    """Raised when a task identifier does not exist."""


class InvalidTaskTransitionError(TaskError):
    """Raised when a status change is not allowed."""


class TaskConflictError(TaskError):
    """Raised when the task is no longer owned by the requesting worker."""


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    title: str
    status: TaskStatus
    created_at: str
    updated_at: str
    worker_id: str | None
    task_type: str | None = None
    task: str | None = None
    lease_expires_at: str | None = None
    lease_token: str | None = None
    result_json: str | None = None
    error_message: str | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Task:
        return cls(
            id=row["id"],
            title=row["title"],
            status=TaskStatus(row["status"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            worker_id=row["worker_id"],
            task_type=row["task_type"],
            task=row["task"],
            lease_expires_at=row["lease_expires_at"],
            lease_token=row["lease_token"],
            result_json=row["result_json"],
            error_message=row["error_message"],
        )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "tasks.sqlite3"
DEFAULT_LEASE_SECONDS = 60.0


def _timestamp(value: datetime | None = None) -> str:
    moment = value or datetime.now(timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


def _lease_expiry(lease_seconds: float) -> str:
    if not isfinite(lease_seconds) or lease_seconds <= 0:
        raise ValueError("Lease duration must be a finite value greater than zero")
    return _timestamp(datetime.now(timezone.utc) + timedelta(seconds=lease_seconds))


def _coerce_status(status: TaskStatus | str) -> TaskStatus:
    try:
        return TaskStatus(status)
    except ValueError as exc:
        raise ValueError(f"Unsupported task status: {status!r}") from exc


class TaskStore:
    """SQLite task repository with atomic worker claiming.

    Each write runs inside ``BEGIN IMMEDIATE``. SQLite obtains the write lock
    before selecting or changing a task, so competing workers cannot claim the
    same pending task. Transactions roll back on any exception.
    """

    def __init__(self, database_path: str | Path = DEFAULT_DATABASE_PATH) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=5.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
                    task_type TEXT,
                    task TEXT,
                    status TEXT NOT NULL CHECK (
                        status IN ('pending', 'running', 'completed', 'failed')
                    ),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    worker_id TEXT,
                    lease_expires_at TEXT,
                    lease_token TEXT,
                    result_json TEXT,
                    error_message TEXT
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(tasks)").fetchall()
            }
            if "lease_expires_at" not in columns:
                connection.execute(
                    "ALTER TABLE tasks ADD COLUMN lease_expires_at TEXT"
                )
            if "task_type" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN task_type TEXT")
            if "task" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN task TEXT")
            if "lease_token" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN lease_token TEXT")
            if "result_json" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN result_json TEXT")
            if "error_message" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN error_message TEXT")

            # Preserve legacy running tasks for one lease interval during upgrade.
            # New workers then use the generated token for heartbeat and completion.
            legacy_running = connection.execute(
                """
                SELECT id FROM tasks
                WHERE status = 'running'
                  AND (lease_expires_at IS NULL OR lease_token IS NULL)
                """
            ).fetchall()
            migration_expiry = _timestamp(
                datetime.now(timezone.utc)
                + timedelta(seconds=DEFAULT_LEASE_SECONDS)
            )
            for row in legacy_running:
                connection.execute(
                    """
                    UPDATE tasks
                    SET lease_expires_at = ?, lease_token = ?
                    WHERE id = ?
                    """,
                    (migration_expiry, str(uuid.uuid4()), row["id"]),
                )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def create_task(
        self,
        title: str,
        *,
        task_type: str | None = None,
        task: str | None = None,
    ) -> Task:
        normalized_title = title.strip()
        if not normalized_title:
            raise ValueError("Task title must not be empty")
        normalized_task_type = task_type.strip() if task_type is not None else None
        normalized_task = task if task is not None else None
        if (normalized_task_type is None) != (normalized_task is None):
            raise ValueError("task_type and task must be provided together")
        if normalized_task_type == "":
            raise ValueError("Task type must not be empty")
        if normalized_task is not None and not normalized_task.strip():
            raise ValueError("Task content must not be empty")

        now = _timestamp()
        task_id = str(uuid.uuid4())
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO tasks (
                    id, title, task_type, task, status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    normalized_title,
                    normalized_task_type,
                    normalized_task,
                    TaskStatus.PENDING.value,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
        assert row is not None
        return Task.from_row(row)

    def list_tasks(self, status: TaskStatus | str | None = None) -> list[Task]:
        if status is None:
            rows = self._read_all(
                "SELECT * FROM tasks ORDER BY created_at, id", ()
            )
        else:
            selected_status = _coerce_status(status)
            rows = self._read_all(
                "SELECT * FROM tasks WHERE status = ? ORDER BY created_at, id",
                (selected_status.value,),
            )
        return [Task.from_row(row) for row in rows]

    def _read_all(
        self, query: str, parameters: tuple[object, ...]
    ) -> list[sqlite3.Row]:
        connection = self._connect()
        try:
            return connection.execute(query, parameters).fetchall()
        finally:
            connection.close()

    @staticmethod
    def _requeue_expired(connection: sqlite3.Connection, now: str) -> int:
        result = connection.execute(
            """
            UPDATE tasks
            SET status = ?, worker_id = NULL, lease_expires_at = NULL,
                lease_token = NULL, updated_at = ?
            WHERE status = ?
              AND (lease_expires_at IS NULL OR lease_expires_at <= ?)
            """,
            (
                TaskStatus.PENDING.value,
                now,
                TaskStatus.RUNNING.value,
                now,
            ),
        )
        return result.rowcount

    def requeue_expired_tasks(self) -> int:
        """Return expired running tasks to pending, atomically."""
        now = _timestamp()
        with self._transaction() as connection:
            return self._requeue_expired(connection, now)

    def claim_next_task(
        self,
        worker_id: str,
        *,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
        task_type: str | None = None,
    ) -> Task | None:
        normalized_worker_id = worker_id.strip()
        if not normalized_worker_id:
            raise ValueError("Worker identifier must not be empty")
        normalized_task_type = task_type.strip() if task_type is not None else None
        if normalized_task_type == "":
            raise ValueError("Task type filter must not be empty")

        with self._transaction() as connection:
            now = _timestamp()
            lease_expires_at = _lease_expiry(lease_seconds)
            self._requeue_expired(connection, now)
            if normalized_task_type is None:
                row = connection.execute(
                    """
                    SELECT id FROM tasks
                    WHERE status = ?
                    ORDER BY created_at, id
                    LIMIT 1
                    """,
                    (TaskStatus.PENDING.value,),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT id FROM tasks
                    WHERE status = ? AND task_type = ?
                    ORDER BY created_at, id
                    LIMIT 1
                    """,
                    (TaskStatus.PENDING.value, normalized_task_type),
                ).fetchone()
            if row is None:
                return None

            now = _timestamp()
            lease_token = str(uuid.uuid4())
            result = connection.execute(
                """
                UPDATE tasks SET status = ?, worker_id = ?, updated_at = ?,
                    lease_expires_at = ?, lease_token = ?
                WHERE id = ? AND status = ?
                """,
                (
                    TaskStatus.RUNNING.value,
                    normalized_worker_id,
                    now,
                    lease_expires_at,
                    lease_token,
                    row["id"],
                    TaskStatus.PENDING.value,
                ),
            )
            if result.rowcount != 1:
                raise TaskConflictError("Task was claimed by another worker")
            claimed_row = connection.execute(
                "SELECT * FROM tasks WHERE id = ?", (row["id"],)
            ).fetchone()
        assert claimed_row is not None
        return Task.from_row(claimed_row)

    def heartbeat_task(
        self,
        task_id: str,
        *,
        worker_id: str,
        lease_token: str,
        lease_seconds: float = DEFAULT_LEASE_SECONDS,
    ) -> Task:
        """Renew a task lease only while its current owner still holds it."""
        normalized_worker_id = worker_id.strip()
        if not normalized_worker_id or not lease_token:
            raise ValueError("Worker identifier and lease token are required")

        with self._transaction() as connection:
            now = _timestamp()
            lease_expires_at = _lease_expiry(lease_seconds)
            result = connection.execute(
                """
                UPDATE tasks
                SET lease_expires_at = CASE
                        WHEN lease_expires_at > ? THEN lease_expires_at
                        ELSE ?
                    END,
                    updated_at = ?
                WHERE id = ? AND status = ? AND worker_id = ?
                  AND lease_token = ? AND lease_expires_at > ?
                """,
                (
                    lease_expires_at,
                    lease_expires_at,
                    now,
                    task_id,
                    TaskStatus.RUNNING.value,
                    normalized_worker_id,
                    lease_token,
                    now,
                ),
            )
            if result.rowcount != 1:
                exists = connection.execute(
                    "SELECT 1 FROM tasks WHERE id = ?", (task_id,)
                ).fetchone()
                if exists is None:
                    raise TaskNotFoundError(f"Task {task_id!r} was not found")
                raise TaskConflictError("Task lease is no longer owned by this worker")
            row = connection.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
        assert row is not None
        return Task.from_row(row)

    def update_status(
        self,
        task_id: str,
        status: TaskStatus | str,
        *,
        worker_id: str,
        lease_token: str,
        result_json: str | None = None,
        error_message: str | None = None,
    ) -> Task:
        target_status = _coerce_status(status)
        normalized_worker_id = worker_id.strip()
        if not normalized_worker_id or not lease_token:
            raise ValueError("Worker identifier and lease token are required")
        if target_status not in (TaskStatus.COMPLETED, TaskStatus.FAILED):
            raise InvalidTaskTransitionError(
                "Workers can only finish a running task as completed or failed"
            )
        if target_status is TaskStatus.COMPLETED and error_message is not None:
            raise InvalidTaskTransitionError(
                "Completed tasks cannot include an error message"
            )
        if target_status is TaskStatus.FAILED and result_json is not None:
            raise InvalidTaskTransitionError("Failed tasks cannot include a result")
        if result_json is not None:
            try:
                json.loads(result_json)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError("Task result must be valid JSON") from exc

        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise TaskNotFoundError(f"Task {task_id!r} was not found")
            if row["status"] != TaskStatus.RUNNING.value:
                raise InvalidTaskTransitionError(
                    f"Cannot change task from {row['status']} to {target_status.value}"
                )
            if row["worker_id"] != normalized_worker_id:
                raise TaskConflictError("Task is owned by a different worker")
            if row["lease_token"] != lease_token:
                raise TaskConflictError("Task lease is no longer owned by this worker")

            now = _timestamp()
            result = connection.execute(
                """
                UPDATE tasks
                SET status = ?, updated_at = ?, lease_expires_at = NULL,
                    lease_token = NULL, result_json = ?, error_message = ?
                WHERE id = ? AND status = ? AND worker_id = ?
                  AND lease_token = ? AND lease_expires_at > ?
                """,
                (
                    target_status.value,
                    now,
                    result_json,
                    error_message,
                    task_id,
                    TaskStatus.RUNNING.value,
                    normalized_worker_id,
                    lease_token,
                    now,
                ),
            )
            if result.rowcount != 1:
                raise TaskConflictError("Task changed before the update completed")
            updated_row = connection.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
        assert updated_row is not None
        return Task.from_row(updated_row)

