from __future__ import annotations

import sqlite3
import tempfile
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from app.tasks import (
    InvalidTaskTransitionError,
    TaskConflictError,
    TaskStatus,
    TaskStore,
)


class TaskStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "tasks.sqlite3"
        self.store = TaskStore(self.database_path)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_create_generates_id_and_list_returns_persisted_task(self) -> None:
        task = self.store.create_task("  Prepare release notes  ")

        self.assertEqual(str(uuid.UUID(task.id)), task.id)
        self.assertEqual("Prepare release notes", task.title)
        self.assertEqual(TaskStatus.PENDING, task.status)
        self.assertIsNone(task.worker_id)
        self.assertIsNone(task.task_type)
        self.assertIsNone(task.task)
        self.assertEqual([task], self.store.list_tasks())
        self.assertEqual([task], self.store.list_tasks(TaskStatus.PENDING))

    def test_typed_task_content_is_persisted(self) -> None:
        task = self.store.create_task(
            "Analyze PHP file",
            task_type="php",
            task=r"C:\repo\src\index.php",
        )

        reopened_store = TaskStore(self.database_path)
        persisted = reopened_store.list_tasks()[0]

        self.assertEqual("php", task.task_type)
        self.assertEqual(r"C:\repo\src\index.php", task.task)
        self.assertEqual(task, persisted)

    def test_task_type_and_task_must_be_provided_together(self) -> None:
        with self.assertRaises(ValueError):
            self.store.create_task("Incomplete", task_type="php")
        with self.assertRaises(ValueError):
            self.store.create_task("Incomplete", task="src/index.php")
        self.assertEqual([], self.store.list_tasks())

    def test_empty_title_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.create_task("   ")
        self.assertEqual([], self.store.list_tasks())

    def test_task_survives_reopening_the_database(self) -> None:
        task = self.store.create_task("Persist across restarts")

        reopened_store = TaskStore(self.database_path)

        self.assertEqual([task], reopened_store.list_tasks())

    def test_only_owner_can_finish_a_claimed_task(self) -> None:
        created = self.store.create_task("Run the import")
        claimed = self.store.claim_next_task("worker-a")
        self.assertIsNotNone(claimed)
        assert claimed is not None
        self.assertEqual(created.id, claimed.id)
        self.assertEqual(TaskStatus.RUNNING, claimed.status)
        self.assertEqual("worker-a", claimed.worker_id)

        with self.assertRaises(TaskConflictError):
            self.store.update_status(
                claimed.id,
                TaskStatus.COMPLETED,
                worker_id="worker-b",
                lease_token=claimed.lease_token or "",
            )

        completed = self.store.update_status(
            claimed.id,
            TaskStatus.COMPLETED,
            worker_id="worker-a",
            lease_token=claimed.lease_token or "",
        )
        self.assertEqual(TaskStatus.COMPLETED, completed.status)
        self.assertEqual([], self.store.list_tasks(TaskStatus.PENDING))

    def test_claiming_twice_does_not_return_same_task(self) -> None:
        task = self.store.create_task("Run once")

        first_claim = self.store.claim_next_task("worker-a")
        second_claim = self.store.claim_next_task("worker-b")

        self.assertIsNotNone(first_claim)
        assert first_claim is not None
        self.assertEqual(task.id, first_claim.id)
        self.assertIsNone(second_claim)

    def test_claim_type_filter_skips_other_task_types(self) -> None:
        python_task = self.store.create_task(
            "Python task", task_type="python", task="src/main.py"
        )
        php_task = self.store.create_task(
            "PHP task", task_type="php", task="src/index.php"
        )

        claim = self.store.claim_next_task("worker-php", task_type="php")

        self.assertIsNotNone(claim)
        assert claim is not None
        self.assertEqual(php_task.id, claim.id)
        self.assertEqual("php", claim.task_type)
        self.assertEqual("src/index.php", claim.task)
        self.assertEqual(TaskStatus.PENDING, self.store.list_tasks()[0].status)
        self.assertEqual(python_task.id, self.store.list_tasks()[0].id)

    def test_concurrent_workers_cannot_claim_the_same_task(self) -> None:
        task = self.store.create_task("Competing workers")
        barrier = Barrier(2)

        def claim(worker_id: str):
            barrier.wait(timeout=3)
            return self.store.claim_next_task(worker_id)

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(claim, ("worker-a", "worker-b")))

        claimed = [result for result in results if result is not None]
        self.assertEqual(1, len(claimed))
        self.assertEqual(task.id, claimed[0].id)
        self.assertIn(claimed[0].worker_id, ("worker-a", "worker-b"))

    def test_invalid_transition_leaves_task_unchanged(self) -> None:
        task = self.store.create_task("Do not skip claiming")

        with self.assertRaises(InvalidTaskTransitionError):
            self.store.update_status(
                task.id,
                TaskStatus.COMPLETED,
                worker_id="worker-a",
                lease_token="not-claimed",
            )

        self.assertEqual(TaskStatus.PENDING, self.store.list_tasks()[0].status)

    def test_failed_status_is_supported(self) -> None:
        self.store.create_task("Fail safely")
        claimed = self.store.claim_next_task("worker-a")
        assert claimed is not None

        failed = self.store.update_status(
            claimed.id,
            "failed",
            worker_id="worker-a",
            lease_token=claimed.lease_token or "",
        )

        self.assertEqual(TaskStatus.FAILED, failed.status)

    def test_heartbeat_renews_lease(self) -> None:
        self.store.create_task("Long running task")
        claimed = self.store.claim_next_task("worker-a", lease_seconds=0.1)
        assert claimed is not None
        original_expiry = claimed.lease_expires_at

        renewed = self.store.heartbeat_task(
            claimed.id,
            worker_id="worker-a",
            lease_token=claimed.lease_token or "",
            lease_seconds=2.0,
        )
        time.sleep(0.15)

        self.assertGreater(renewed.lease_expires_at or "", original_expiry or "")
        self.assertIsNone(self.store.claim_next_task("worker-b"))

    def test_expired_lease_is_requeued_and_can_be_claimed_again(self) -> None:
        self.store.create_task("Retry after worker crash")
        first_claim = self.store.claim_next_task("worker-a", lease_seconds=0.05)
        assert first_claim is not None
        time.sleep(0.08)

        self.assertEqual(1, self.store.requeue_expired_tasks())
        pending = self.store.list_tasks(TaskStatus.PENDING)[0]
        self.assertIsNone(pending.worker_id)
        self.assertIsNone(pending.lease_token)
        self.assertIsNone(pending.lease_expires_at)

        second_claim = self.store.claim_next_task("worker-b")
        assert second_claim is not None
        self.assertEqual(first_claim.id, second_claim.id)
        self.assertNotEqual(first_claim.lease_token, second_claim.lease_token)

    def test_expired_worker_cannot_save_after_reclaim(self) -> None:
        self.store.create_task("Fence stale worker")
        old_claim = self.store.claim_next_task("worker-a", lease_seconds=0.05)
        assert old_claim is not None
        time.sleep(0.08)
        new_claim = self.store.claim_next_task("worker-b")
        assert new_claim is not None

        with self.assertRaises(TaskConflictError):
            self.store.update_status(
                old_claim.id,
                TaskStatus.COMPLETED,
                worker_id="worker-a",
                lease_token=old_claim.lease_token or "",
            )

        self.assertEqual(TaskStatus.RUNNING, self.store.list_tasks()[0].status)
        self.assertEqual("worker-b", self.store.list_tasks()[0].worker_id)
        completed = self.store.update_status(
            new_claim.id,
            TaskStatus.COMPLETED,
            worker_id="worker-b",
            lease_token=new_claim.lease_token or "",
        )
        self.assertEqual(TaskStatus.COMPLETED, completed.status)

    def test_reopening_preserves_an_unexpired_lease(self) -> None:
        self.store.create_task("Keep lease after manager restart")
        claimed = self.store.claim_next_task("worker-a", lease_seconds=30)
        assert claimed is not None

        reopened_store = TaskStore(self.database_path)

        resumed = reopened_store.list_tasks()[0]
        self.assertEqual(TaskStatus.RUNNING, resumed.status)
        self.assertEqual(claimed.lease_token, resumed.lease_token)
        self.assertEqual(claimed.lease_expires_at, resumed.lease_expires_at)
        self.assertIsNone(reopened_store.claim_next_task("worker-b"))

    def test_legacy_database_is_migrated_without_dropping_running_task(self) -> None:
        legacy_database_path = Path(self.temporary_directory.name) / "legacy.sqlite3"
        connection = sqlite3.connect(legacy_database_path)
        connection.execute(
            """
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL CHECK (length(trim(title)) > 0),
                status TEXT NOT NULL CHECK (
                    status IN ('pending', 'running', 'completed', 'failed')
                ),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                worker_id TEXT
            )
            """
        )
        connection.execute(
            """INSERT INTO tasks
               (id, title, status, created_at, updated_at, worker_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            ("legacy-id", "Legacy running task", "running", "old", "old", "worker-a"),
        )
        connection.commit()
        connection.close()

        migrated_store = TaskStore(legacy_database_path)

        migrated = migrated_store.list_tasks()[0]
        self.assertEqual(TaskStatus.RUNNING, migrated.status)
        self.assertIsNone(migrated.task_type)
        self.assertIsNone(migrated.task)
        self.assertIsNotNone(migrated.lease_token)
        self.assertIsNotNone(migrated.lease_expires_at)
        self.assertEqual(0, migrated_store.requeue_expired_tasks())


if __name__ == "__main__":
    unittest.main()
