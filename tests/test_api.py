from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app.api.main import create_app
from app.tasks import TaskStatus, TaskStore


class InProcessClient:
    """Small synchronous wrapper over an in-process ASGI transport."""

    def __init__(self, app) -> None:
        self.app = app

    def request(self, method: str, url: str, **kwargs):
        async def send_request():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(send_request())

    def get(self, url: str, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs):
        return self.request("POST", url, **kwargs)

    def close(self) -> None:
        pass


class TaskApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "tasks.sqlite3"
        self.store = TaskStore(database_path)
        self.app = create_app(self.store)
        self.client = InProcessClient(self.app)
        self.environment = patch.dict(
            os.environ,
            {
                "AI_MANAGER_ADMIN_TOKEN": "manager-secret",
                "AI_MANAGER_WORKER_TOKENS": json.dumps(
                    {"worker-a": "secret-a", "worker-b": "secret-b"}
                )
            },
        )
        self.environment.start()

    def tearDown(self) -> None:
        self.environment.stop()
        self.client.close()
        self.temporary_directory.cleanup()

    @staticmethod
    def auth(worker_id: str = "worker-a") -> dict[str, str]:
        token = "secret-a" if worker_id == "worker-a" else "secret-b"
        return {"Authorization": f"Bearer {token}"}

    @staticmethod
    def admin_auth(token: str = "manager-secret") -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def create_and_claim(self, lease_seconds: float = 60.0) -> dict[str, object]:
        created = self.client.post(
            "/api/v1/tasks",
            json={"title": "API task"},
            headers=self.admin_auth(),
        )
        self.assertEqual(201, created.status_code)
        claim = self.client.post(
            "/api/v1/worker/claim",
            json={"worker_id": "worker-a", "lease_seconds": lease_seconds},
            headers=self.auth(),
        )
        self.assertEqual(200, claim.status_code)
        response = claim.json()
        assert response is not None
        return response

    def test_health_create_claim_heartbeat_and_complete(self) -> None:
        self.assertEqual({"status": "ok"}, self.client.get("/health").json())
        claimed = self.create_and_claim()
        self.assertIsNone(claimed["task_type"])
        self.assertIsNone(claimed["task"])

        heartbeat = self.client.post(
            "/api/v1/worker/heartbeat",
            json={
                "task_id": claimed["id"],
                "worker_id": "worker-a",
                "lease_token": claimed["lease_token"],
                "lease_seconds": 120,
            },
            headers=self.auth(),
        )
        self.assertEqual(200, heartbeat.status_code)

        result = {"records_processed": 17, "ok": True}
        completed = self.client.post(
            "/api/v1/worker/complete",
            json={
                "task_id": claimed["id"],
                "worker_id": "worker-a",
                "lease_token": claimed["lease_token"],
                "result": result,
            },
            headers=self.auth(),
        )
        duplicate = self.client.post(
            "/api/v1/worker/complete",
            json={
                "task_id": claimed["id"],
                "worker_id": "worker-a",
                "lease_token": claimed["lease_token"],
                "result": result,
            },
            headers=self.auth(),
        )
        self.assertEqual(200, completed.status_code)
        self.assertEqual(409, duplicate.status_code)
        self.assertEqual("completed", completed.json()["status"])
        self.assertEqual(result, completed.json()["result"])
        self.assertEqual(TaskStatus.COMPLETED, self.store.list_tasks()[0].status)
        self.assertEqual(
            result, json.loads(self.store.list_tasks()[0].result_json or "null")
        )

    def test_typed_task_creation_and_claim_response_fields(self) -> None:
        created = self.client.post(
            "/api/v1/tasks",
            json={
                "title": "Analyze PHP file",
                "task_type": "php",
                "task": r"C:\repo\src\index.php",
            },
            headers=self.admin_auth(),
        )
        claim = self.client.post(
            "/api/v1/worker/claim",
            json={"worker_id": "worker-a", "task_type": "php"},
            headers=self.auth(),
        )

        self.assertEqual(201, created.status_code)
        self.assertEqual("php", created.json()["task_type"])
        self.assertEqual(r"C:\repo\src\index.php", created.json()["task"])
        self.assertEqual(200, claim.status_code)
        claimed = claim.json()
        self.assertEqual("php", claimed["task_type"])
        self.assertEqual(r"C:\repo\src\index.php", claimed["task"])
        self.assertEqual("running", claimed["status"])
        self.assertIsNotNone(claimed["id"])
        self.assertIsNotNone(claimed["lease_expires_at"])
        self.assertIsNotNone(claimed["lease_token"])

    def test_typed_claim_skips_other_task_types_and_legacy_tasks(self) -> None:
        legacy = self.client.post(
            "/api/v1/tasks",
            json={"title": "Legacy title-only task"},
            headers=self.admin_auth(),
        )
        python = self.client.post(
            "/api/v1/tasks",
            json={"title": "Python task", "task_type": "python", "task": "x.py"},
            headers=self.admin_auth(),
        )
        no_php_task = self.client.post(
            "/api/v1/worker/claim",
            json={"worker_id": "worker-a", "task_type": "php"},
            headers=self.auth(),
        )
        claim_python = self.client.post(
            "/api/v1/worker/claim",
            json={"worker_id": "worker-a", "task_type": "python"},
            headers=self.auth(),
        )

        self.assertEqual(201, legacy.status_code)
        self.assertEqual(201, python.status_code)
        self.assertIsNone(no_php_task.json())
        self.assertEqual(python.json()["id"], claim_python.json()["id"])
        self.assertEqual("python", claim_python.json()["task_type"])
        self.assertEqual("pending", self.store.list_tasks()[0].status.value)

    def test_task_type_and_task_must_be_provided_together_via_api(self) -> None:
        only_type = self.client.post(
            "/api/v1/tasks",
            json={"title": "Incomplete", "task_type": "php"},
            headers=self.admin_auth(),
        )
        only_task = self.client.post(
            "/api/v1/tasks",
            json={"title": "Incomplete", "task": "src/index.php"},
            headers=self.admin_auth(),
        )

        self.assertEqual(422, only_type.status_code)
        self.assertEqual(422, only_task.status_code)
        self.assertEqual([], self.store.list_tasks())

    def test_task_creation_requires_manager_token_separate_from_worker_tokens(
        self,
    ) -> None:
        request_body = {"title": "Protected task"}
        unauthorized_responses = (
            self.client.post("/api/v1/tasks", json=request_body),
            self.client.post(
                "/api/v1/tasks",
                json=request_body,
                headers=self.admin_auth("wrong-manager-token"),
            ),
            self.client.post(
                "/api/v1/tasks",
                json=request_body,
                headers=self.auth("worker-a"),
            ),
        )

        self.assertEqual(
            [401, 401, 401],
            [response.status_code for response in unauthorized_responses],
        )
        self.assertNotIn("wrong-manager-token", unauthorized_responses[1].text)
        self.assertEqual([], self.store.list_tasks())

    def test_missing_manager_token_configuration_fails_closed(self) -> None:
        with patch.dict(os.environ, {"AI_MANAGER_ADMIN_TOKEN": ""}):
            response = self.client.post(
                "/api/v1/tasks",
                json={"title": "Must not be created"},
                headers=self.admin_auth(),
            )

        self.assertEqual(503, response.status_code)
        self.assertEqual([], self.store.list_tasks())

    def test_fail_persists_error_and_duplicate_result_conflicts(self) -> None:
        claimed = self.create_and_claim()
        failure = {
            "task_id": claimed["id"],
            "worker_id": "worker-a",
            "lease_token": claimed["lease_token"],
            "error": "Input file was invalid",
        }

        failed = self.client.post(
            "/api/v1/worker/fail", json=failure, headers=self.auth()
        )
        duplicate = self.client.post(
            "/api/v1/worker/fail", json=failure, headers=self.auth()
        )

        self.assertEqual(200, failed.status_code)
        self.assertEqual("failed", failed.json()["status"])
        self.assertEqual("Input file was invalid", failed.json()["error_message"])
        self.assertEqual(409, duplicate.status_code)

    def test_worker_routes_reject_missing_and_wrong_identity_auth(self) -> None:
        payload = {"worker_id": "worker-a"}
        task_reference = {
            "task_id": "12345678-1234-5678-1234-567812345678",
            "worker_id": "worker-a",
            "lease_token": "lease-token",
        }
        unauthenticated_requests = (
            ("/api/v1/worker/claim", payload),
            ("/api/v1/worker/heartbeat", {**task_reference}),
            ("/api/v1/worker/complete", {**task_reference, "result": {}}),
            ("/api/v1/worker/fail", {**task_reference, "error": "failed"}),
        )
        for path, body in unauthenticated_requests:
            with self.subTest(path=path):
                self.assertEqual(
                    401,
                    self.client.post(path, json=body).status_code,
                )
        self.assertEqual(
            401,
            self.client.post(
                "/api/v1/worker/claim",
                json=payload,
                headers=self.auth("worker-b"),
            ).status_code,
        )
        self.assertEqual(
            401,
            self.client.post(
                "/api/v1/worker/claim",
                json=payload,
                headers=self.admin_auth(),
            ).status_code,
        )

    def test_missing_worker_token_configuration_fails_closed(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            response = self.client.post(
                "/api/v1/worker/claim",
                json={"worker_id": "worker-a"},
                headers={"Authorization": "Bearer secret-a"},
            )

        self.assertEqual(503, response.status_code)

    def test_invalid_request_data_returns_422(self) -> None:
        blank_title = self.client.post(
            "/api/v1/tasks",
            json={"title": "  "},
            headers=self.admin_auth(),
        )
        bad_claim = self.client.post(
            "/api/v1/worker/claim",
            json={"worker_id": "worker-a", "lease_seconds": 0},
            headers=self.auth(),
        )
        bad_result = self.client.post(
            "/api/v1/worker/complete",
            json={
                "task_id": "not-a-uuid",
                "worker_id": "worker-a",
                "lease_token": "token",
                "result": "must be an object",
            },
            headers=self.auth(),
        )

        self.assertEqual(422, blank_title.status_code)
        self.assertEqual(422, bad_claim.status_code)
        self.assertEqual(422, bad_result.status_code)

    def test_expired_lease_rejects_completion_then_can_be_reclaimed(self) -> None:
        claimed = self.create_and_claim(lease_seconds=0.05)
        time.sleep(0.08)
        stale_completion = self.client.post(
            "/api/v1/worker/complete",
            json={
                "task_id": claimed["id"],
                "worker_id": "worker-a",
                "lease_token": claimed["lease_token"],
                "result": {"stale": True},
            },
            headers=self.auth(),
        )
        reclaimed = self.client.post(
            "/api/v1/worker/claim",
            json={"worker_id": "worker-b"},
            headers=self.auth("worker-b"),
        )

        self.assertEqual(409, stale_completion.status_code)
        self.assertEqual(200, reclaimed.status_code)
        self.assertEqual("worker-b", reclaimed.json()["worker_id"])
        self.assertNotEqual(
            claimed["lease_token"], reclaimed.json()["lease_token"]
        )


if __name__ == "__main__":
    unittest.main()
