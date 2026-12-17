from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import delete

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.session import SessionLocal, init_db
from app.main import app
from app.models.user import User


def test_fastapi_endpoints_crud_and_summary():
    init_db()
    with SessionLocal() as db:
        db.execute(delete(User).where(User.employee_code.like("TEST_P4_%")))
        db.commit()

    with TestClient(app) as client:
        # Health
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        # System Status
        r_sys = client.get("/api/system/status")
        assert r_sys.status_code == 200
        sys_data = r_sys.json()
        assert "gpu" in sys_data and "recognition" in sys_data

        # Create User
        r_create = client.post(
            "/api/users",
            json={
                "employee_code": "TEST_P4_100",
                "full_name": "Dewi Lestari",
                "email": "dewi.p4@example.com",
                "department": "Engineering",
                "role": "employee",
            },
        )
        assert r_create.status_code == 201
        user = r_create.json()
        user_id = user["id"]
        assert user["face_enrolled"] is False

        # List & Search Users
        r_list = client.get("/api/users", params={"search": "TEST_P4_100"})
        assert r_list.status_code == 200
        assert len(r_list.json()) == 1

        # Update User
        r_patch = client.patch(f"/api/users/{user_id}", json={"department": "AI Research"})
        assert r_patch.status_code == 200
        assert r_patch.json()["department"] == "AI Research"

        # Dashboard Summary
        r_dash = client.get("/api/dashboard/summary")
        assert r_dash.status_code == 200
        dash = r_dash.json()
        assert dash["total_users"] >= 1
        assert len(dash["weekly_chart"]) == 7

        # Settings GET & PATCH
        r_set = client.get("/api/settings")
        assert r_set.status_code == 200
        r_set_upd = client.patch("/api/settings", json={"late_grace_minutes": 20})
        assert r_set_upd.status_code == 200
        assert r_set_upd.json()["late_grace_minutes"] == 20

        # Delete User
        r_del = client.delete(f"/api/users/{user_id}")
        assert r_del.status_code == 204
