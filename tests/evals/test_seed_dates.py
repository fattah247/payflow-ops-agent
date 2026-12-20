"""The seeder asks for settlement reports by the UTC day of each payout, never its local date."""

import datetime as dt
import importlib.util
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SEEDER = Path(__file__).parents[2] / "evals" / "seed" / "seed_payflow.py"


@pytest.fixture
def seeder(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The seeding script, loaded with dummy keys; nothing here reaches PayFlow."""
    for name in (
        "PAYFLOW_OPERATOR_KEY",
        "PAYFLOW_PROVIDER_SIM_KEY",
        "PAYFLOW_BANK_SIM_KEY",
        "PAYFLOW_PROVIDER_WEBHOOK_SECRET",
    ):
        monkeypatch.setenv(name, "dummy")
    spec = importlib.util.spec_from_file_location("seed_payflow_under_test", SEEDER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses look the module up by name while it loads.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def local_zone(monkeypatch: pytest.MonkeyPatch, zone: str) -> None:
    monkeypatch.setenv("TZ", zone)
    time.tzset()


@pytest.fixture(autouse=True)
def restore_zone() -> Iterator[None]:
    yield
    time.tzset()


def batch(
    batch_id: str, in_transit_at: str | None, created_at: str | None = None
) -> dict[str, Any]:
    return {"id": batch_id, "inTransitAt": in_transit_at, "createdAt": created_at}


def test_jakarta_early_morning_uses_the_utc_day(
    seeder: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_zone(monkeypatch, "Asia/Jakarta")
    # 03:30 on 21 Dec in Jakarta is still 20 Dec in UTC, where the simulator filed the payout.
    settled = [batch("b1", "2026-12-20T20:30:00Z")]
    assert seeder.report_days(settled) == [dt.date(2026, 12, 20)]


def test_each_payout_day_gets_its_own_report(seeder: ModuleType) -> None:
    settled = [
        batch("b1", "2026-12-20T23:59:30Z"),
        batch("b2", "2026-12-21T00:00:10Z"),
        batch("b3", None, created_at="2026-12-21T00:00:05+00:00"),
    ]
    assert seeder.report_days(settled) == [dt.date(2026, 12, 20), dt.date(2026, 12, 21)]


def test_no_timestamps_falls_back_to_today_in_utc(seeder: ModuleType) -> None:
    assert seeder.report_days([batch("b1", None)], today=lambda: dt.date(2026, 1, 2)) == [
        dt.date(2026, 1, 2)
    ]


def zone_off_utc_today() -> str:
    """A zone whose local date differs from the UTC date at this moment, whenever the test runs."""
    return "Etc/GMT+12" if dt.datetime.now(dt.UTC).hour < 12 else "Etc/GMT-14"


def test_the_report_requested_is_the_payout_day_not_the_local_date(
    seeder: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_zone(monkeypatch, zone_off_utc_today())
    payout_day = dt.datetime.now(dt.UTC).date()
    assert dt.date.today() != payout_day
    requested: list[str] = []

    def call(method: str, path: str, **kwargs: Any) -> Any:
        if path == "/api/settlements/batches":
            stamp = f"{payout_day.isoformat()}T12:00:00Z"
            return seeder.Response(200, {}, [batch("b1", stamp), batch("other", stamp)])
        if path == "/provider-sim/v1/reports/settlement":
            requested.append(kwargs["query"]["date"])
            return seeder.Response(200, {}, {"rows": [], "payouts": []})
        assert path == "/api/reconciliation/reports"
        return seeder.Response(201, {}, {})

    monkeypatch.setattr(seeder, "call", call)
    merchant = type("M", (), {"id": "seed-healthy-reconciled"})()
    seeder.import_settlement_reports([merchant], ["b1"])
    assert requested == [payout_day.isoformat()]
