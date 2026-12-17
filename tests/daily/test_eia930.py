import ast
import builtins
import hashlib
import io
import json
import socket
import tokenize

import numpy as np
import pandas as pd
import pytest

from componergy.daily import config
from componergy.daily.data import eia930

AGENT = "componergy-test (mailto:tester@example.test)"
ALLOW_ALL = b"User-agent: *\nDisallow: /private/\n"
BLOCK = b"User-agent: *\nDisallow: /electricity/gridmonitor/sixMonthFiles/\n"
COLUMNS = [
    "Balancing Authority",
    "Data Date",
    "Hour Number",
    "Local Time at End of Hour",
    "UTC Time at End of Hour",
    "Demand Forecast (MW)",
    "Demand (MW)",
    "Net Generation (MW)",
    "Total Interchange (MW)",
    "Net Generation (MW) from Natural Gas",
    "Net Generation (MW) from Other Fuel Sources",
    "Demand (MW) (Adjusted)",
]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access in a test")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "EIA930_RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(config, "EIA930_CISO_PATH", tmp_path / "ciso.csv")
    monkeypatch.setattr(config, "EIA930_ROBOTS_LOG", tmp_path / "logs" / "robots.json")
    monkeypatch.setattr(config, "EIA930_LOG", tmp_path / "logs" / "run.json")
    monkeypatch.setattr(config, "OUT_TABLES", tmp_path / "tables")
    monkeypatch.setattr(config, "DOWNLOAD_MANIFEST_PATH", tmp_path / "manifest.json")


class FakeResponse:
    def __init__(self, status_code=200, body=b"", headers=None):
        self.status_code = status_code
        self.body = body
        self.headers = dict(headers or {})
        if status_code == 200:
            self.headers.setdefault("Content-Length", str(len(body)))

    def iter_content(self, chunk_size=1):
        for start in range(0, len(self.body), 7):
            yield self.body[start : start + 7]

    def close(self):
        pass


class FakeSession:
    def __init__(self, robots_body=ALLOW_ALL, file_response=None):
        self.robots_body = robots_body
        self.file_response = file_response
        self.urls = []

    def get(self, url, headers=None, stream=None, timeout=None, allow_redirects=None):
        assert allow_redirects is False
        self.urls.append(url)
        if url == eia930.ROBOTS_URL:
            return FakeResponse(200, self.robots_body)
        if self.file_response is not None:
            return self.file_response
        return FakeResponse(200, b"a,b\n1,2\n")


def fetch_all(session):
    return eia930.download(AGENT, session=session, sleep=lambda s: None)


def test_allow_list():
    assert len(eia930.ALLOWLIST) == 21
    assert len(set(eia930.ALLOWLIST)) == 21
    assert eia930.ALLOWLIST[0] == "EIA930_BALANCE_2015_Jul_Dec.csv"
    assert eia930.ALLOWLIST[-1] == "EIA930_BALANCE_2025_Jul_Dec.csv"
    assert not any("2026" in n for n in eia930.ALLOWLIST)


@pytest.mark.parametrize(
    "name",
    [
        "EIA930_INTERCHANGE_2025_Jan_Jun.csv",
        "EIA930_SUBREGION_2025_Jan_Jun.csv",
        "EIA930_BALANCE_2026_Jan_Jun.csv",
        "EIA930_BALANCE_2026_Jul_Dec.csv",
        "eia930_balance_2025_jan_jun.csv",
        eia930.BASE_URL + "EIA930_BALANCE_2025_Jan_Jun.csv",
        "../eia930/EIA930_BALANCE_2025_Jan_Jun.csv",
        "",
    ],
)
def test_assert_allowed_rejects(name):
    with pytest.raises(eia930.HoldoutViolation):
        eia930.assert_allowed(name)


def test_assert_allowed_accepts_all():
    for name in eia930.ALLOWLIST:
        assert eia930.assert_allowed(name) == name


def test_confirm_phase_is_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREREG_HASH", None)
    with pytest.raises(eia930.HoldoutViolation):
        eia930.phase_gate("confirm")
    prereg = tmp_path / "PREREG.md"
    prereg.write_text("plan")
    monkeypatch.setattr(config, "PREREG_PATH", prereg)
    monkeypatch.setattr(config, "PREREG_HASH", "0" * 64)
    with pytest.raises(eia930.HoldoutViolation):
        eia930.phase_gate("confirm")
    monkeypatch.setattr(config, "PREREG_HASH", hashlib.sha256(b"plan").hexdigest())
    with pytest.raises(NotImplementedError):
        eia930.phase_gate("confirm")
    with pytest.raises(eia930.HoldoutViolation):
        eia930.run(AGENT, phase="other", session=FakeSession())


def test_robots_first_then_exactly_the_21_files():
    session = FakeSession()
    fetch_all(session)
    assert session.urls[0] == eia930.ROBOTS_URL
    assert session.urls[1:] == [eia930.BASE_URL + n for n in eia930.ALLOWLIST]
    entries = json.loads(config.DOWNLOAD_MANIFEST_PATH.read_text())
    assert len(entries) == 22
    assert len({e["destination"] for e in entries}) == 22


def test_disallowed_directory_requests_no_file():
    session = FakeSession(robots_body=BLOCK)
    with pytest.raises(eia930.Stop, match="Disallow"):
        fetch_all(session)
    assert session.urls == [eia930.ROBOTS_URL]


def test_second_run_makes_no_request():
    fetch_all(FakeSession())
    again = FakeSession()
    fetch_all(again)
    assert again.urls == []


def test_same_size_different_content_is_fetched_again():
    fetch_all(FakeSession())
    eia930.raw_path(eia930.ALLOWLIST[3]).write_bytes(b"a,b\n9,9\n")
    again = FakeSession()
    fetch_all(again)
    assert again.urls == [eia930.ROBOTS_URL, eia930.BASE_URL + eia930.ALLOWLIST[3]]


def test_cross_host_redirect_stops():
    moved = FakeResponse(302, headers={"Location": "https://other.example.test/" + eia930.ALLOWLIST[0]})
    session = FakeSession(file_response=moved)
    with pytest.raises(eia930.Stop, match="another host"):
        fetch_all(session)
    assert len(session.urls) == 2


def test_non_200_file_stops():
    session = FakeSession(file_response=FakeResponse(404))
    with pytest.raises(eia930.Stop, match="404"):
        fetch_all(session)
    assert len(session.urls) == 2


def test_user_agent_without_contact_stops_before_any_request():
    session = FakeSession()
    with pytest.raises(eia930.Stop, match="contact"):
        eia930.download("componergy-daily", session=session)
    assert session.urls == []


def test_header_only(tmp_path, monkeypatch, capsys):
    name = eia930.ALLOWLIST[0]
    path = eia930.raw_path(name)
    path.parent.mkdir(parents=True)
    path.write_text("Balancing Authority,Demand (MW)\nSENTINEL,1\nSENTINEL,2\n")
    calls = []

    class Spy:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def readline(self):
            calls.append("readline")
            return self.handle.readline()

    monkeypatch.setattr(eia930, "open", lambda *a, **k: Spy(builtins.open(*a, **k)), raising=False)
    line, columns = eia930.read_header(name)
    assert columns == ["Balancing Authority", "Demand (MW)"]
    assert calls == ["readline"]
    assert "SENTINEL" not in line + "".join(columns) + capsys.readouterr().out


def test_date_guard_stops_on_2026():
    name = eia930.ALLOWLIST[-1]
    path = eia930.raw_path(name)
    path.parent.mkdir(parents=True)
    path.write_text(
        "Data Date,Local Time at End of Hour,Demand (MW)\n"
        "01/01/2026,01/01/2026 1:00:00 AM,98765\n"
    )
    roles = {"data_date": "Data Date", "local_time": "Local Time at End of Hour"}
    with pytest.raises(eia930.Stop) as error:
        eia930.date_guard(name, roles)
    assert str(error.value) == f"{name}: local date 2026-01-01 is after 2025-12-31"


def test_date_guard_passes_last_hour_of_2025():
    name = eia930.ALLOWLIST[-1]
    path = eia930.raw_path(name)
    path.parent.mkdir(parents=True)
    path.write_text(
        "Data Date,Local Time at End of Hour\n12/31/2025,01/01/2026 12:00:00 AM\n"
    )
    roles = {"data_date": "Data Date", "local_time": "Local Time at End of Hour"}
    assert eia930.date_guard(name, roles) == pd.Timestamp("2025-12-31")


def test_table_writer_rejects_undeclared_column():
    frame = pd.DataFrame(columns=eia930.TABLE_COLUMNS["eia930_forecast.csv"] + ["mean_demand"])
    with pytest.raises(ValueError, match="mean_demand"):
        eia930.write_table("eia930_forecast.csv", frame)
    with pytest.raises(ValueError):
        eia930.write_table("eia930_other.csv", pd.DataFrame())


def synthetic_segment(start, periods):
    utc = pd.date_range(start, periods=periods, freq="h")
    local = utc - pd.Timedelta(hours=8)
    month = (local - pd.Timedelta(hours=1)).to_period("M")
    gas = np.where(month == pd.Period("2023-12", "M"), 600.0, np.where(month.month % 2 == 0, 410.0, 400.0))
    generation = np.full(periods, 1000.0)
    demand = generation - 100.0 + 5.0
    fmt = "%m/%d/%Y %I:%M:%S %p"
    return pd.DataFrame(
        {
            "Balancing Authority": "CISO",
            "Data Date": (local - pd.Timedelta(hours=1)).strftime("%m/%d/%Y"),
            "Hour Number": [str(i % 24 + 1) for i in range(periods)],
            "Local Time at End of Hour": local.strftime(fmt),
            "UTC Time at End of Hour": utc.strftime(fmt),
            "Demand Forecast (MW)": "",
            "Demand (MW)": [f"{v:,.0f}" for v in demand],
            "Net Generation (MW)": [f"{v:,.0f}" for v in generation],
            "Total Interchange (MW)": "100",
            "Net Generation (MW) from Natural Gas": [f"{v:.0f}" for v in gas],
            "Net Generation (MW) from Other Fuel Sources": [f"{997 - v:.0f}" for v in gas],
            "Demand (MW) (Adjusted)": "",
        }
    )[COLUMNS]


def test_closure_and_break_rank_on_synthetic_subset():
    first = "EIA930_BALANCE_2023_Jan_Jun.csv"
    second = "EIA930_BALANCE_2023_Jul_Dec.csv"
    segments = {
        first: synthetic_segment("2023-01-01 09:00", 181 * 24),
        second: synthetic_segment("2023-07-01 09:00", 184 * 24),
    }
    headers = {first: COLUMNS, second: COLUMNS}
    roles = eia930.resolve_roles(headers)
    tables, info = eia930.audit(segments, headers, roles)
    closure = tables["eia930_closure_by_halfyear.csv"].set_index(["family", "identity", "file"])
    assert closure.loc[("base", "demand_minus", first), "median_abs_error_mw"] == 5.0
    assert closure.loc[("base", "demand_minus", first), "rows_used"] == 181 * 24
    assert closure.loc[("base", "demand_plus", first), "median_abs_error_mw"] == 195.0
    assert closure.loc[("base", "generation", second), "max_abs_error_mw"] == 3.0
    assert closure.loc[("base", "demand_minus", first), "median_abs_error_pct_demand"] == round(5 / 905 * 100, 4)
    assert info["closure_sign"]["base"]["smaller_median_identity"] == "demand_minus"
    assert set(info["closure_unresolved"]) == {"adjusted", "imputed"}
    screen = tables["eia930_break_screen.csv"].set_index("series")
    assert len(screen) == 4
    assert screen.loc["gas_share", "change_nov_to_dec_2023"] == 20.0
    assert screen.loc["gas_share", "rank_abs"] == 1
    assert screen.loc["gas_share", "n_changes"] == 11
    assert screen.loc["other_share", "change_nov_to_dec_2023"] == -20.0
    assert len(tables["eia930_closure_window.csv"]) == 14
    coverage = tables["eia930_coverage_by_halfyear.csv"].set_index("file")
    assert coverage.loc["total", "missing_hours"] == 0
    assert coverage.loc["total", "rows"] == 365 * 24
    assert sorted(p.name for p in config.OUT_TABLES.iterdir()) == sorted(tables)


def test_break_screen_keeps_base_when_early_files_lack_sources():
    early = "EIA930_BALANCE_2023_Jan_Jun.csv"
    late = "EIA930_BALANCE_2023_Jul_Dec.csv"
    narrow = [c for c in COLUMNS if not c.startswith("Net Generation (MW) from ")]
    narrow.append("Net Generation (MW) from Unknown Fuel Sources (Adjusted)")
    wide = COLUMNS + ["Net Generation (MW) from Geothermal"]
    headers = {early: narrow, late: wide}
    union = eia930.union_columns(headers)
    segments = {
        early: synthetic_segment("2023-01-01 09:00", 181 * 24).reindex(columns=narrow).reindex(columns=union, fill_value=""),
        late: synthetic_segment("2023-07-01 09:00", 184 * 24).reindex(columns=union, fill_value="0"),
    }
    tables, info = eia930.audit(segments, headers, eia930.resolve_roles(headers))
    assert info["break_screen_family"] == "base"
    assert info["break_screen_files"] == [late]
    screen = tables["eia930_break_screen.csv"].set_index("series")
    assert set(screen["family"]) == {"base"}
    assert screen.loc["gas_share", "n_changes"] == 5
    assert screen.loc["other_share", "columns_used"] == "Net Generation (MW) from Other Fuel Sources"


def test_full_run_on_synthetic_files():
    body = {}
    for name in eia930.ALLOWLIST:
        year = name.split("_")[2]
        month = "01" if "Jan_Jun" in name else "07"
        frame = synthetic_segment(f"{year}-{month}-02 09:00", 48)
        other = frame.assign(**{"Balancing Authority": "BPAT"})
        buffer = io.StringIO()
        pd.concat([frame, other]).to_csv(buffer, index=False)
        body[eia930.BASE_URL + name] = buffer.getvalue().encode()

    class Files(FakeSession):
        def get(self, url, **kwargs):
            if url == eia930.ROBOTS_URL:
                return super().get(url, **kwargs)
            self.urls.append(url)
            return FakeResponse(200, body[url])

    log, tables, robots_record = eia930.run(AGENT, session=Files(), sleep=lambda s: None)
    assert log["status"] == "complete"
    assert log["requests_this_run"] == 22
    assert log["ba_codes"] == ["BPAT", "CISO"]
    assert set(log["ciso_rows_per_file"].values()) == {48}
    assert len(pd.read_csv(config.EIA930_CISO_PATH)) == 21 * 48
    again = FakeSession()
    log, tables, robots_record = eia930.run(None, session=again, sleep=lambda s: None)
    assert again.urls == []
    assert log["requests_this_run"] == 0
    assert len(log["requests"]) == 22


@pytest.mark.parametrize(
    "relative",
    [
        "src/componergy/daily/data/robots.py",
        "src/componergy/daily/data/eia930.py",
        "scripts/daily/run_eia930.py",
        "tests/daily/test_robots.py",
        "tests/daily/test_eia930.py",
    ],
)
def test_no_comments_or_docstrings(relative):
    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    source = (root / relative).read_text(encoding="utf-8")
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    assert not [t for t in tokens if t.type == tokenize.COMMENT]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            assert ast.get_docstring(node) is None
