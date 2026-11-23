import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.services.history import HistoryStore


def prediction(node_id=2):
    return dict(node_id=node_id, fraud_probability=0.8, label="illicit", confidence="high")


def test_persistence_filters_pagination_and_parameterized_text(tmp_path):
    path = tmp_path / "history.sqlite3"
    store = HistoryStore(path)
    store.save_prediction(prediction(1))
    store.save_prediction(prediction(2))
    report = "Report with quotes '; DROP TABLE predictions; --"
    saved_id = store.save_investigation(dict(node_id=2, prediction=prediction(), investigation_report=report))
    reopened = HistoryStore(path)
    assert reopened.get_investigation(saved_id)["result"]["investigation_report"] == report
    assert len(reopened.list_predictions(node_id=2)) == 2
    assert len(reopened.list_predictions(limit=1, offset=1)) == 1
    assert reopened.get_investigation(999) is None
    with pytest.raises(ValueError):
        reopened.list_predictions(limit=201)


def test_investigation_and_prediction_rollback_together(tmp_path):
    store = HistoryStore(tmp_path / "history.sqlite3")
    with pytest.raises(sqlite3.IntegrityError):
        store.save_investigation(dict(node_id=None, prediction=prediction()))
    assert store.list_predictions() == []
    assert store.list_investigations() == []


def test_concurrent_request_connections(tmp_path):
    store = HistoryStore(tmp_path / "history.sqlite3")
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda i: store.save_prediction(prediction(i)), range(12)))
    assert len(HistoryStore(store.path).list_predictions()) == 12


def test_real_stream_callback_receives_complete_report_before_done():
    from src.agents.investigation_agent import InvestigationAgent
    from unittest.mock import MagicMock
    agent = object.__new__(InvestigationAgent)
    for step in ("predict", "explain", "graph", "rag"):
        setattr(agent, f"_step_{step}", MagicMock(return_value={}))
    agent.investigation_service = MagicMock()
    agent.report_generator = MagicMock()
    agent.report_generator.generate_report_stream.return_value = iter(["part one", " part two"])
    completed = []
    events = []
    for event in agent.investigate_stream(3, on_complete=completed.append):
        if '"type": "done"' in event:
            assert completed[0]["investigation_report"] == "part one part two"
        events.append(event)
    assert len(completed) == 1
    assert completed[0]["node_id"] == 3
    assert '"type": "done"' in events[-1]
