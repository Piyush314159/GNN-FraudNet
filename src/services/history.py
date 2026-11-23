"""Durable prediction and investigation history using Python's SQLite driver."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3


class HistoryStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY,
                    node_id INTEGER,
                    fraud_probability REAL NOT NULL CHECK(fraud_probability BETWEEN 0 AND 1),
                    label TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_node ON predictions(node_id, id DESC);
                CREATE TABLE IF NOT EXISTS investigations (
                    id INTEGER PRIMARY KEY,
                    node_id INTEGER NOT NULL,
                    prediction_id INTEGER REFERENCES predictions(id),
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE INDEX IF NOT EXISTS idx_investigations_node ON investigations(node_id, id DESC);
            """)

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _insert_prediction(conn, prediction):
        return conn.execute(
            "INSERT INTO predictions(node_id, fraud_probability, label, confidence) VALUES (?, ?, ?, ?)",
            (prediction.get("node_id"), prediction["fraud_probability"],
             prediction["label"], prediction["confidence"]),
        ).lastrowid

    def save_prediction(self, prediction):
        with self._connection() as conn:
            return self._insert_prediction(conn, prediction)

    def save_investigation(self, payload, source="request"):
        # Serialize before starting a transaction; store only validated response data.
        encoded = json.dumps(payload, allow_nan=False)
        with self._connection() as conn:
            prediction_id = None
            if payload.get("prediction"):
                prediction_id = self._insert_prediction(conn, payload["prediction"])
            return conn.execute(
                "INSERT INTO investigations(node_id, prediction_id, source, payload_json) VALUES (?, ?, ?, ?)",
                (payload["node_id"], prediction_id, source, encoded),
            ).lastrowid

    def list_predictions(self, node_id=None, limit=50, offset=0):
        return self._list("predictions", node_id, limit, offset)

    def list_investigations(self, node_id=None, limit=50, offset=0):
        return self._list("investigations", node_id, limit, offset)

    def _list(self, table, node_id, limit, offset):
        if not 1 <= limit <= 200 or offset < 0:
            raise ValueError("limit must be 1–200 and offset must be non-negative")
        columns = ("id, node_id, fraud_probability, label, confidence, created_at"
                   if table == "predictions" else "id, node_id, prediction_id, source, created_at")
        query = f"SELECT {columns} FROM {table}"
        params = []
        if node_id is not None:
            query += " WHERE node_id=?"
            params.append(node_id)
        query += " ORDER BY id DESC LIMIT ? OFFSET ?"
        with self._connection() as conn:
            return [dict(row) for row in conn.execute(query, [*params, limit, offset])]

    def get_investigation(self, investigation_id):
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM investigations WHERE id=?", (investigation_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["result"] = json.loads(result.pop("payload_json"))
        return result
