"""Local model-service demonstration used in the MLOps case study."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Thread
from uuid import UUID, uuid4

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAX_BATCH = 256
MAX_BODY = 1_000_000


class ModelService:
    """Train on a fixed snapshot and predict with an explicit model ID.

    The registry directory is local and owned by the service. Its serialized
    artifacts are trusted because this service creates them itself.
    """

    def __init__(self, directory, features, target):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.features = np.asarray(features, dtype=float)
        self.target = np.asarray(target)
        if (
            self.features.ndim != 2 or self.target.shape != (len(self.features),)
            or not np.isfinite(self.features).all() or len(set(self.target)) < 2
        ):
            raise ValueError("Invalid training snapshot")

    def train(self, family, strength):
        if type(strength) not in (int, float) or not 0.01 <= strength <= 20:
            raise ValueError("strength must be a number between 0.01 and 20")
        if family == "logistic":
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=strength, max_iter=350, random_state=2026)
            )
        elif family == "forest" and isinstance(strength, int):
            model = RandomForestClassifier(
                n_estimators=90, max_depth=strength, random_state=2026, n_jobs=1
            )
        else:
            raise ValueError("Select logistic or forest; forest requires an integer depth")
        model.fit(self.features, self.target)
        model_id = str(uuid4())
        file_path = self.directory / f"{model_id}.joblib"
        output = NamedTemporaryFile(dir=self.directory, delete=False)
        incomplete = Path(output.name)
        try:
            with output:
                joblib.dump(model, output, compress=3)
            incomplete.replace(file_path)
        finally:
            incomplete.unlink(missing_ok=True)
        return {"id": model_id, "family": family, "artifact_bytes": file_path.stat().st_size}

    def predict(self, model_id, rows):
        try:
            normalized = str(UUID(model_id))
        except (TypeError, ValueError, AttributeError) as error:
            raise ValueError("Invalid model ID") from error
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_BATCH:
            raise ValueError(f"Request must contain between 1 and {MAX_BATCH} rows")
        try:
            features = np.asarray(rows, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("Expected a rectangular numeric input") from error
        if features.shape != (len(rows), self.features.shape[1]) or not np.isfinite(features).all():
            raise ValueError(f"Each row must have {self.features.shape[1]} finite features")
        model = joblib.load(self.directory / f"{normalized}.joblib")
        return {"predictions": model.predict(features).tolist(),
                "probabilities": model.predict_proba(features).tolist(),
                "classes": model.classes_.tolist()}


@contextmanager
def serve_local(service):
    """Expose a small JSON API on an available loopback port."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def _send(self, status, payload):
            body = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
                return
            self._send(404, {"error": "Unknown route"})

        def do_POST(self):
            routes = {"/train": service.train, "/predict": service.predict}
            if self.path not in routes:
                self._send(404, {"error": "Unknown route"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 1 <= length <= MAX_BODY:
                    raise ValueError("Invalid body size")
                values = json.loads(self.rfile.read(length))
                if not isinstance(values, dict):
                    raise ValueError("Expected a JSON object")
                payload = routes[self.path](**values)
            except (TypeError, ValueError, UnicodeError) as error:
                self._send(400, {"error": str(error)})
            except FileNotFoundError:
                self._send(404, {"error": "Model ID not found"})
            else:
                self._send(201 if self.path == "/train" else 200, payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()
