"""Local JSON interface for the educational sleep classifier."""
import os
from pathlib import Path

from flask import Flask, jsonify, request

from .artifacts import load_bundle
from .contract import FEATURES, feature_row, predict

ROOT = Path(__file__).resolve().parents[1]


def create_app(artifact_dir=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8192
    directory = Path(artifact_dir or os.environ.get("SLEEP_ARTIFACT_DIR", "models/sleep"))
    if not directory.is_absolute():
        directory = ROOT / directory
    bundle = None
    try:
        bundle = load_bundle(directory)
    except (FileNotFoundError, ValueError, KeyError, ImportError):
        app.logger.warning("No compatible sleep model bundle; train a bundle and restart")

    @app.get("/")
    def index():
        return jsonify(project="Sleep classifier coursework", features=FEATURES,
                       purpose="Educational experiment; not a diagnostic service.")

    @app.get("/status")
    def status():
        return jsonify(ready=bundle is not None)

    @app.post("/predict")
    def prediction():
        values = request.get_json(silent=True)
        if not isinstance(values, dict):
            return jsonify(error="Expected a JSON object containing nine numeric features"), 400
        try:
            feature_row(values)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        if bundle is None:
            return jsonify(error="No compatible model loaded; train a bundle and restart"), 503
        return jsonify(predict(values, *bundle))

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5001, debug=False)
