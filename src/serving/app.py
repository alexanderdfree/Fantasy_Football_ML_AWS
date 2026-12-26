"""Flask web application for the Fantasy Football Points Predictor.

All predictions come from position-specific models (QB, RB, WR, TE, K, DST).
No general cross-position model is used.
"""

import os
import sys
import threading
import traceback
from pathlib import Path

from flask import Flask, current_app, jsonify, request
from werkzeug.exceptions import HTTPException

# Direct script invocation puts only src/serving on the import path.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Boot-time S3 sync lives in gunicorn.conf.py::on_starting (master-level,
# before --preload import) so this module has no import-time side effects.
# See that hook for the rationale; cross-link kept here so future readers
# don't reach for the simpler-looking module-level call.
from src.artifacts.snapshot_state import DEFAULT_STATE, ServingState
from src.contracts.api import install_api_contract
from src.serving.rosters import RosterCache
from src.serving.routes import app as routes
from src.serving.state import ALLOW_RUNTIME_INFERENCE, install_snapshot_context


def handle_api_error(error):
    if request.path.startswith("/api/"):
        if isinstance(error, HTTPException):
            response = error.get_response()
            response.data = current_app.json.dumps({"error": error.description})
            response.content_type = "application/json"
            return response
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500
    if isinstance(error, HTTPException):
        return error
    raise error


def create_app(*, serving_state=None, config=None):
    """Construct an independent HTTP application over an explicit state owner."""
    application = Flask(__name__)
    application.config["ALLOW_RUNTIME_INFERENCE"] = ALLOW_RUNTIME_INFERENCE
    if config is not None:
        application.config.update(config)
    owner = serving_state if serving_state is not None else ServingState()
    owner.allow_runtime_inference = application.config["ALLOW_RUNTIME_INFERENCE"]
    application.extensions["ffp_state"] = owner
    application.extensions["ffp_rosters"] = RosterCache()
    application.register_blueprint(routes)
    application.register_error_handler(Exception, handle_api_error)
    install_snapshot_context(application)
    install_api_contract(application, rosters_enabled=application.extensions["ffp_rosters"].enabled)
    return application


app = create_app(serving_state=DEFAULT_STATE)


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true", "yes")
    app.extensions["ffp_rosters"].start(threading.Event())
    app.run(debug=debug, host="127.0.0.1", port=5050, use_reloader=False)
