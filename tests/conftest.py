"""Offline by default: never inherit credentials or endpoints from a developer .env."""
import os

import pytest

from app.core.config import Settings, get_settings

EXTERNAL = os.environ.get("RAGBOT_EXTERNAL_TESTS") == "1"
if not EXTERNAL:
    Settings.model_config["env_file"] = None
    for name in Settings.model_fields:
        os.environ.pop(name.upper(), None)
        os.environ.pop(name.lower(), None)
    os.environ.update(DATABASE_URL="sqlite+aiosqlite:///:memory:",
                      AI_EXTERNAL_PROCESSING_ENABLED="false", EMBEDDING_PROVIDER="fake")
    get_settings.cache_clear()


def pytest_collection_modifyitems(items):
    if not EXTERNAL:
        for item in items:
            if "external" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="Set RAGBOT_EXTERNAL_TESTS=1 explicitly"))
