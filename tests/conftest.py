import pytest

from koux.config import Settings
from koux.glossary import load_glossary


@pytest.fixture
def settings(monkeypatch, tmp_path):
    for k in list(__import__("os").environ):
        if k.startswith("KOUX_"):
            monkeypatch.delenv(k)
    return Settings(_env_file=None, home=tmp_path / ".koux", verify=False)  # 검증 패스는 전용 테스트에서만


@pytest.fixture
def glossary():
    return load_glossary()
