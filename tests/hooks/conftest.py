import pytest

import koux.hooks.core as core
from fakes import FakeAdapter, replacer
from koux.engine import Engine
from koux.hooks import worker


@pytest.fixture
def fake_worker_factory(monkeypatch, settings, glossary):
    class FW:
        def __init__(self, eng):
            self.eng, self.calls = eng, []

        def __call__(self, job_path):
            self.calls.append(job_path)
            worker.process(job_path, settings, engine=self.eng)

    def make(mapping):
        fw = FW(Engine(FakeAdapter(replacer(mapping)), glossary, settings))
        monkeypatch.setattr(core, "spawn_worker", fw)
        return fw

    return make
