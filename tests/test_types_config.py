from koux.config import Settings
from koux.types import ComponentType, CopyItem, Tone


def test_api_keys_comma_parsed(monkeypatch):
    monkeypatch.setenv("KOUX_API_KEYS", "abcd1234, efgh5678")
    assert Settings(_env_file=None).api_keys == ["abcd1234", "efgh5678"]


def test_defaults(monkeypatch):
    for k in ("KOUX_MODEL", "KOUX_API_KEYS", "KOUX_LOG_LEVEL", "KOUX_DEFAULT_TONE"):
        monkeypatch.delenv(k, raising=False)
    s = Settings(_env_file=None)
    assert (s.model, s.default_tone, s.rate_limit_per_min, s.log_level) == ("gemma3:12b", Tone.FRIENDLY, 120, "info")
    assert s.api_keys == []
    assert (s.batch_size, s.max_repair, s.max_concurrency, s.temperature) == (5, 2, 2, 0.0)
    assert (s.hook_timeout, s.stop_wait, s.request_timeout) == (150, 80, 60)


def test_copyitem_default_component():
    assert CopyItem(id="1", text="저장").component_type == ComponentType.GENERAL


def test_component_types():
    assert len(ComponentType) == 12 and ComponentType.AUTO.value == "auto" and ComponentType.API_DOC.value == "api_doc"
    assert {t.value for t in Tone} == {"friendly", "b2b", "formal"}


def test_timeouts_fit_batch_and_stop_budget():
    """배치 하나가 호출 타임아웃의 절반 안에 끝나고(문구당 4초 기준), 백그라운드 작업은 종료 게이트보다 오래 산다."""
    import koux.hooks.core as core
    from koux.config import Settings

    s = Settings(_env_file=None)
    assert s.batch_size * 4.0 <= s.request_timeout / 2
    assert s.hook_timeout > core.STOP_BUDGET and s.stop_wait >= core.STOP_BUDGET - core.STOP_RESERVE
