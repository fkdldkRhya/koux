"""Layer 4 CopyGate 및 Engine 사전 필터링 라우팅 단위 테스트."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from fakes import FakeAdapter, replacer
from koux.engine import Engine
from koux.gate import EncoderGate, format_gate_input
from koux.types import ComponentType, CopyItem, Tone


class FakeGate:
    """테스트용 결정적 가짜 게이트."""

    def __init__(self, scores: dict[str, float], default: float = 0.0) -> None:
        self.scores = scores
        self.default = default
        self.calls: list[list[tuple[str, str | None]]] = []

    def score_batch(self, items: Sequence[tuple[str, str | None]]) -> list[float]:
        batch = list(items)
        self.calls.append(batch)
        return [self.scores.get(text, self.default) for text, _ in batch]


def test_format_gate_input():
    assert format_gate_input("  저장했어요  ", "toast") == "[ui:toast] 저장했어요"
    assert format_gate_input("삭제", "auto") == "[ui:general] 삭제"
    assert format_gate_input("삭제", None) == "[ui:general] 삭제"


async def test_gate_skips_clean_items_and_routes_l3_avoid_and_high_score(settings, glossary):
    # 1) clean low-score -> gate skips (never sent to LLM)
    # 2) clean high-score -> gate passes to LLM
    # 3) Layer 3 hit -> bypasses gate (not even scored by gate) and goes to LLM
    # 4) project avoid hit -> bypasses gate and goes to LLM
    # 5) tone/component contract mismatch -> bypasses gate and goes to LLM
    items = [
        CopyItem(id="clean", text="설정을 저장했어요.", component_type=ComponentType.TOAST),
        CopyItem(id="high", text="요청하신 작업은 현재 진행이 어려워요.", component_type=ComponentType.ERROR),
        CopyItem(id="l3", text="당신의 계정이 성공적으로 삭제되었습니다.", component_type=ComponentType.TOAST),
        CopyItem(id="avoid", text="어드민 페이지에서 설정할 수 있어요.", component_type=ComponentType.GENERAL),
        CopyItem(id="contract", text="인증에 실패하였습니다.", component_type=ComponentType.ERROR),
    ]
    fake_gate = FakeGate(
        {
            "설정을 저장했어요.": 0.08,
            "요청하신 작업은 현재 진행이 어려워요.": 0.84,
            "어드민 페이지에서 설정할 수 있어요.": 0.02,  # avoid hit must bypass gate!
            "인증에 실패하였습니다.": 0.05,  # tone mismatch must bypass gate!
        }
    )
    adapter = FakeAdapter(
        replacer(
            {
                "요청하신 작업은 현재 진행이 어려워요.": ("지금은 이 작업을 할 수 없어요.", "자연스러운 표현"),
                "당신의 계정이 성공적으로 삭제되었습니다.": ("계정을 삭제했어요.", "번역투"),
                "어드민 페이지에서 설정할 수 있어요.": ("관리자 페이지에서 설정할 수 있어요.", "금지어"),
                "인증에 실패하였습니다.": ("인증에 실패했어요. 다시 시도해 주세요.", "해요체"),
            }
        )
    )
    eng = Engine(adapter, glossary, settings, gate=fake_gate)
    overrides = {"project": {"avoid": {"어드민": "관리자"}}}
    outcomes, trace = await eng.run(items, Tone.FRIENDLY, overrides=overrides, verify=False, gate_threshold=0.65)

    by_id = {o.id: o for o in outcomes}
    assert by_id["clean"].changed is False and by_id["clean"].polished == "설정을 저장했어요."
    assert by_id["high"].changed is True and by_id["high"].polished == "지금은 이 작업을 할 수 없어요."
    assert by_id["l3"].changed is True and by_id["l3"].polished == "계정을 삭제했어요."
    assert by_id["avoid"].changed is True and by_id["avoid"].polished == "관리자 페이지에서 설정할 수 있어요."
    assert by_id["contract"].changed is True and by_id["contract"].polished == "인증에 실패했어요. 다시 시도해 주세요."

    # Gate only scored items not already caught by Layer 3, avoid, or contract bypass
    assert len(fake_gate.calls) == 1
    scored_texts = [t for t, _ in fake_gate.calls[0]]
    assert scored_texts == ["설정을 저장했어요.", "요청하신 작업은 현재 진행이 어려워요."]

    # Trace recorded gate step stats accurately
    gate_steps = [s for s in trace.steps if s.name == "gate"]
    assert len(gate_steps) == 1
    meta = gate_steps[0].data
    assert meta["checked"] == 5
    assert meta["l3_hits"] == 1
    assert meta["avoid_hits"] == 1
    assert meta["contract_hits"] == 1
    assert meta["gate_hits"] == 1
    assert meta["skipped"] == 1
    assert meta["to_model"] == 4


async def test_gate_zero_llm_calls_when_all_skipped(settings, glossary):
    adapter = FakeAdapter([])  # would crash if LLM is called
    fake_gate = FakeGate({}, default=0.05)
    eng = Engine(adapter, glossary, settings, gate=fake_gate)

    result = await eng.audit(
        [
            CopyItem(id="1", text="변경을 저장했어요.", component_type=ComponentType.TOAST),
            CopyItem(id="2", text="이메일 주소를 입력하세요.", component_type=ComponentType.PLACEHOLDER),
        ],
        Tone.FRIENDLY,
        verify=False,
    )
    assert result.checked_count == 2
    assert result.issue_count == 0
    assert result.failed_ids == []
    assert len(adapter.calls) == 0


async def test_gate_threshold_override_controls_routing(settings, glossary):
    item = CopyItem(id="1", text="변경 사항을 저장했습니다.", component_type=ComponentType.TOAST)
    fake_gate = FakeGate({"변경 사항을 저장했습니다.": 0.55})
    adapter = FakeAdapter(replacer({"변경 사항을 저장했습니다.": ("변경 사항 저장됨", "간결화")}))
    eng = Engine(adapter, glossary, settings, gate=fake_gate)

    # Above threshold 0.50 -> sent to LLM (B2B allows 합쇼체, so gate score decides)
    r_pass = await eng.polish(item.text, item.component_type, Tone.B2B, gate_threshold=0.50)
    assert r_pass.changed is True and len(adapter.calls) == 1

    # Below threshold 0.70 -> skipped by gate
    r_skip = await eng.polish(item.text, item.component_type, Tone.B2B, gate_threshold=0.70)
    assert r_skip.changed is False and len(adapter.calls) == 1


def test_detect_gate_bypass_tone_and_component():
    from koux.gate import detect_gate_bypass

    # Tone mismatches bypass the tone-neutral encoder gate
    assert detect_gate_bypass("인증에 실패하였습니다.", ComponentType.ERROR, Tone.FRIENDLY) == "tone:friendly_formal_end"
    assert detect_gate_bypass("인증에 실패했어요.", ComponentType.ERROR, Tone.FRIENDLY) is None

    assert detect_gate_bypass("송금 완료됐어요!", ComponentType.TOAST, Tone.FORMAL) == "tone:formal_casual_end"
    assert detect_gate_bypass("비번 틀림", ComponentType.ERROR, Tone.FORMAL) == "tone:formal_informal"
    assert detect_gate_bypass("이체를 완료했습니다.", ComponentType.TOAST, Tone.FORMAL) is None

    assert detect_gate_bypass("아무것도 없어요 😢", ComponentType.EMPTY_STATE, Tone.B2B) == "tone:b2b_casual"
    assert detect_gate_bypass("로그인이 필요합니다.", ComponentType.ERROR, Tone.B2B) is None

    # Component format mismatches bypass the gate
    assert detect_gate_bypass("변경 사항들을 저장합니다", ComponentType.BUTTON, Tone.B2B) == "comp:button_sentence"
    assert detect_gate_bypass("저장하기", ComponentType.BUTTON, Tone.FRIENDLY) is None
    assert detect_gate_bypass("검색어를 입력해 주세요...", ComponentType.PLACEHOLDER, Tone.FRIENDLY) == "comp:placeholder_ellipsis"
    assert detect_gate_bypass("검색어 입력", ComponentType.PLACEHOLDER, Tone.FRIENDLY) is None


def test_encoder_gate_missing_deps_or_missing_path(tmp_path):
    """코어 venv에 torch가 없으면 RuntimeError, 있으면 존재하지 않는 경로에 FileNotFoundError."""
    with pytest.raises((RuntimeError, FileNotFoundError)):
        EncoderGate(tmp_path / "does-not-exist")


def test_is_onnx_gate_path_and_load_gate_errors(tmp_path):
    from koux.gate import OnnxEncoderGate, is_onnx_gate_path, load_gate

    assert is_onnx_gate_path(tmp_path / "model_int8.onnx") is True
    assert is_onnx_gate_path(tmp_path / "pytorch_dir") is False

    onnx_dir = tmp_path / "onnx_bundle"
    onnx_dir.mkdir()
    (onnx_dir / "model_int8.onnx").write_bytes(b"fake")
    assert is_onnx_gate_path(onnx_dir) is True

    with pytest.raises(FileNotFoundError):
        load_gate(tmp_path / "nonexistent_dir")

    # Missing tokenizer.json (or missing onnxruntime if gate extra not installed)
    with pytest.raises((FileNotFoundError, RuntimeError)):
        OnnxEncoderGate(onnx_dir)


def _make_fake_onnx_bundle(bundle_dir, *, include_fp32: bool = True):
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "model_int8.onnx").write_bytes(b"fake-int8-onnx-bytes")
    if include_fp32:
        (bundle_dir / "model.onnx").write_bytes(b"fake-fp32-onnx-bytes-larger")
    (bundle_dir / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    (bundle_dir / "gate_meta.json").write_text(
        '{"format":"onnx","onnx_file":"model_int8.onnx","max_len":160,"quantized":true}\n',
        encoding="utf-8",
    )
    return bundle_dir


def test_gate_store_install_dir_archive_sha256_switch_and_remove(tmp_path, settings):
    import hashlib
    import tarfile
    import zipfile

    from koux.gate_store import (
        install_gate_bundle,
        list_installed_gates,
        remove_gate_bundle,
        resolve_gate_model,
        set_active_gate,
    )

    src_dir = _make_fake_onnx_bundle(tmp_path / "src_v4", include_fp32=True)
    int8_sha = hashlib.sha256((src_dir / "model_int8.onnx").read_bytes()).hexdigest()

    # 1) Install from local directory (default skips redundant FP32 model.onnx)
    name, installed = install_gate_bundle(str(src_dir), settings.home, name="v4", sha256=int8_sha)
    assert name == "v4"
    assert (installed / "model_int8.onnx").is_file()
    assert (installed / "tokenizer.json").is_file()
    assert not (installed / "model.onnx").exists()

    resolved, source = resolve_gate_model(settings)
    assert source == "installed" and resolved == installed

    # 2) Wrong SHA-256 must raise ValueError
    with pytest.raises(ValueError, match="SHA-256"):
        install_gate_bundle(str(src_dir), settings.home, name="bad_sha", sha256="0" * 64)

    # 3) Install from .tar.gz archive (without activating)
    tgz_path = tmp_path / "gate_v5.tar.gz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        tf.add(src_dir, arcname="encoder_v5_onnx")
    tgz_sha = hashlib.sha256(tgz_path.read_bytes()).hexdigest()
    name2, installed2 = install_gate_bundle(str(tgz_path), settings.home, name="v5", sha256=tgz_sha, activate=False)
    assert name2 == "v5" and (installed2 / "model_int8.onnx").is_file()

    # Active should still be v4
    assert resolve_gate_model(settings)[0] == installed

    # 4) Install from .zip archive
    zip_path = tmp_path / "gate_zip.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in src_dir.iterdir():
            zf.write(p, arcname=f"nested/{p.name}")
    name3, installed3 = install_gate_bundle(str(zip_path), settings.home, name="v6", activate=False)
    assert name3 == "v6" and (installed3 / "tokenizer.json").is_file()

    # 5) Switch active gate with set_active_gate
    set_active_gate(settings.home, "v5")
    assert resolve_gate_model(settings) == (installed2, "installed")

    # Explicit settings.gate_model takes priority over installed active.txt
    override_settings = settings.model_copy(update={"gate_model": src_dir})
    assert resolve_gate_model(override_settings) == (src_dir, "config")

    listed = list_installed_gates(settings.home)
    assert [x["name"] for x in listed] == ["v4", "v5", "v6"]
    assert [x["name"] for x in listed if x["active"]] == ["v5"]

    # 6) Remove active gate clears active.txt
    assert remove_gate_bundle(settings.home) == ["v5"]
    assert resolve_gate_model(settings) == (None, "none")

    # 7) Remove all
    assert set(remove_gate_bundle(settings.home, remove_all=True)) == {"v4", "v6"}
    assert list_installed_gates(settings.home) == []


def test_gate_store_rejects_archive_path_traversal(tmp_path, settings):
    import zipfile

    from koux.gate_store import install_gate_bundle

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValueError, match="경로 탈출"):
        install_gate_bundle(str(evil_zip), settings.home, name="evil")


def test_cli_gate_commands(tmp_path, settings, monkeypatch):
    import json

    from typer.testing import CliRunner

    import koux.cli as cli
    import koux.gate as gate_mod
    import koux.gate_store as gate_store

    runner = CliRunner()
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    monkeypatch.setattr(gate_store, "bundled_gate_dir", lambda: tmp_path / "no_bundled_gate")

    # Initial status: no active gate
    r0 = runner.invoke(cli.app, ["gate", "status", "--json"])
    assert r0.exit_code == 0, r0.output
    st0 = json.loads(r0.stdout)
    assert st0["active"]["source"] == "none"
    assert st0["installed"] == []

    # Install local bundle via CLI
    src_dir = _make_fake_onnx_bundle(tmp_path / "encoder_v4_onnx")
    r1 = runner.invoke(cli.app, ["gate", "install", str(src_dir), "--name", "v4"])
    assert r1.exit_code == 0, r1.output

    # Status now reports active installed v4
    r2 = runner.invoke(cli.app, ["gate", "status", "--json"])
    assert r2.exit_code == 0, r2.output
    st2 = json.loads(r2.stdout)
    assert st2["active"]["source"] == "installed"
    assert st2["active"]["info"]["valid"] is True
    assert len(st2["installed"]) == 1 and st2["installed"][0]["name"] == "v4"

    # Score via CLI using mocked load_gate
    monkeypatch.setattr(
        gate_mod,
        "load_gate",
        lambda path: FakeGate({"설정을 저장했어요.": 0.08, "요청하신 작업은 현재 진행이 어려워요.": 0.86}),
    )
    r_clean = runner.invoke(cli.app, ["gate", "score", "설정을 저장했어요.", "--type", "toast", "--json"])
    assert r_clean.exit_code == 0, r_clean.output
    d_clean = json.loads(r_clean.stdout)
    assert d_clean["decision"] == "SKIP_CLEAN" and d_clean["score"] == 0.08

    r_pass = runner.invoke(cli.app, ["gate", "score", "요청하신 작업은 현재 진행이 어려워요.", "--type", "error", "--json"])
    assert r_pass.exit_code == 0, r_pass.output
    d_pass = json.loads(r_pass.stdout)
    assert d_pass["decision"] == "PASS_LLM" and d_pass["route_reason"].startswith("gate>=")

    r_bypass = runner.invoke(cli.app, ["gate", "score", "인증에 실패하였습니다.", "--tone", "friendly", "--json"])
    assert r_bypass.exit_code == 0, r_bypass.output
    d_bypass = json.loads(r_bypass.stdout)
    assert d_bypass["decision"] == "PASS_LLM" and d_bypass["bypass"] == "tone:friendly_formal_end"

    # Remove via CLI
    r_rm = runner.invoke(cli.app, ["gate", "remove", "v4"])
    assert r_rm.exit_code == 0, r_rm.output
    r_after = runner.invoke(cli.app, ["gate", "status", "--json"])
    assert json.loads(r_after.stdout)["active"]["source"] == "none"


def test_gate_store_bundled_priority_and_disabled(tmp_path, settings, monkeypatch):
    import koux.gate_store as gate_store

    bundled = _make_fake_onnx_bundle(tmp_path / "bundled_gate", include_fp32=False)
    monkeypatch.setattr(gate_store, "bundled_gate_dir", lambda: bundled)

    # 1) Falls back to bundled when no config and no installed gate
    assert gate_store.resolve_gate_model(settings) == (bundled, "bundled")

    # 2) gate_enabled=False overrides bundled
    disabled = settings.model_copy(update={"gate_enabled": False})
    assert gate_store.resolve_gate_model(disabled) == (None, "disabled")

    # 3) Installed gate takes precedence over bundled
    inst_src = _make_fake_onnx_bundle(tmp_path / "inst_src", include_fp32=False)
    _, installed = gate_store.install_gate_bundle(str(inst_src), settings.home, name="v6_local")
    assert gate_store.resolve_gate_model(settings) == (installed, "installed")

    # 4) Explicit config gate_model takes highest precedence
    explicit_src = _make_fake_onnx_bundle(tmp_path / "explicit_src", include_fp32=False)
    cfg_settings = settings.model_copy(update={"gate_model": explicit_src})
    assert gate_store.resolve_gate_model(cfg_settings) == (explicit_src, "config")


def test_parse_hf_source_and_token_resolution(tmp_path, monkeypatch):
    from koux.gate_store import parse_hf_source, resolve_hf_token

    assert parse_hf_source("hf://myorg/koux-gate") == ("myorg/koux-gate", "main", "")
    assert parse_hf_source("hf://myorg/koux-gate@v1.2") == ("myorg/koux-gate", "v1.2", "")
    assert parse_hf_source("hf://myorg/koux-gate@rev1/sub/dir") == ("myorg/koux-gate", "rev1", "sub/dir")
    with pytest.raises(ValueError):
        parse_hf_source("hf://only-one-part")

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    hf_home = tmp_path / "hf_home"
    hf_home.mkdir()
    (hf_home / "token").write_text("hf_cached_tok\n", encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(hf_home))

    assert resolve_hf_token() == "hf_cached_tok"
    monkeypatch.setenv("HF_TOKEN", "hf_env_tok")
    assert resolve_hf_token() == "hf_env_tok"
    assert resolve_hf_token("hf_explicit_tok") == "hf_explicit_tok"


def test_gate_store_install_from_private_hf_repo(tmp_path, settings, respx_mock, monkeypatch):
    import hashlib

    import httpx

    from koux.gate_store import install_gate_bundle, resolve_gate_model

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf"))

    onnx_bytes = b"private-int8-onnx-weights"
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
    tok_bytes = b'{"version":"1.0"}'
    meta_bytes = b'{"format":"onnx","onnx_file":"model_int8.onnx","max_len":160}\n'

    base = "https://huggingface.co/myorg/koux-gate-v6/resolve/v1"

    def _auth_check(request: httpx.Request, payload: bytes) -> httpx.Response:
        if request.headers.get("Authorization") != "Bearer hf_private_secret":
            return httpx.Response(401, text="Unauthorized")
        return httpx.Response(200, content=payload)

    respx_mock.get(f"{base}/model_int8.onnx").mock(side_effect=lambda req: _auth_check(req, onnx_bytes))
    respx_mock.get(f"{base}/tokenizer.json").mock(side_effect=lambda req: _auth_check(req, tok_bytes))
    respx_mock.get(f"{base}/gate_meta.json").mock(side_effect=lambda req: _auth_check(req, meta_bytes))
    respx_mock.get(f"{base}/export_report.json").mock(return_value=httpx.Response(404))

    # 1) Without token -> PermissionError with clear private repo hint
    with pytest.raises(PermissionError, match="프라이빗 Hugging Face"):
        install_gate_bundle("hf://myorg/koux-gate-v6@v1", settings.home)

    # 2) With valid private token + SHA-256 -> succeeds and activates
    bname, installed = install_gate_bundle(
        "hf://myorg/koux-gate-v6@v1",
        settings.home,
        token="hf_private_secret",
        sha256=onnx_sha,
    )
    assert bname == "koux-gate-v6"
    assert (installed / "model_int8.onnx").read_bytes() == onnx_bytes
    assert (installed / "tokenizer.json").read_bytes() == tok_bytes
    assert resolve_gate_model(settings) == (installed, "installed")





async def test_speech_style_mismatch_bypasses_gate(settings, glossary):
    """게이트는 일반 결함만 안다: 합쇼체 저장소의 해요체 문구(팀 관례 위반)는 점수가 낮아도 리라이터로 보낸다."""
    import json

    from fakes import FakeAdapter, request_items
    from koux.engine import Engine
    from koux.types import CopyItem, Tone

    def fn(messages):
        return json.dumps({"items": [{"id": i["id"], "polished": i["text"].replace("했어요", "했습니다"), "reason": "r"} for i in request_items(messages)]}, ensure_ascii=False)

    settings.verify = False
    eng = Engine(FakeAdapter(fn), glossary, settings, gate=FakeGate({}))
    over = {"project": {"speech_style": "hapsho"}}
    outs, _ = await eng.run([CopyItem(id="1", text="취소에 실패했어요."), CopyItem(id="2", text="저장에 실패했습니다.")], Tone.B2B, overrides=over)
    assert outs[0].polished == "취소에 실패했습니다." and not outs[1].changed
    sent = json.dumps(eng.adapter.calls, ensure_ascii=False)
    assert "취소에 실패했어요" in sent and "저장에 실패했습니다" not in sent


async def test_style_mismatch_left_unchanged_is_asked_again(settings, glossary):
    """리라이터가 해요체를 그대로 두면(8B 모델이 b2b에서 흔히 그런다) 저장소 말투를 짚어 한 번 더 요청하고, 그래도 안 되면 원문 유지."""
    import json

    from koux.types import CopyItem

    same = json.dumps({"items": [{"id": "1", "polished": "화면을 표시할 수 없어요", "reason": ""}]}, ensure_ascii=False)
    fixed = json.dumps({"items": [{"id": "1", "polished": "화면을 표시할 수 없습니다", "reason": "r"}]}, ensure_ascii=False)
    over = {"project": {"speech_style": "hapsho"}}
    settings.verify, settings.max_repair = False, 1
    eng = Engine(FakeAdapter([same, fixed]), glossary, settings, gate=FakeGate({}))
    outs, _ = await eng.run([CopyItem(id="1", text="화면을 표시할 수 없어요")], Tone.B2B, overrides=over, use_cache=False)
    assert outs[0].polished == "화면을 표시할 수 없습니다" and "합쇼체" in eng.adapter.calls[1][-1]["content"]
    eng = Engine(FakeAdapter([same, same]), glossary, settings, gate=FakeGate({}))
    outs, _ = await eng.run([CopyItem(id="1", text="화면을 표시할 수 없어요")], Tone.B2B, overrides=over, use_cache=False)
    assert not outs[0].changed and outs[0].fallback_reason is None


def test_lint_does_not_flag_confirm_questions_or_nouns_as_style():
    from koux.gate import gate_lint_items
    from koux.glossary import ProjectRules
    from koux.types import CopyItem, Tone

    items = [CopyItem(id="1", text="변경 전 값으로 되돌릴까요?"), CopyItem(id="2", text="재결재 필요"), CopyItem(id="3", text="저장에 실패했어요.")]
    r = gate_lint_items(items, Tone.B2B, avoid={}, concepts={}, gate=None, threshold=0.7, request_id="x", project=ProjectRules(speech_style="hapsho"))
    assert [i.id for i in r.issues] == ["3"]
