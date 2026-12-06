"""Tests for eval/corpus/triage_pairs.py deterministic triage rules."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "eval" / "corpus" / "triage_pairs.py"
_SPEC = importlib.util.spec_from_file_location("triage_pairs", _PATH)
assert _SPEC and _SPEC.loader
triage = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(triage)


def test_deterministic_triage_catches_regressions_particles_and_house_style():
    # Dynamic particle fix -> defect
    assert triage.deterministic_triage({
        "before": "{{provider}}로 로그인",
        "after": "{{provider}}(으)로 로그인",
        "component_type": "button",
    })[:2] == ("defect", "particle")

    # Spacing regression -> regression
    assert triage.deterministic_triage({
        "before": "삭제하시겠습니까?",
        "after": "삭제 하시겠습니까?",
        "component_type": "modal_body",
    })[:2] == ("regression", "none")

    # Double space cleanup -> defect
    assert triage.deterministic_triage({
        "before": "Github Project  페이지로 설정해요.",
        "after": "Github Project 페이지로 설정해요.",
        "component_type": "general",
    })[:2] == ("defect", "typo_spacing")

    # Deterministic naturalness.py defect resolved -> defect
    assert triage.deterministic_triage({
        "before": "사용자에게 확인 요청 — 승인을 기다립니다",
        "after": "사용자에게 확인 요청 후 승인 대기 중입니다",
        "component_type": "general",
    })[:2] == ("defect", "ai_punctuation")

    # Pure loanword swap -> house_style
    assert triage.deterministic_triage({
        "before": "사용자 키",
        "after": "유저 키",
        "component_type": "label",
    })[:2] == ("house_style", "none")


def test_repo_stratified_split_prevents_leakage_and_collisions():
    base_path = Path(__file__).resolve().parents[1] / "eval" / "corpus" / "eval_baseline.py"
    spec = importlib.util.spec_from_file_location("eval_baseline", base_path)
    assert spec and spec.loader
    eb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eb)

    defects = [
        {"repo": "a/one", "before": "당신의 설정을 저장합니다", "after": "설정을 저장합니다", "defect_kind": "translationese"},
        {"repo": "a/one", "before": "보일 단위", "after": "표시 단위", "defect_kind": "translationese"},
        {"repo": "b/two", "before": "항목이 삭제됨", "after": "항목을 삭제했습니다", "defect_kind": "passive_noun"},
        {"repo": "c/three", "before": "값 꼴", "after": "값 형식", "defect_kind": "translationese"},
    ]
    keep = [
        # Collides with defect `before` — must be excluded from negatives
        {"repo": "a/one", "text": "보일 단위"},
        # Known regression `after` passed via excluded_neg_texts — must be excluded
        {"repo": "b/two", "text": "가끔 차단될 수 있어요)"},
        {"repo": "a/one", "text": "설정을 저장합니다"},
        {"repo": "b/two", "text": "항목을 삭제했습니다"},
        {"repo": "c/three", "text": "값 형식"},
    ]
    house_style = [
        {"repo": "a/one", "before": "사용자 키", "after": "유저 키"},
        {"repo": "d/four", "before": "장치 설정", "after": "디바이스 설정"},
    ]
    examples = eb.build_labeled_examples(
        defects,
        keep,
        house_style=house_style,
        excluded_neg_texts={"가끔 차단될 수 있어요)"},
    )
    assert not any(ex["label"] == 0 and ex["text"] == "보일 단위" for ex in examples)
    assert not any(ex["text"] == "가끔 차단될 수 있어요)" for ex in examples)
    assert any(ex["source"] == "house_style_before" and ex["text"] == "사용자 키" for ex in examples)
    train, test, test_repos = eb.repo_stratified_split(examples, test_ratio=0.25, min_test_repos=2)
    assert set(ex["repo"] for ex in train).isdisjoint(set(ex["repo"] for ex in test))
    assert test_repos and len(train) + len(test) == len(examples)

    m = eb.evaluate_rules_only(examples)
    assert "fpr_by_neg_source" in m and "house_style_before" in m["fpr_by_neg_source"]

    lo, hi = eb.wilson_ci(15, 21)
    assert 0.45 < lo < 0.714 < hi < 0.90


def test_minimal_pair_validator_guards():
    mp_path = Path(__file__).resolve().parents[1] / "eval" / "corpus" / "synth_minimal_pairs.py"
    spec = importlib.util.spec_from_file_location("synth_minimal_pairs", mp_path)
    assert spec and spec.loader
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)

    seed = {
        "en": "Failed to upload {count} files.",
        "ko": "파일 {count}개를 업로드하지 못했습니다.",
        "component_type": "error",
    }
    ok, reason, l3 = mp.validate_minimal_pair(seed, "{count}개 파일의 업로드 수행에 실패하였습니다.")
    assert ok and reason == "ok" and not l3

    # Reject pure honorific swap
    ok_h, r_h, _ = mp.validate_minimal_pair(
        {"en": "Delete this comment?", "ko": "이 댓글을 삭제하시겠어요?", "component_type": "modal_body"},
        "이 댓글을 삭제하시겠습니까?",
    )
    assert not ok_h and r_h == "honorific_only_swap"

    # Reject dropped placeholder
    ok_p, r_p, _ = mp.validate_minimal_pair(seed, "파일의 업로드 수행에 실패하였습니다.")
    assert not ok_p and r_p == "placeholder_mismatch"

    # Flag Layer 3 detectable awkwardness
    ok_l3, _, is_l3 = mp.validate_minimal_pair(
        {"en": "Your order history has been saved.", "ko": "변경한 주문 내역을 저장했습니다.", "component_type": "toast"},
        "당신의 주문 내역이 성공적으로 저장되었습니다.",
    )
    assert ok_l3 and is_l3


def test_hard_neg_pair_validator_guards():
    mp_path = Path(__file__).resolve().parents[1] / "eval" / "corpus" / "synth_minimal_pairs.py"
    spec = importlib.util.spec_from_file_location("synth_minimal_pairs", mp_path)
    assert spec and spec.loader
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)

    seed = {
        "en": "Failed to upload {count} files.",
        "ko": "파일 {count}개를 업로드하지 못했습니다.",
        "component_type": "error",
    }
    # Natural honorific/style paraphrase passes
    ok, reason = mp.validate_hard_neg_pair(seed, "파일 {count}개를 업로드하지 못했어요.")
    assert ok and reason == "ok"

    # Reject identical text
    ok_same, r_same = mp.validate_hard_neg_pair(seed, "파일 {count}개를 업로드하지 못했습니다.")
    assert not ok_same and r_same == "identical"

    # Reject Layer 3 awkward translationese
    ok_awk, r_awk = mp.validate_hard_neg_pair(seed, "당신의 파일 {count}개 업로드가 실패되었습니다.")
    assert not ok_awk and r_awk == "alt_hits_layer3"

    # Reject placeholder mismatch
    ok_ph, r_ph = mp.validate_hard_neg_pair(seed, "파일을 업로드하지 못했어요.")
    assert not ok_ph and r_ph == "placeholder_mismatch"

