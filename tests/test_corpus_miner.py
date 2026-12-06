"""Tests for eval/corpus/mine_pre_ai.py safeguards (Fable + Astra review controls)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_MINER_PATH = Path(__file__).resolve().parents[1] / "eval" / "corpus" / "mine_pre_ai.py"
_SPEC = importlib.util.spec_from_file_location("mine_pre_ai", _MINER_PATH)
assert _SPEC and _SPEC.loader
miner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(miner)


def test_detect_spdx_variants():
    assert miner.detect_spdx("MIT License\n\nPermission is hereby granted, free of charge...") == "MIT"
    assert miner.detect_spdx("Apache License\nVersion 2.0, January 2004") == "Apache-2.0"
    assert miner.detect_spdx("GNU AFFERO GENERAL PUBLIC LICENSE\nVersion 3") == "AGPL"
    assert miner.detect_spdx("GNU GENERAL PUBLIC LICENSE\nVersion 3") == "GPL"
    assert miner.detect_spdx("Custom Proprietary License") == "UNKNOWN"


def test_classify_commit_blocks_ai_trailers_bots_and_structural_bulk_sync():
    # Clean human commit before AI config
    cls, sigs, score = miner.classify_commit(
        author_name="Jisu Kim",
        author_email="jisu@example.kr",
        message="fix(i18n): 어색한 한국어 버튼 문구 수정",
        locales_touched=1,
        keys_changed=4,
        author_date="2022-08-10",
        commit_date="2022-08-10",
        ai_config_since="2025-02-01",
    )
    assert cls == "human"
    assert sigs == []
    assert score == 0

    # AI Co-Authored-By trailer (Claude / Codex / Copilot)
    cls, sigs, score = miner.classify_commit(
        author_name="Dev",
        author_email="dev@example.com",
        message="feat: update ko\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
        locales_touched=1,
        keys_changed=2,
        author_date="2022-08-10",
        commit_date="2022-08-10",
        ai_config_since=None,
    )
    assert cls == "ai_assisted"
    assert "ai_trailer" in sigs

    # Post AI-config introduction date even without trailer
    cls, sigs, score = miner.classify_commit(
        author_name="Dev",
        author_email="dev@example.com",
        message="polish copy",
        locales_touched=1,
        keys_changed=2,
        author_date="2025-03-01",
        commit_date="2025-03-01",
        ai_config_since="2025-02-01",
    )
    assert cls == "ai_assisted"
    assert any(s.startswith("post_ai_config:") for s in sigs)

    # Structural bulk sync disguised under human maintainer
    cls, sigs, score = miner.classify_commit(
        author_name="Maintainer",
        author_email="maintainer@project.org",
        message="chore: update i18n",
        locales_touched=8,
        keys_changed=120,
        author_date="2022-09-01",
        commit_date="2022-09-01",
        ai_config_since=None,
    )
    assert cls == "bot"
    assert any(s.startswith("multi_locale_sync:") for s in sigs)
    assert any(s.startswith("bulk_key_drop:") for s in sigs)

    # Single-locale human Korean polish PR (90 keys, 1 locale, no sync/bot signals) is allowed
    cls, sigs, score = miner.classify_commit(
        author_name="Minseo Lee",
        author_email="minseo@example.kr",
        message="Improve Korean localization",
        locales_touched=1,
        keys_changed=90,
        author_date="2022-08-30",
        commit_date="2022-08-30",
        ai_config_since=None,
    )
    assert cls == "human"
    assert score == 0

    # Massive single-locale dump (>200 keys) is still flagged
    cls, sigs, score = miner.classify_commit(
        author_name="Dev",
        author_email="dev@example.com",
        message="dump ko",
        locales_touched=1,
        keys_changed=250,
        author_date="2022-08-30",
        commit_date="2022-08-30",
        ai_config_since=None,
    )
    assert cls == "bot"
    assert "bulk_key_drop:250" in sigs


def test_parse_locale_blob_json_yaml_and_ts():
    j = '{"auth": {"login": "로그인", "err": "비밀번호가 틀렸습니다"}}'
    assert miner.parse_locale_blob("locales/ko.json", j) == {
        "auth.login": "로그인",
        "auth.err": "비밀번호가 틀렸습니다",
    }
    ts = "Editor.setLanguage(['ko', 'ko-KR'], {\n  'Heading': '제목',\n  bold: '굵게',\n});"
    assert miner.parse_locale_blob("src/i18n/ko-kr.ts", ts) == {
        "Heading": "제목",
        "bold": "굵게",
    }


def test_change_scope_filters_semantic_and_functional_edits():
    assert miner.classify_change_scope("유효하지 않은 입력입니다.", "입력값을 확인해 주세요.")[0] == "lexical"
    assert miner.classify_change_scope("저장", "업데이트", en_changed=True)[0] == "semantic"
    assert miner.classify_change_scope("{count}개 항목", "항목")[0] == "functional"
    assert miner.classify_change_scope("삭제할 수 있습니다", "삭제할 수 없습니다")[0] == "functional"
    assert miner.classify_change_scope("최대 10개", "최대 20개")[0] == "functional"
    assert miner.classify_change_scope("저장", "저장하기", code_also_changed=True)[0] == "functional"


def test_source_diff_extractor_checks_code_skeleton_and_ignores_comments():
    diff = """@@ -10,3 +10,3 @@
   <Button onClick={save}>
-    title="당신의 문서를 저장합니다"
+    title="문서를 저장합니다"
   </Button>
@@ -20,2 +20,2 @@
-  // 주석 문구 변경
+  // 주석 문구 수정
@@ -30,2 +30,2 @@
-  <Button onClick={save} label="저장" />
+  <Button onClick={publish} label="게시" />
"""
    pairs = miner.extract_source_pairs_from_diff(diff)
    assert len(pairs) == 2
    assert pairs[0]["before"] == "당신의 문서를 저장합니다"
    assert pairs[0]["after"] == "문서를 저장합니다"
    assert pairs[0]["code_also_changed"] is False
    assert pairs[0]["identifier"] == "title"
    # Second pair had onClick={save} -> onClick={publish}
    assert pairs[1]["code_also_changed"] is True


def test_locale_file_patterns_and_english_siblings():
    # Directory-per-locale (giscus style)
    assert miner.is_korean_locale_file("locales/ko/common.json") is True
    assert miner.is_korean_locale_file("locales/ko-KR/config.json") is True
    assert miner.is_korean_locale_file("locales/en/common.json") is False
    # Domain-prefixed YAML (wallabag/Symfony style)
    assert miner.is_korean_locale_file("translations/validators.ko.yml") is True
    assert miner.is_korean_locale_file("translations/messages.ko.yml") is True
    # Standard locale filenames
    assert miner.is_korean_locale_file("src/lang/ko-KR.json") is True
    assert miner.is_korean_locale_file("options/locale/locale_ko-KR.ini") is True
    # Non-locale code containing "ko"
    assert miner.is_korean_locale_file("server/notification-providers/kook.js") is False

    # English sibling resolution
    assert (
        miner.find_english_sibling_path(
            "locales/ko/common.json", ["locales/en/common.json", "locales/ko/common.json"]
        )
        == "locales/en/common.json"
    )
    assert (
        miner.find_english_sibling_path(
            "translations/validators.ko.yml",
            ["translations/validators.en.yml", "translations/validators.ko.yml"],
        )
        == "translations/validators.en.yml"
    )
    assert miner.count_locales_touched(
        ["translations/messages.ko.yml", "translations/messages.en.yml", "translations/messages.fr.yml"]
    ) == 3

