from pathlib import Path

from koux.hooks.extract import extract_strings, is_target, is_test_file
from koux.projectcfg import ProjectConfig

SRC = '''import x from "./a"
export function Row() {
  // 이 줄은 주석
  console.log("디버그 메시지")
  return (
    <div title="툴팁 문구">
      <Button onClick={del}>이 줄을 뺍니다</Button>
      {/* 주석 안 한글 */}
      <p>{`${n}개의 항목이 선택되었습니다`}</p>
      <Input placeholder="이름을 입력하세요..." /> {/* koux-ignore */}
    </div>
  )
}'''


def test_extracts_expected():
    got = {(f.text, f.kind) for f in extract_strings(Path("Row.tsx"), SRC)}
    assert got == {("툴팁 문구", "string"), ("이 줄을 뺍니다", "jsx_text"), ("${n}개의 항목이 선택되었습니다", "template")}


def test_line_numbers_and_context():
    f = next(f for f in extract_strings(Path("Row.tsx"), SRC) if f.text == "이 줄을 뺍니다")
    assert f.line == 7 and "<Button" in f.context and "<div" in f.context


def test_changed_text_limits_scope():
    got = extract_strings(Path("Row.tsx"), SRC, changed_text='<div title="툴팁 문구">')
    assert [f.text for f in got] == ["툴팁 문구"]


def test_changed_text_not_in_file_falls_back_to_snippet():
    got = extract_strings(Path("Row.tsx"), SRC, changed_text='<b>없는 문구</b>')
    assert [(f.text, f.line) for f in got] == [("없는 문구", 0)]


def test_multiline_jsx_text():
    src = "<p>\n  아직 만든 프로젝트가\n  없습니다\n</p>"
    assert [f.text for f in extract_strings(Path("A.tsx"), src)] == ["아직 만든 프로젝트가 없습니다"]


def test_block_comment_and_escaped_quotes():
    src = '/* 블록\n 주석 */ const a = "따옴표 \\" 포함"; const b = \'작은 따옴표\''
    assert {f.text for f in extract_strings(Path("a.ts"), src)} == {'따옴표 \\" 포함', "작은 따옴표"}


def test_koux_ignore_previous_line():
    src = '// koux-ignore\nconst a = "무시할 문구"\nconst b = "검사할 문구"'
    assert [f.text for f in extract_strings(Path("a.ts"), src)] == ["검사할 문구"]


def test_json_values():
    got = extract_strings(Path("locales/ko/common.json"), '{"save": "저장하기", "nested": {"del": "이 줄을 뺍니다"}, "en": "OK"}')
    assert {f.text for f in got} == {"저장하기", "이 줄을 뺍니다"}
    assert all(f.kind == "json_value" for f in got)


def test_vue_template_text_and_html_comment():
    src = "<template>\n  <!-- 주석 -->\n  <button>저장하기</button>\n</template>"
    assert [f.text for f in extract_strings(Path("A.vue"), src)] == ["저장하기"]


def test_targets():
    cfg = ProjectConfig(root=Path("."))
    assert is_target(Path("src/A.tsx"), cfg) and not is_target(Path("node_modules/x/A.tsx"), cfg)
    assert is_target(Path("locales/ko/a.json"), cfg) and not is_target(Path("locales/en/a.json"), cfg)
    assert is_target(Path("i18n/ko-KR.json"), cfg) and is_target(Path("messages.ko.json"), cfg)
    assert not is_target(Path("package.json"), cfg) and not is_target(Path("README.md"), cfg)
    assert is_test_file(Path("src/A.test.tsx")) and is_test_file(Path("src/__tests__/A.tsx"))
    assert is_test_file(Path("e2e/login.spec.ts")) and not is_test_file(Path("src/A.tsx"))


def test_project_include_exclude(tmp_path):
    cfg = ProjectConfig(root=tmp_path, include=["**/*.mdx"], exclude=["legacy/**"])
    assert is_target(tmp_path / "docs/a.mdx", cfg)
    assert not is_target(tmp_path / "legacy/A.tsx", cfg)
