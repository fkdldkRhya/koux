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


def texts(src, name="A.tsx"):
    return [f.text for f in extract_strings(Path(name), src)]


# JSX 텍스트에 괄호·따옴표·등호·세미콜론이 있어도 한 덩어리로 잡는다
def test_jsx_text_with_punctuation():
    assert texts("<p>비밀번호 (8자 이상)</p>") == ["비밀번호 (8자 이상)"]
    assert texts("<p>Kim's 프로필</p>") == ["Kim's 프로필"]
    assert texts("<p>'확인'을 눌러 주세요</p>") == ["'확인'을 눌러 주세요"]
    assert texts("<span>가격 = 1,000원; 부가세 별도</span>") == ["가격 = 1,000원; 부가세 별도"]
    assert texts('<Button onClick={() => go()}>저장 (임시)</Button>') == ["저장 (임시)"]
    assert texts("return (\n  <>\n    도움말 (선택)\n  </>\n)") == ["도움말 (선택)"]


# 태그가 아닌 > 뒤의 코드를 JSX 텍스트로 착각하지 않는다
def test_non_tag_gt_is_not_jsx_text():
    assert texts('const f = (a) => a > 0 ? "많음" : "적음"\n<p>끝</p>') == ["많음", "적음", "끝"]
    assert texts('const s = useState<string>("기본값");') == ["기본값"]


# 비교·분기용 문자열은 UI 문구가 아니다
def test_comparison_literals_skipped():
    src = '''if (status === "결제대기") go()
if ("완료" !== s) stop()
const ok = kind == '취소'
switch (s) {
  case "환불":
    break
}
<p>{status === "완료" ? "결제가 끝났어요" : "결제 중이에요"}</p>'''
    assert texts(src) == ["결제가 끝났어요", "결제 중이에요"]


def test_gt_inside_attribute_braces_is_not_tag_end():
    assert texts('<Badge title={n > 0 ? "많음" : "없음"}>알림 (새 글)</Badge>') == ["많음", "없음", "알림 (새 글)"]


def test_jsx_text_keeps_simple_expressions():
    assert texts("<p>총 {items.length}개 상품을 결제합니다.</p>") == ["총 {items.length}개 상품을 결제합니다."]
    assert texts("<p>{user?.name}님, 안녕하세요</p>") == ["{user?.name}님, 안녕하세요"]
    # 복잡한 식(문자열·JSX 포함)은 끊고 안쪽을 따로 본다
    assert texts('<p>상태: {ok ? "정상" : "오류"}</p>') == ["상태:", "정상", "오류"]
    assert texts("<p>안내 {/* koux 메모 */} 문구</p>") == ["안내", "문구"]


def test_tag_with_lt_inside_attribute():
    assert texts("<Button disabled={items.length < 1}>다음 단계로 진행합니다</Button>") == ["다음 단계로 진행합니다"]


def test_type_union_literals_skipped():
    src = 'type Step = "입력" | "확인"\nconst [s] = useState<"입력" | "완료">("입력")\nconst t = a || "기본 문구"'
    assert texts(src) == ["입력", "기본 문구"]


# 실제 저장소(emma)에서 찾은 오탐: .ts 파일의 주석·타입 정의가 JSX 텍스트로 잡혔다
TS_API = '''export const api = {
  async first() {
    return 1;
  }

  /** F04 사양 현황 */
  async confirmed(q: ListQuery): Promise<Page<Row>> {
    return get("/specs", q);
  },
};
export interface Paths {
  "/a": {
    parameters: {
      query?: never;
    };
    /** 내 권한(화면별 동작) */
    get: operations["myPerms"];
  };
}
export const MSG = "저장했어요";
'''


def test_ts_file_has_no_jsx_text():
    found = extract_strings(Path("src/api/spec-api.ts"), TS_API)
    assert [f.text for f in found] == ["저장했어요"]


def test_comment_after_brace_is_not_jsx_text():
    src = 'function A() {}\n/** 수량 칸 하나 */\nfunction B() {\n  return <p>저장</p>\n}\n'
    assert [f.text for f in extract_strings(Path("src/B.tsx"), src)] == ["저장"]


def test_generated_files_are_skipped():
    cfg = ProjectConfig(root=Path("."))
    assert not is_target(Path("src/api/generated/schema.ts"), cfg)
    assert not is_target(Path("src/__generated__/gql.ts"), cfg) and not is_target(Path("src/api.gen.ts"), cfg)
    head = "// This file was auto-generated by openapi-typescript.\n// Do not make direct changes.\n"
    assert extract_strings(Path("src/schema.ts"), head + 'export const A = "목록";\n') == []
