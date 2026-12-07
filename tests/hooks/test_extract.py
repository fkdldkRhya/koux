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
    assert not is_target(Path("tools/schema.d.ts"), cfg)
    head = "// This file was auto-generated by openapi-typescript.\n// Do not make direct changes.\n"
    assert extract_strings(Path("src/schema.ts"), head + 'export const A = "목록";\n') == []


def test_openapi_files_excluded_by_default_but_opt_in_tagged_api_doc(tmp_path):
    cfg = ProjectConfig(root=tmp_path)
    assert not is_target(tmp_path / "apps/api/src/models/models-openapi.ts", cfg)
    assert not is_target(tmp_path / "apps/api/openapi.json", cfg)
    assert not is_target(tmp_path / "apps/api/foo-swagger-v2.ts", cfg)
    assert not is_target(tmp_path / "apps/api/openapi.config.ts", cfg)
    assert not is_target(tmp_path / "tools/schema.d.ts", cfg)
    # UI 컴포넌트(.tsx)는 이름에 Swagger가 들어가도 제외하지 않는다
    assert is_target(tmp_path / "apps/web/src/Swagger.tsx", cfg)

    opt_in = ProjectConfig(root=tmp_path, include=["**/*-openapi.ts", "**/*.d.ts", "**/openapi.json"])
    assert is_target(tmp_path / "apps/api/src/models/models-openapi.ts", opt_in)
    assert is_target(tmp_path / "tools/schema.d.ts", opt_in)
    assert is_target(tmp_path / "apps/api/openapi.json", opt_in)
    src = 'const Q = q("fields", str, "찾는 칸(쉼표로, 비우면 통합검색 칸)");\n'
    found = extract_strings(Path("apps/api/src/models/models-openapi.ts"), src)
    assert len(found) == 1
    assert found[0].component_type == "api_doc" and found[0].identifier == "fields"


def test_swagger_decorators_skipped_while_runtime_errors_kept():
    src = '''export class CostDealsController {
  @ApiOperation({ operationId: "costDealApprove", summary: "협의 승인(승인자·시각을 남김)" })
  @ApiQuery({ name: "fields", description: "찾는 칸(쉼표로, 비우면 통합검색 칸)" })
  // http://example.com
  const u = "http://example.com"; @ApiResponse({ description: "성공 응답" })
  async approve() {
    throw new NotFoundException("결재를 사용하지 않는 문서 종류입니다.");
  }
}'''
    ui_only = extract_strings(Path("apps/api/src/cost-deals.controller.ts"), src)
    assert [f.text for f in ui_only] == ["결재를 사용하지 않는 문서 종류입니다."]
    assert ui_only[0].component_type == "auto"

    with_api = extract_strings(Path("apps/api/src/cost-deals.controller.ts"), src, include_api_docs=True)
    by_text = {f.text: f for f in with_api}
    assert by_text["협의 승인(승인자·시각을 남김)"].component_type == "api_doc"
    assert by_text["찾는 칸(쉼표로, 비우면 통합검색 칸)"].component_type == "api_doc"
    assert by_text["성공 응답"].component_type == "api_doc"
    assert by_text["결재를 사용하지 않는 문서 종류입니다."].component_type == "auto"


def test_openapi_json_skipped_by_default_and_extracts_identifiers_when_enabled():
    spec = '''{
  "openapi": "3.0.0",
  "paths": {
    "/models": {
      "get": {
        "operationId": "listModels",
        "summary": "모델 목록",
        "parameters": [
          {"name": "fields", "in": "query", "description": "찾는 칸(쉼표로, 비우면 통합검색 칸)"}
        ]
      }
    }
  }
}'''
    assert extract_strings(Path("openapi.json"), spec) == []
    got = extract_strings(Path("openapi.json"), spec, include_api_docs=True)
    by_text = {f.text: f for f in got}
    assert by_text["모델 목록"].identifier == "listModels.summary" and by_text["모델 목록"].component_type == "api_doc"
    assert by_text["찾는 칸(쉼표로, 비우면 통합검색 칸)"].identifier == "query:fields"


def test_structured_identifiers_for_code_and_i18n_json():
    jsx = '<Input placeholder="이름을 입력하세요..." />\n<Button onClick={go}>저장하기</Button>\n'
    by_text = {f.text: f for f in extract_strings(Path("Form.tsx"), jsx)}
    assert by_text["이름을 입력하세요..."].identifier == "placeholder"
    assert by_text["저장하기"].identifier == "Button"

    ts = 'export const MSG = { "win.discard": "적용하지 않고 닫기" };\n'
    assert extract_strings(Path("spec.ts"), ts)[0].identifier == "win.discard"

    # 삼항 연산자나 generic 키(description)는 식별자로 오인하지 않는다
    misc = 'const x = ok ? done : "완료됨";\nconst y = { description: "설명 문구" };\n'
    by_misc = {f.text: f for f in extract_strings(Path("misc.ts"), misc)}
    assert by_misc["완료됨"].identifier is None
    assert by_misc["설명 문구"].identifier is None

    i18n = '{"win": {"discard": "적용하지 않고 닫기"}}'
    assert extract_strings(Path("locales/ko/spec.json"), i18n)[0].identifier == "win.discard"


def test_hook_handle_edit_wires_openapi_opt_in_and_keeps_ui_identifier_clean(tmp_path, monkeypatch):
    from koux.config import Settings
    from koux.hooks import core
    from koux.hooks.agents.base import EditEvent, EditedFile
    from koux.hooks.worker import load_job

    spawned: list[Path] = []
    monkeypatch.setattr(core, "spawn_worker", lambda jp: spawned.append(jp))

    (tmp_path / ".koux.yaml").write_text("include:\n  - openapi.json\n", encoding="utf-8")
    spec = tmp_path / "openapi.json"
    spec.write_text('{"openapi":"3.0.0","paths":{"/m":{"get":{"operationId":"m","summary":"담당자 저장(통째로)"}}}}', encoding="utf-8")
    ui = tmp_path / "Button.tsx"
    ui.write_text('export const B = () => <Button>적용하지 않고 닫기</Button>;\n', encoding="utf-8")

    settings = Settings(home=tmp_path / ".koux-home")
    ev = EditEvent(agent="claude", session_id="s1", cwd=tmp_path, files=[EditedFile(path=spec), EditedFile(path=ui)])
    core.handle_edit(ev, settings, deliver=False)

    assert len(spawned) == 1
    job = load_job(spawned[0])
    by_text = {it["text"]: it for it in job["items"]}
    # opt-in된 openapi.json은 추출되고 api_doc + identifier가 붙는다
    assert by_text["담당자 저장(통째로)"]["component_type"] == "api_doc"
    assert by_text["담당자 저장(통째로)"]["identifier"] == "m.summary"
    # 일반 UI 문구는 identifier를 모델에 넘기지 않아 기존 UI 프롬프트와 바이트 동일성을 유지한다
    assert "identifier" not in by_text["적용하지 않고 닫기"]
    assert by_text["적용하지 않고 닫기"]["component_type"] == "auto"


def test_monorepo_default_vs_opt_in_and_count_open_resolution(tmp_path, monkeypatch):
    """실제 NestJS+React 모노레포(openapi.json, *-openapi.ts, Nest 컨트롤러, React UI)의 기본 제외 vs opt-in 동작."""
    from koux.config import Settings
    from koux.hooks import core
    from koux.hooks.agents.base import EditEvent, EditedFile
    from koux.hooks.extract import count_open
    from koux.hooks.worker import load_job

    spawned: list[Path] = []
    monkeypatch.setattr(core, "spawn_worker", lambda jp: spawned.append(jp))
    (tmp_path / ".git").mkdir()

    openapi = tmp_path / "apps/api/openapi.json"
    models_api = tmp_path / "apps/api/src/models/models-openapi.ts"
    controller = tmp_path / "apps/api/src/cost-deals/cost-deals.controller.ts"
    ui = tmp_path / "apps/web/src/components/SpecSheet.tsx"
    for p in (openapi, models_api, controller, ui):
        p.parent.mkdir(parents=True, exist_ok=True)

    openapi.write_text('{"openapi":"3.0.0","paths":{"/contacts":{"put":{"operationId":"SaveContacts","summary":"담당자 저장(통째로)(B03)"}}}}', encoding="utf-8")
    models_api.write_text('export const Q = q("fields", str, "찾는 칸(쉼표로, 비우면 통합검색 칸)");\n', encoding="utf-8")
    controller.write_text(
        'export class CostDealsController {\n'
        '  @ApiOperation({ summary: "협의 승인(승인자·시각을 남김)" })\n'
        '  approve() { throw new NotFoundException("결재를 사용하지 않는 문서 종류입니다."); }\n'
        '}\n',
        encoding="utf-8",
    )
    ui.write_text('export const S = () => <Button>적용하지 않고 닫기</Button>;\n', encoding="utf-8")

    files = [EditedFile(path=p) for p in (openapi, models_api, controller, ui)]
    # 1) 기본 설정: OpenAPI 파일과 @ApiOperation은 건너뛰고 런타임 오류·React UI만 검수
    core.handle_edit(EditEvent(agent="claude", session_id="s-default", cwd=tmp_path, files=files), Settings(home=tmp_path / ".h1"), deliver=False)
    job_default = load_job(spawned[-1])
    texts_default = {it["text"]: it for it in job_default["items"]}
    assert set(texts_default) == {"결재를 사용하지 않는 문서 종류입니다.", "적용하지 않고 닫기"}
    assert all("identifier" not in it and it["component_type"] == "auto" for it in texts_default.values())

    # 2) opt-in 설정: OpenAPI/컨트롤러까지 포함해 api_doc + identifier로 검수, 수정 후 count_open 0 확인
    (tmp_path / ".koux.yaml").write_text(
        "include:\n  - apps/api/openapi.json\n  - '**/*-openapi.ts'\n  - '**/*.controller.ts'\n",
        encoding="utf-8",
    )
    core.handle_edit(EditEvent(agent="claude", session_id="s-optin", cwd=tmp_path, files=files), Settings(home=tmp_path / ".h2"), deliver=False)
    job_optin = load_job(spawned[-1])
    texts_optin = {it["text"]: it for it in job_optin["items"]}
    assert texts_optin["담당자 저장(통째로)(B03)"]["component_type"] == "api_doc"
    assert texts_optin["담당자 저장(통째로)(B03)"]["identifier"] == "SaveContacts.summary"
    assert texts_optin["찾는 칸(쉼표로, 비우면 통합검색 칸)"]["identifier"] == "fields"
    assert texts_optin["협의 승인(승인자·시각을 남김)"]["component_type"] == "api_doc"
    assert texts_optin["결재를 사용하지 않는 문서 종류입니다."]["component_type"] == "auto"
    assert "identifier" not in texts_optin["적용하지 않고 닫기"]

    assert count_open(openapi, "담당자 저장(통째로)(B03)") == 1
    openapi.write_text(openapi.read_text(encoding="utf-8").replace("담당자 저장(통째로)(B03)", "담당자 목록 전체 교체(B03)"), encoding="utf-8")
    assert count_open(openapi, "담당자 저장(통째로)(B03)") == 0


def test_api_doc_balanced_identifier_and_type_extraction(tmp_path):
    api_ts = tmp_path / "predictions-openapi.ts"
    api_src = """
    const schema = z.object({
      changed: z.boolean().nullable().describe("좌표가 바뀌었나(처음 정함 포함)"),
      missingProcesses: z.number().int().describe("공정을 찾지 못해 뺀 줄 수(created 일 때)"),
      today: z.object({
        used: z.number().describe("오늘 질문 수"),
        enabled: z.boolean(),
      }).describe("오늘 사용량 요약"),
    });
    const obj = {
      properties: {
        wonAmount: { ...nstr, description: "원화 금액(원 단위 글자)" },
        active: { type: "boolean", description: "사용 여부" },
        items: { type: "array", description: "목록 설명" },
      },
    };
    """
    found = {f.text: f.identifier for f in extract_strings(api_ts, api_src, include_api_docs=True)}
    assert found["좌표가 바뀌었나(처음 정함 포함)"] == "changed (boolean)"
    assert found["공정을 찾지 못해 뺀 줄 수(created 일 때)"] == "missingProcesses (number)"
    # 중첩 객체의 .describe()는 안쪽 enabled가 아니라 바깥 키 today를 잡아야 한다
    assert found["오늘 사용량 요약"] == "today"
    assert found["오늘 질문 수"] == "used (number)"
    assert found["원화 금액(원 단위 글자)"] == "wonAmount"
    assert found["사용 여부"] == "active (boolean)"
    # OpenAPI 구조 키(items 등)는 잘못된 식별자로 뽑지 않는다
    assert found["목록 설명"] is None

    # 일반 UI 파일에서는 Zod/객체 상위 키 추출이 동작하지 않아 UI 경로를 오염시키지 않는다
    ui_ts = tmp_path / "form.tsx"
    ui_src = 'const form = { changed: z.boolean().describe("바뀌었나요?"), modal: { description: "안내 문구" } };\n'
    ui_found = {f.text: f.identifier for f in extract_strings(ui_ts, ui_src)}
    assert ui_found["바뀌었나요?"] is None
    assert ui_found["안내 문구"] is None



def test_developer_strings_are_not_ui_copy():
    """로그·명령줄 도움말·환경변수 설명은 화면 문구가 아니다 (emma: 길이를 맞춘 '안 고친 문구' 150개 중 약 20개가 이런 문자열)."""
    from koux.hooks.extract import is_dev_string

    for t in ["git 훅 경로(core.hooksPath)를 바꾸지 않는다.", "${category} 에 ${id} 가 없다", "SMTP_USER 와 함께 준다",
              "  approve    위험 변경 승인 기록을 쓴다(--key 변경 키 --by 승인자)", "도구 안 권한 판정 실패 — ${screen} ${action} 를 막는다",
              "EMMA_FX_AUTO_DAYS 는 1~31 의 정수여야 합니다."]:
        assert is_dev_string(t), t
    for t in ["저장했습니다.", "환경 변수에서 삭제하세요.", "링크 id 가 너무 많습니다(${MAX_LINK_IDS}개까지).", "같은 날에 쉬는 날이 이미 있습니다.",
              "데이터 없음", "다시 시도", "PCB 사양서를 저장했습니다"]:
        assert not is_dev_string(t), t
    src = 'export const A = "저장했습니다.";\nconst log = "git 훅 경로를 바꾸지 않는다.";\n'
    assert [f.text for f in extract_strings(Path("src/a.ts"), src)] == ["저장했습니다."]
