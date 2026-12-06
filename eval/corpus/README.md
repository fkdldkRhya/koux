# Pre-AI 한국어 UX 코퍼스 채굴기 (`eval/corpus`)

이 폴더에는 **채굴 스크립트와 검증된 매니페스트만** 둡니다.
실제 클론된 저장소와 채굴된 비공개 데이터셋은 gitignore된 `.private-data/`(또는 외부 비공개 경로 `--out`)에만 저장합니다.

## 설계 원칙 (Fable + Astra 비판 검토 반영)
1. **이중 시점 Pre-AI 컷오프:** `author_date(%as)`와 `commit_date(%cs)`가 모두 `--cutoff`(기본 `2023-06-30`, 엄격 `2022-11-30`) 이전인 커밋만 Pre-AI 코퍼스로 분류합니다.
2. **커밋 시점 SPDX 라이선스 검증:** 커밋 트리의 `LICENSE` 파일에서 `MIT` / `Apache-2.0` 여부를 직접 확인해 `spdx_at_commit`으로 기록합니다.
3. **AI 컨트리뷰터·자동화·일괄 동기화 4중 + 구조 필터:**
   - 작성자·이메일(봇/AI 계정), `Co-Authored-By`/트레일러, 커밋 메시지 시그니처, AI 설정 파일(`CLAUDE.md`, `AGENTS.md`, `.cursorrules` 등) 최초 도입 시점 이후 여부
   - 구조 신호: `locales_touched >= 3`, 다중 로케일 `keys_changed > 50`, 단일 로케일 대량 덤프 `keys_changed > 200` 차단 (Crowdin/Transifex 일괄 동기화 차단, 단일 로케일 사람 PR은 보존)
   - AI 작성 커밋은 무조건 삭제하지 않고 `author_class`(`human` | `bot` | `ai_assisted`)로 라벨링해 별도 트랙으로 보존 가능(`--include-post-ai`)
4. **의미 보존 필터:**
   - i18n 파일(JSON/YAML/TS/INI map)은 `difflib`이 아니라 **정확한 키 경로**로 정렬하고, 같은 커밋에서 영어 원문(`en_before != en_after`)이 바뀌었으면 `change_scope="semantic"`으로 제외
   - 소스 UI 파일은 문자열 바깥 코드 골격이 바뀐 헝크를 `code_also_changed=true` (`functional`)로 제외
   - 플레이스홀더 집합·숫자·부정 표현이 바뀐 쌍을 `functional`로 제외
5. **`keep` 생존 편향 차단:**
   - 손댄 적 없는 문자열은 절대 `keep`으로 쓰지 않고 `unknown_pool.jsonl`(`label_status="unknown"`)에만 분리
   - 사람이 수정한 `after`가 컷오프 스냅숏까지 유지된 경우만 `survived_keep.jsonl`(`label_status="survived_after"`)로 기록
6. **도메인 스키마 예약:** 모든 레코드에 `domain: "ui"`를 기록해 향후 실용 문서(`report` | `resume` | `paper`) 확장 시 스키마 호환을 유지합니다.

## 3단계 파이프라인 실행
```bash
# 1단계: Pre-AI MIT/Apache-2.0 채굴
.venv/bin/python eval/corpus/mine_pre_ai.py \
  --manifest eval/corpus/repos.yaml \
  --clones .private-data/clones \
  --cutoff 2023-06-30 \
  --out .private-data/corpus_v1

# 2단계: defect / house_style / regression / semantic 2차 분류 (배치별 자동 체크포인트)
.venv/bin/python eval/corpus/triage_pairs.py \
  .private-data/corpus_v1/pairs_clean.jsonl \
  --out .private-data/corpus_v1/triage \
  --mode llm --batch 8 --resume

# 3단계: 저장소 단위 층화 분할(누수 차단) + rules-only 베이스라인 측정
.venv/bin/python eval/corpus/eval_baseline.py \
  --corpus .private-data/corpus_v1
```
