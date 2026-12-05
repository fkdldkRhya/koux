# 커밋 기록 채점 (history eval)

사람이 실제로 고친 문구를 정답으로 쓴다. 저장소 데이터는 작업 폴더(스크래치)에만 둔다: 이 폴더에는 스크립트만.

1. `mine.py <repo> <work>/pairs2.json` — 화면 문구 파일의 전/후 쌍(커밋·날짜·파일)
2. `git -C <repo> archive $(git -C <repo> rev-list -1 --before=<cutoff> HEAD) | tar -x -C <work>/snap` — 컷오프 시점 스냅숏
3. `prep.py <work> <repo> <cutoff>` — 학습 쌍에서 단어 규칙(rules.json), 시험 쌍 100(pos), 컷오프~HEAD 동안 안 바뀐 문구 100(neg)
4. `examples.py <work> <cutoff>` — D/F용 실제 수정 예시
5. `run.py <work> A,B,...` — 설정별 결과: 사람과 같은 방향(hit), 다른 방향(other), 안 고침, 음성 문구를 바꾼 수(과교정)

결과와 해석: docs/superpowers/specs/2026-12-05-project-conventions-design.md "커밋 기록 채점".
