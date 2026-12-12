# FaceSort 폴더 단위 분류 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development.
> **⚠ 사용자 테스트 정책:** 테스트 코드는 작성하되 실행은 사용자가 명시 요청한 경우에만. 보고에 "회귀 테스트 미실행 — 사용자 정책". import 확인·실사용 스모크 스크립트·빌드 기동 확인은 허용.

**Goal:** 입력 루트 바로 아래 폴더는 이미 인물별로 정리돼 있다. 각 폴더를 한 단위로 보고, 폴더 안 영상들의 판정을 투표해 가장 확률 높은 인물 폴더로 **폴더째** 이동한다 (`출력/Person_0001/A/...`). 루트에 직접 놓인 영상은 지금처럼 영상별로 분류한다. 접미사형 인덱스 시트(`clip_thumbs.jpg`, `clip_s.jpg`, `clip-sheet.jpg`)도 짝지어 함께 이동한다.

**사용자 결정 (2026-12-12):** 출력 = 폴더 그대로 넣기 / 단위 = 루트 바로 아래 폴더(하위 전부 포함) / 루트 영상 = 영상별 분류 / 시트 = 접미사 붙은 이름.

**Architecture:** 얼굴 추출·영상별 판정(build_plan)은 그대로 둔다. 그 결과를 **단위(unit)** 로 묶는 단계를 추가한다: 폴더 단위는 소속 영상들의 주인공 판정을 얼굴 수 가중치로 투표, 승자 = 폴더의 인물, 신뢰도 = 승자 득표 / 전체 득표. plan.json은 v2로 바꿔 `units` 목록을 저장하고, mover는 폴더 단위를 디렉터리째 이동한다. GUI 검토와 리포트도 단위 기준으로 바꾼다. `Config.folder_units`(기본 True)로 끌 수 있다(끄면 기존과 같은 영상별 동작).

---

## plan.json v2

```json
{
  "version": 2,
  "input_root": "...", "output_root": "...",
  "units": [
    {
      "kind": "folder",                    // "folder" | "video"
      "path": "D:/root/A",                 // folder path, or the video path
      "sheet": null,                       // video kind only
      "person": "Person_0001",             // editable target
      "auto_person": "Person_0001",        // what the analysis decided (never edited)
      "confidence": 0.83,                  // folder: winner share of weighted votes; video: null
      "votes": {"Person_0001": 40, "Person_0003": 8},   // folder only; weight = primary-track face count
      "others": ["Person_0003"],           // folder: minority vote names; video: co-stars (with "?" for uncertain)
      "crops": ["<b64>", "..."],           // up to 6 (folder: from agreeing videos) / 3 (video)
      "videos": [{"path": "D:/root/A/x.mp4", "person": "Person_0001"}, ...]   // per-video detected person
    }
  ]
}
```

---

### Task F1: 접미사형 시트 짝짓기

**Files:** `src/facesort/scan.py`, `tests/test_scan.py`

- [ ] 같은 폴더의 이미지와 영상 짝짓기 우선순위: (1) 전체 이름 `clip.mp4.jpg` (2) 확장자만 다른 `clip.jpg` (3) **접미사형**: 이미지 stem이 `영상 stem + 구분자(_ - . 공백) + 접미사(1~24자)`. 비교는 대소문자 무시.
- [ ] (2)(3)은 같은 폴더에 같은 stem 영상이 2개 이상이면(`clip.mp4`, `clip.mkv`) 짝짓지 않음 (기존 규칙 유지). 한 이미지가 여러 영상의 접미사 후보면(`clip_1_s.jpg` ↔ `clip.mp4`, `clip_1.mp4`) **가장 긴 stem** 영상에 붙임. 한 이미지는 최대 한 영상에만, 한 영상은 최대 한 시트(우선순위 높은 것)만.
- [ ] 테스트: `clip_thumbs.jpg`, `clip-sheet.png`, `clip s.jpg`, 최장 stem 규칙, 우선순위(`clip.mp4.jpg` > `clip.jpg` > `clip_s.jpg`), 무관한 `clipboard.jpg`는 짝 아님(구분자 없음).
- [ ] Commit `feat: pair suffix-style index sheets` + push.

### Task F2: 단위(unit) 분류 코어

**Files:** `config.py`, `pipeline.py`, `planio.py`, `mover.py`, `service.py`, `cli.py`, `report.py`, 관련 tests (`test_pipeline.py`, `test_mover.py`, `test_service.py`, `test_cli.py`, `test_report.py`).

- [ ] `Config.folder_units: bool = True` (추출 키에 포함하지 않음).
- [ ] `pipeline.VideoAssignment`에 `weight: int = 0` (주인공 track 얼굴 수) 추가.
- [ ] `pipeline.Unit` dataclass: `kind, path, sheet, person, auto_person, confidence, votes, others, crops, videos: list[VideoAssignment]`. `PlanResult`에 `units: list[Unit]` 추가.
- [ ] `pipeline.group_units(assignments, input_root, folder_units) -> list[Unit]`:
  - 단위 키: 영상이 `input_root/X/...` 아래면 폴더 `input_root/X`, 루트 직속이면 영상 자체. `folder_units=False`면 전부 영상 단위.
  - 폴더 투표: 특수(미확정/얼굴 없음)가 아닌 영상의 `votes[person] += weight`. 승자 = 최대 득표(동점: 영상 수 많은 쪽, 그다음 이름순). 득표 없으면 소속 영상 중 미확정이 하나라도 있으면 `_unsure`, 아니면 `_noface`. `confidence = votes[winner]/sum(votes)`(득표 없으면 None). `others` = 승자 외 득표 인물(득표순). `crops` = 승자와 일치하는 영상들의 크롭에서 최대 6장.
  - 영상 단위: 기존 VideoAssignment 값을 그대로 옮김(`votes={}`, `confidence=None`).
- [ ] **신규 이름 압축**: 단위 승자로 쓰이지 않은 신규 `Person_NNNN`이 생겨 번호가 비면, 실제 사용된 신규 이름만 단위 수 내림차순으로 다음 빈 번호부터 다시 매긴다(갤러리 매칭 이름은 유지). `votes`/`others`/`videos[].person`/`people`도 같은 매핑으로 바꾼다.
- [ ] `build_plan(..., input_root=None)`에서 units까지 채우도록 연결(`input_root` 없으면 전부 영상 단위). `service.run_analysis`가 `cfg.folder_units`와 input_root를 넘김.
- [ ] `planio.write_plan`: v2 형식(위 스키마). `read_plan`은 v2만 지원하고 v1이면 `ValueError("old plan format, run analysis again")`.
- [ ] `mover.groups_from_plan`: `units` 기준. 폴더 단위는 `MoveGroup((folder,), out/person)`이며 디렉터리를 **통째로** `shutil.move`, 이름 충돌 시 `A (1)`. 영상 단위는 기존처럼 영상+시트. 이동 로그/undo는 디렉터리도 그대로 동작해야 함(확인).
- [ ] `service.check_roots`: `folder_units`일 때 출력 폴더가 `input_root/X/...` 안에 있으면(= 이동될 폴더 안) `InvalidRoots("출력 폴더가 입력 폴더의 하위 폴더 안에 있으면 폴더째 이동할 수 없습니다")`. 출력이 `input_root/out`처럼 루트 직속 폴더 자체인 경우는 그 폴더가 스캔에서 제외되므로 허용.
- [ ] `service.apply_plan` 갤러리 학습: 이동 성공한 단위 중 최종 person이 특수가 아니면, 그 단위의 `videos` 중 **감지 person == auto_person** 인 영상들의 pending 기여분을 최종 person에 더한다(영상 단위는 그 영상 기여분). 실패 단위는 plan.json에 남김(기존 규칙).
- [ ] `run_analysis` 요약: `n_units`, `n_folders` 추가. `cli run`에 `--per-video` 플래그(=folder_units False). CLI 요약 메시지에 단위 수 반영.
- [ ] `report.py`: 단위 기준(폴더 행: 폴더명, 영상 수, 신뢰도 %, 득표 분포; 영상 행: 기존).
- [ ] 테스트: 폴더 투표(다수결·가중치·동점 규칙·전부 얼굴 없음·미확정), 루트 영상 단위, folder_units=False, 이름 압축, v2 왕복, 폴더 이동/충돌/undo, check_roots 폴더 모드, apply 갤러리 학습(불일치 영상 제외). 기존 테스트는 새 형식에 맞게 갱신.
- [ ] 스모크(허용): `%TEMP%\facesort_e2e\in`의 영상들로 `root/A/{A1.mp4,A1.jpg,A2.mp4}`, `root/B/B1.mp4`, `root/C1.mp4`, `root/C1_s.jpg` 구조를 만들어 `.venv/Scripts/facesort.exe run/apply/undo` → `out/Person_x/A/`(폴더째), `out/Person_y/B/`, `out/Person_z/C1.mp4 + C1_s.jpg`.
- [ ] Commit `feat: classify top-level folders as units and move them whole` + push.

### Task F3: GUI 단위 검토

**Files:** `src/facesort/review.py`, `src/facesort/gui/review_widget.py`, `src/facesort/gui/main_window.py`, `tests/test_review.py`, `tests/test_gui.py`.

- [ ] `ReviewModel`: 항목 = 단위(v2 `units`). `Entry`에 `kind, path, sheet, auto_person, confidence, votes, videos` 반영. `videos_of` → `units_of`(기존 호출부 갱신). move/merge/rename은 `person`만 바꿈(`auto_person` 불변). `counts()`에 `units`, `folders`, `videos`(총 영상 수).
- [ ] 검토 표 열: 얼굴 | 이름(폴더명 또는 파일명) | 종류("폴더 · 영상 N" / "영상") | 신뢰도(폴더만, %) | 위치 | 기타 인물. 신뢰도 < 60% 행은 경고색 배경 + 툴팁에 득표 분포(`Person_0001 40 · Person_0003 8`). 더블클릭: 폴더면 탐색기로 열기, 영상이면 재생.
- [ ] 인물 목록 카운트는 단위 수, 툴팁에 총 영상 수.
- [ ] 고급 설정에 체크박스 "루트 아래 폴더를 한 인물로 보고 폴더째 이동" (기본 켬, QSettings 저장) → `Config.folder_units`.
- [ ] 이동 확인 대화상자 문구: "폴더 N개, 영상 M개 → 인물 폴더 K개".
- [ ] 스모크(허용): F2 스모크와 같은 구조로 GUI 오프스크린 스크립트 → 분석 후 표에 폴더 행, 신뢰도 표시, 폴더 행을 다른 인물로 이동 → plan.json 반영, 이동 실행 → 폴더째 이동, 되돌리기. 실제 화면 캡처 1장.
- [ ] Commit `feat: review folder units in the gui` + push.

### Task F4: 재빌드 + 문서

- [ ] README/설계 문서에 폴더 단위 동작·옵션 추가. `packaging/build.ps1`로 재빌드, `FaceSort.exe --smoke` 0, `facesort-cli.exe`로 F2 스모크 구조 재확인.
- [ ] Commit `docs: folder-unit classification` + push.
