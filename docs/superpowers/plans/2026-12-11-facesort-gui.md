# FaceSort GUI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax.

> **⚠ 사용자 테스트 정책:** 테스트 코드는 작성하되 **실행은 사용자가 명시 요청한 경우에만** 한다. 보고에 "회귀 테스트 미실행 — 사용자 정책"을 적는다. import 확인, 빌드 산출물 기동 확인은 허용.

**Goal:** 완성된 FaceSort 엔진 위에 PySide6 데스크톱 GUI를 얹는다. 폴더 선택 → 분석(진행률/취소) → **앱 안에서 분류 검토·수정**(영상 이동, 인물 합치기, 이름 변경, 미확정 배정) → 이동 실행 / 되돌리기. CLI는 유지하고 빌드본에 `FaceSort.exe`(GUI)와 `facesort-cli.exe`를 함께 넣는다.

**Architecture:** `cli.py`의 run/apply/undo/rename 로직을 UI 비의존 `service.py`로 옮기고 CLI와 GUI가 공유한다. 검토 편집 상태는 Qt 비의존 `review.py`(ReviewModel)가 plan.json 데이터 위에서 관리하고, 변경 즉시 plan.json에 저장한다 (apply는 항상 plan.json 기준 — 기존 갤러리 학습 로직이 최종 `person` 값으로 재집계하므로 수동 수정도 그대로 학습된다). GUI 장시간 작업(분석/이동)은 QThread 워커에서 돌린다.

**Tech Stack:** 기존 + `PySide6-Essentials>=6.7`, dev: `pytest-qt`.

**결정 사항 (사용자 확인, 2026-12-11):** PySide6 / 앱 내 완전 검토 / GUI·CLI 둘 다 유지.

---

## File Structure

```
src/facesort/
  service.py          # NEW: run_analysis, apply_plan, undo_last, rename_person, load/save plan, make_analyzer
  review.py           # NEW: ReviewModel (Qt 비의존)
  planio.py           # MODIFY: plan.json에 "crops"(base64 JPEG 목록) 포함
  faces.py            # MODIFY: OnnxFaceAnalyzer(log=...) → ensure_models(progress=log)
  cli.py              # MODIFY: service 호출하는 얇은 래퍼
  gui/
    __init__.py
    app.py            # main(): QApplication + MainWindow, --smoke MS
    main_window.py    # 폴더/설정/진행률/로그/하단 버튼, 워커 연결, QSettings
    workers.py        # AnalysisWorker, ApplyWorker (QObject + QThread)
    review_widget.py  # 인물 목록 + 영상 목록(썸네일), 이동/합치기/이름변경/드래그
    thumbs.py         # crops bytes → QPixmap/QIcon 합성
packaging/
  gui_entry.py        # NEW
  facesort.spec       # NEW: GUI EXE(windowed) + CLI EXE(console), 한 COLLECT
  build.ps1           # MODIFY: spec 사용
tests/
  test_service.py test_review.py test_gui.py (pytest-qt, offscreen)
```

---

### Task G1: 서비스 레이어 분리

**Files:** Create `src/facesort/service.py`, `tests/test_service.py`. Modify `cli.py`, `planio.py`, `faces.py`, `tests/test_cli.py`, `tests/test_report.py`(plan 형식 변화 시).

`service.py` 공개 API (UI 비의존, print/typer 금지 — 출력은 콜백으로만):

```python
STATE = ".facesort"

class Cancelled(Exception): ...
class NoVideos(Exception): ...

@dataclass
class RunSummary:
    n_videos: int
    n_people: int
    n_unsure: int
    n_noface: int
    plan_path: Path
    report_path: Path

@dataclass
class ApplyResult:
    moved: int
    errors: list[str]
    failed: int          # videos left in plan.json for retry
    @property
    def ok(self) -> bool: return not self.errors and not self.failed

def make_analyzer(cfg: Config, cpu: bool, log: Callable[[str], None] = lambda m: None): ...
def run_analysis(input_root: Path, output_root: Path, cfg: Config, *, cpu: bool = False,
                 log=lambda m: None, progress: Callable[[int, int, str], None] | None = None,
                 cancel: threading.Event | None = None,
                 analyzer_factory: Callable[[], Analyzer] | None = None) -> RunSummary
def apply_plan(output_root: Path, log=lambda m: None) -> ApplyResult
def undo_last(output_root: Path) -> tuple[int, list[str]] | None      # None = nothing to undo
def rename_person(output_root: Path, old: str, new: str) -> None      # ValueError(msg) on invalid/exists
def plan_path(output_root: Path) -> Path
def load_plan(output_root: Path) -> dict | None
def save_plan(output_root: Path, data: dict) -> None
def known_people(output_root: Path) -> set[str]   # gallery names ∪ existing person folders (no "." / "_" prefixed)
```

- [ ] `run_analysis`: 현 `cli.run_cmd` 본문 이동. `analyzer_factory` 없으면 `lambda: make_analyzer(cfg, cpu, log)`를 `_LazyAnalyzer`로 감쌈. `progress(i, n, video_name)` 호출, 매 영상 후 `cancel.is_set()`이면 `Cancelled` raise (cache는 finally로 close). 영상 없으면 `NoVideos`. 끝에 log로 요약 한 줄.
- [ ] `apply_plan`: 현 `cli._apply` 본문 이동, 결과를 `ApplyResult`로 반환 (plan 없음 → `FileNotFoundError`, 이름 오류 → `ValueError`). `_stamp`, `_fresh_stamp`도 service로 이동.
- [ ] `rename_person`, `undo_last`: 현 CLI 로직 이동, 메시지는 예외/반환값으로.
- [ ] `planio.write_plan`: 각 video 항목에 `"crops": [base64.b64encode(c).decode() for c in a.crops]` 추가. `mover.groups_from_plan`은 추가 필드 무시(확인).
- [ ] `faces.OnnxFaceAnalyzer.__init__`에 `log: Callable[[str], None] = print` 인자 추가 → `ensure_models(model_dir, progress=log)`.
- [ ] `cli.py`: service 호출 + typer 출력/종료코드만 담당. 기존 CLI 동작·메시지·종료코드 유지. `cli.make_analyzer`는 테스트가 monkeypatch하므로 유지(내부에서 `service.make_analyzer` 호출, providers 출력)하고 run에서 `analyzer_factory=lambda: make_analyzer(cfg, cpu)`로 전달.
- [ ] `tests/test_cli.py`: `_stamp` 관련 테스트는 `service`로 경로 수정. 나머지 그대로 통과해야 함.
- [ ] `tests/test_service.py`: ColorAnalyzer(test_cli와 동일 방식)로 (a) run_analysis 요약 수치, plan.json에 crops 존재 (b) cancel 이벤트 set 시 `Cancelled` (c) progress 호출 횟수 == 영상 수 (d) apply_plan ok / 실패 시 failed>0 (e) rename_person 잘못된 이름 ValueError (f) known_people.
- [ ] Commit `refactor: extract service layer shared by cli and gui` + push.

---

### Task G2: ReviewModel (Qt 비의존)

**Files:** Create `src/facesort/review.py`, `tests/test_review.py`.

```python
SPECIAL = (UNSURE, NOFACE)   # from pipeline

@dataclass
class Entry:
    video: Path
    sheet: Path | None
    person: str
    others: list[str]
    crops: list[bytes]

@dataclass(frozen=True)
class PersonRow:
    name: str
    count: int
    special: bool     # _unsure / _noface
    known: bool       # already exists in output (folder or gallery)

class ReviewModel:
    def __init__(self, plan: dict, known: set[str] = frozenset()): ...
    entries: list[Entry]
    output_root: Path               # from plan["output_root"]
    dirty: bool
    def persons(self) -> list[PersonRow]      # regular names natural-sorted (Person_0002 < Person_0010), then _unsure, _noface; only names with ≥1 video
    def videos_of(self, name: str) -> list[int]
    def move(self, idxs: Iterable[int], person: str) -> None     # validate_person_name unless special; ValueError
    def merge(self, src: str, dst: str) -> None                  # src != dst, src not special
    def rename(self, old: str, new: str) -> None                 # new must not be an existing person in model; updates others ("old" and "old?")
    def next_person_name(self) -> str                            # Person_NNNN above max of model names ∪ known (case-insensitive)
    def counts(self) -> dict[str, int]                           # {"people": n, "unsure": n, "noface": n, "videos": n}
    def to_plan(self) -> dict                                    # original plan dict with updated person/others; crops re-encoded base64
```

- [ ] 구현 + 테스트: 로드(crops base64 디코드, crops 없는 구버전 plan도 허용), persons 정렬/카운트, move/merge/rename/검증 오류, others 갱신, next_person_name(known 반영, 대소문자 무시), to_plan 왕복(load→to_plan→load 동일).
- [ ] Commit `feat: review model for in-app plan editing` + push.

---

### Task G3: GUI 셸 + 분석 실행

**Files:** Create `src/facesort/gui/{__init__,app,main_window,workers,thumbs}.py`, `tests/test_gui.py`. Modify `pyproject.toml` (deps `PySide6-Essentials>=6.7`, dev `pytest-qt>=4.4`; `[project.gui-scripts] facesort-gui = "facesort.gui.app:main"`), then `pip install -e ".[dev]"`.

UI 문자열은 한국어. 레이아웃 (QMainWindow, 최소 1100×720):

```
┌ 입력 폴더 [..........................] [찾아보기]   출력 폴더 [.................] [찾아보기] ┐
│ [▶ 분석 시작] [■ 취소]   ▸ 고급 설정 (접힘: 병합 임계값 0.50, 영상 내 임계값 0.35,          │
│                              영상당 프레임 40, 인덱스 시트 사용 ☑, CPU 강제 ☐)            │
│ [████████░░░░] 23/120  clip_023.mp4                                                       │
├──────────────────────────── ReviewWidget (G4) ────────────────────────────────────────────┤
│                                                                                           │
├───────────────────────────────────────────────────────────────────────────────────────────┤
│ 요약: 영상 120 · 인물 14 · 미확정 3 · 얼굴 없음 5   [리포트 열기] [출력 폴더 열기] [↶ 되돌리기] [이동 실행] │
└ ▸ 로그 (QDockWidget, QPlainTextEdit, 기본 접힘)                                              ┘
```

- [ ] `workers.py`: `AnalysisWorker(QObject)` — signals `progress(int, int, str)`, `log(str)`, `finished(object)`(RunSummary), `failed(str)`, `cancelled()`; `run()`이 `service.run_analysis`를 cancel Event와 함께 호출. `ApplyWorker` — `finished(object)`(ApplyResult), `failed(str)`. 헬퍼 `start_worker(parent, worker) -> QThread` (moveToThread, started→run, 종료 시 deleteLater). 분석기(OnnxFaceAnalyzer)는 워커 수명 동안 참조 유지(DirectML 세션 조기 해제 시 크래시 사례 있음).
- [ ] `main_window.py`: 폴더 선택(QFileDialog.getExistingDirectory), 입력=출력/출력이 입력 안에 있어도 허용(scan이 제외). 분석 중 입력 위젯·하단 버튼 비활성, 취소 활성. 분석 완료 → `service.load_plan` → ReviewWidget에 `ReviewModel(plan, service.known_people(out))` 설정, 요약 갱신. 출력 폴더 선택 시 기존 plan.json 있으면 "이전 분석 결과를 불러올까요?" 질문 후 로드. QSettings("FaceSort","FaceSort")로 경로·옵션·창 위치 저장/복원. 첫 분석 시 모델 다운로드 log가 상태줄에도 보이게.
- [ ] `thumbs.py`: `pixmap_from_jpeg(b) -> QPixmap`, `strip_pixmap(crops, size=56, max_n=3) -> QPixmap`(가로로 이어붙임, 빈 경우 회색 플레이스홀더).
- [ ] `app.py`: `main(argv=None)`: QApplication, MainWindow.show(). `--smoke MS` 인자면 MS 후 종료하고 exit 0 (빌드 검증용). 처리되지 않은 예외는 QMessageBox로 표시(sys.excepthook).
- [ ] 이 태스크에서 ReviewWidget은 G4가 채울 최소 placeholder(`set_model(model)`, `model_changed` signal 시그니처만)로 둔다.
- [ ] `tests/test_gui.py` (pytest-qt, `QT_QPA_PLATFORM=offscreen` 설정): MainWindow 생성, 분석 버튼 활성 조건(폴더 미선택 시 비활성).
- [ ] Commit `feat: gui shell with background analysis` + push.

---

### Task G4: 검토 위젯 (앱 내 편집)

**Files:** Modify `src/facesort/gui/review_widget.py`, `tests/test_gui.py`.

```
┌ 인물 (QListWidget, 아이콘=첫 크롭 56px) ┐┌ Person_0003  (영상 5 · 기존)   [이름 변경] [다른 인물과 합치기 ▾] ┐
│ ▣ Person_0001 (12)                    ││ ┌──────────┬──────────────────────┬───────────────────────────┐ │
│ ▣ Person_0002 (7)  ← 드롭 대상          ││ │ ▣▣▣ 크롭  │ clip_011.mp4          │ D:\in\sub · 함께: Person_7? │ │
│ ▣ 홍길동 (3)                          ││ │ ...      │                      │                           │ │
│ ─────────                             ││ └──────────┴──────────────────────┴───────────────────────────┘ │
│ ? 미확정 (3)                          ││ 선택 영상: [인물로 이동 ▾] [영상 열기] [폴더에서 보기]           │
│ ∅ 얼굴 없음 (5)                        │└─────────────────────────────────────────────────────────────────┘
└───────────────────────────────────────┘
```

- [ ] 인물 목록: `ReviewModel.persons()` 표시, 특수 항목은 구분선 아래 한글 라벨(미확정/얼굴 없음), `known`이면 "기존" 표시. 선택 시 오른쪽 갱신.
- [ ] 영상 목록(QTableWidget 또는 QListView+delegate): 크롭 스트립 아이콘, 파일명, 상위 폴더, 함께 등장 인물. 다중 선택. 더블클릭 → `os.startfile(video)`. "폴더에서 보기" → `explorer /select,<path>`.
- [ ] "인물로 이동 ▾" 메뉴/우클릭 메뉴: 기존 인물들, "새 인물…"(QInputDialog, 기본값 `next_person_name()`), 미확정, 얼굴 없음. 영상 행을 왼쪽 인물 항목으로 **드래그앤드롭** 이동 (사용자 정의 MIME, 인덱스 목록).
- [ ] "이름 변경": QInputDialog. 대상이 `known`(이미 출력 폴더/갤러리에 존재)이면 "기존 폴더와 갤러리 이름도 변경합니다" 확인 후 `service.rename_person` 실행 뒤 `model.rename`. 아니면 `model.rename`만. 오류는 QMessageBox.
- [ ] "다른 인물과 합치기 ▾": 대상 선택 → `model.merge`.
- [ ] 모든 변경 후 `model_changed` emit → MainWindow가 `service.save_plan(out, model.to_plan())` 저장 + 요약 갱신. 선택/스크롤 위치 최대한 유지.
- [ ] 테스트(pytest-qt): 모델 주입 → 인물 행 수, 영상 이동 API 호출 후 행 수 갱신, `model_changed` 발생.
- [ ] Commit `feat: in-app review editing` + push.

---

### Task G5: 이동 실행 / 되돌리기 / 마무리

**Files:** Modify `main_window.py`, `tests/test_gui.py`.

- [ ] "이동 실행": 확인 대화상자(영상 N개 → 인물 폴더 M개, 미확정 X, 얼굴 없음 Y; "미확정/얼굴 없음 영상도 해당 폴더로 이동됩니다") → ApplyWorker. 결과: ok면 정보창 + 검토 영역 비움(plan 보관됨). 실패분 있으면 오류 목록 표시 + 남은 plan 다시 로드.
- [ ] "되돌리기": 확인 → `service.undo_last` → 결과 표시(None이면 "되돌릴 작업이 없습니다").
- [ ] "리포트 열기"(facesort_report.html 존재 시), "출력 폴더 열기" → `os.startfile`.
- [ ] 버튼 활성 규칙: 이동 실행 = 로드된 plan 있음 & 작업 중 아님; 되돌리기 = `latest_log` 존재.
- [ ] 창 닫기 시 분석 중이면 취소 확인.
- [ ] 테스트: 버튼 활성 규칙 (plan 유무).
- [ ] Commit `feat: apply and undo from gui` + push.

---

### Task G6: 패키징 (GUI + CLI 두 exe) + README

**Files:** Create `packaging/gui_entry.py`, `packaging/facesort.spec`. Modify `packaging/build.ps1`, `README.md`, `.gitignore`(`*.spec` 무시 규칙이 packaging/facesort.spec을 막지 않게 `!packaging/facesort.spec`).

- [ ] `facesort.spec`: Analysis 2개(gui_entry, entry; pathex=src; onnxruntime/av collect_all, sklearn submodules) → EXE `FaceSort`(console=False) + EXE `facesort-cli`(console=True) → COLLECT 하나 `dist/FaceSort/`. 불필요 Qt 모듈 제외(excludes: QtWebEngine*, Qt3D*, QtMultimedia 등 미사용분).
- [ ] `build.ps1`: `python -m PyInstaller --noconfirm --clean packaging/facesort.spec --distpath dist --workpath build`.
- [ ] 빌드 확인: `dist/FaceSort/FaceSort.exe --smoke 1500` 종료코드 0, `dist/FaceSort/facesort-cli.exe --help`, 기존 실얼굴 E2E(`%TEMP%\facesort_e2e\in`)를 `facesort-cli.exe`로 run/apply/undo 재확인. 용량 보고.
- [ ] README: GUI 사용법(스크린 흐름 설명) 맨 앞, CLI는 뒤로.
- [ ] Commit `build: gui and cli executables` + push.
