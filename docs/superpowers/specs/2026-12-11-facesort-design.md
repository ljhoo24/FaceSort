# FaceSort 설계 문서

- 작성일: 2026-12-11
- 상태: 초안 (기본값 가정 포함 — §2 참고)

## 1. 목적

입력 폴더의 동영상들을 **등장 인물 기준**으로 분류해, 같은 인물이 나오는 동영상(및 같은 이름의 인덱스 시트 이미지)을 사용자 지정 출력 루트 아래 같은 폴더로 이동한다. 인물 구분 정확도가 최우선 요구사항이다.

## 2. 확정/가정 사항

| 항목 | 결정 | 근거/비고 |
|---|---|---|
| 언어 | Python 3.11 (venv) | 시스템 Python 3.14는 일부 의존성 휠 없음 |
| 얼굴 모델 | InsightFace `buffalo_l` ONNX (SCRFD 검출 + ArcFace R50 임베딩), 자체 경량 엔진으로 구동. yaw는 5점 랜드마크 기하 추정 | insightface 패키지는 C 확장 빌드(MSVC) 필요 → 미사용. **사전학습 모델은 비상업 연구용 라이선스** |
| 추론 | onnxruntime-directml (DX12 GPU, RTX 3080), `--cpu` 대체 | CUDA/cuDNN 설치 불필요, 빌드본 용량 작음 |
| 동영상 디코딩 | PyAV (ffmpeg 내장) | 시스템 ffmpeg 불필요, 한글 경로 안전 |
| 인덱스 시트 매칭 | 같은 폴더, `영상명.jpg` 또는 `영상명.mp4.jpg` (대소문자 무시) | |
| 다인물 영상 (가정) | **주인공(얼굴 수 최다 인물) 폴더로 이동**, 나머지 인물은 plan/리포트에 기록 | 변경 요청 시 하드링크 옵션 추가 |
| 이동 방식 (가정) | 기본 dry-run → 리포트 검토 → `apply`로 이동. 이동 로그로 `undo` 가능 | |
| 배포 | PyInstaller onedir 빌드 (`dist/facesort/facesort.exe`), 모델은 첫 실행 시 다운로드 | 설치본은 범위 외 |
| 폴더명 | `Person_0001`… 자동, `rename` 명령으로 실명 지정 | 갤러리에 반영돼 재실행 시 유지 |

## 3. 파이프라인

```
scan → extract(frames + sheet tiles) → detect/align/embed → quality filter
     → within-video clustering → tracks → cross-video constrained merge
     → gallery naming → unsure 판정 → plan.json + report.html → apply / undo
```

1. **scan**: 입력 루트 재귀 탐색. 출력 루트가 입력 안에 있으면 제외.
2. **extract**: 영상 길이의 5%~95% 구간에서 균등 40지점 seek → 키프레임 디코드(중복 pts 제거). 시트는 1024px 타일(25% 겹침)로 분할해 작은 썸네일 얼굴도 검출.
3. **embed**: 얼굴마다 512-d L2 정규화 임베딩, 검출 점수, 얼굴 크기, yaw, 블러(정렬 크롭 Laplacian 분산), 112px 크롭 JPEG 저장.
4. **quality filter**: det ≥ 0.70, 크기 ≥ 64px(시트 40px), |yaw| ≤ 60° (5점 랜드마크 추정치), blur ≥ 30. 캐시는 필터 전 원본을 저장하므로 임계값 변경 시 재추론 불필요.
5. **영상 내 클러스터링**: 코사인 average-linkage 응집 클러스터링 (sim ≥ 0.35). 얼굴 3개 미만 클러스터 제거(단 전부 제거되면 최대 클러스터 유지) → **track** = (영상, 인물) 단위, 임베딩 합 벡터 보유.
6. **영상 간 병합**: track 간 centroid-linkage 응집 병합 (sim ≥ 0.50). **cannot-link**: 같은 영상의 track이 섞인 클러스터끼리는 병합 금지 → 닮은 두 사람이 한 영상에 함께 나오면 분리 유지, 체인 병합 억제.
7. **갤러리 명명**: 출력 루트 `.facesort/gallery.npz`(이름 → 임베딩 합)와 1:1 탐욕 매칭(sim ≥ 0.50) → 기존 폴더명 재사용. 미매칭은 영상 수 내림차순으로 새 `Person_NNNN`.
8. **unsure**: 영상 1개짜리 신규 클러스터인데 다른 클러스터/갤러리와 유사도 ≥ 0.40 (병합 임계 미만 회색지대) → `_unsure/`로 보내 수동 판단.
9. **얼굴 없음**: `_noface/`.
10. **출력**: `.facesort/plan.json`(사람이 편집 가능: `person` 필드 수정으로 수동 병합/분리), `facesort_report.html`(인물별 얼굴 크롭 + 영상 목록).
11. **apply**: 영상+시트를 함께 이동, 이름 충돌 시 `name (1).ext` 를 두 파일 동일하게 적용. 각 이동을 즉시 jsonl 로그에 기록. 완료 후 pending 갤러리를 갤러리에 병합.
12. **undo**: 최신 로그를 역순 복원, 빈 폴더 삭제.

## 4. 저장소

`<출력 루트>/.facesort/`
- `cache.sqlite` — 키: `파일명|크기|mtime_ns` (이동해도 유지) + 추출 설정 해시.
- `gallery.npz`, `pending.npz`
- `plan.json`, `plan-applied-*.json`
- `moves-*.jsonl`, `*.undone.jsonl`

## 5. CLI

```
facesort run INPUT OUTPUT [--apply] [--merge-sim 0.5] [--within-sim 0.35] [--frames 40] [--no-sheet] [--cpu]
facesort apply OUTPUT
facesort undo OUTPUT
facesort rename OUTPUT OLD NEW
```

## 6. 정확도 전략 요약

- 단일 얼굴 매칭 금지: 영상 내 다수 얼굴 평균(track) 단위로 비교 → 노이즈 감소.
- 품질 필터로 작은/흐린/옆얼굴 제거.
- cannot-link 제약 + centroid-linkage로 체인 병합 억제.
- 회색지대는 자동 결정하지 않고 `_unsure`.
- dry-run 리포트 검토 후 이동.
- 임계값은 실데이터 리포트 보며 `--merge-sim` 조정 (구현 계획 마지막 태스크의 튜닝 체크리스트).

## 7. 범위 외 (v1)

- 정답쌍 기반 ROC 자동 보정 도구
- 다인물 영상 하드링크/복사 모드
- GUI, 리포트 내 드래그 병합
- 대규모(트랙 수만 개) 최적화 — v1 병합은 O(n²·d), 트랙 ~3천 개까지 실용적

## 8. GUI (2026-12-11 추가 요구사항)

- **툴킷:** PySide6 (Qt) 데스크톱 앱. 빌드본에 `FaceSort.exe`(GUI, 콘솔 창 없음)와 `facesort-cli.exe`(기존 CLI)를 함께 넣고 같은 엔진을 공유한다.
- **흐름:** 입력/출력 폴더 선택 → 분석(백그라운드, 진행률·취소) → 앱 안에서 검토·수정 → 이동 실행 → 필요 시 되돌리기.
- **앱 내 검토:** 왼쪽 인물 목록(대표 얼굴, 영상 수, 미확정/얼굴 없음 구분), 오른쪽 선택 인물의 영상 목록(얼굴 크롭 썸네일, 경로, 함께 등장 인물). 영상 다른 인물로 이동(메뉴·드래그앤드롭), 새 인물 만들기, 인물 합치기, 이름 변경(이미 존재하는 인물이면 폴더·갤러리도 변경), 영상 열기. plan.json을 직접 편집할 필요가 없다.
- **저장:** 검토 변경은 즉시 plan.json에 저장. plan.json 항목에 얼굴 크롭(base64)을 넣어 앱 재시작 후에도 검토를 이어갈 수 있다.
- **구조:** UI 비의존 `service.py`(run/apply/undo/rename)와 `review.py`(편집 모델)를 CLI·GUI가 공유. 장시간 작업은 QThread 워커.
- 구현 계획: `docs/superpowers/plans/2026-12-11-facesort-gui.md`

## 9. 폴더 단위 분류

- 입력 루트 바로 아래 폴더는 하나의 단위로 보고, 폴더 내 영상들의 얼굴 투표를 가중 합산해 한 인물을 판정한다. 폴더째 `출력/<인물>/<폴더명>/`으로 이동한다(교차 드라이브 이동은 복사 후 검증하여 데이터 손실 없이 처리).
- 단위의 신뢰도(득표 비율)가 60% 미만이면 GUI에서 호박색 행으로 표시하여 검토를 유도한다. 투표가 없으면 임의 인물을 만들지 않는다.
- 루트에 직접 있는 영상은 기존처럼 개별 분류하며, 인덱스 시트는 `영상.jpg`, `영상.mp4.jpg`, 접미사형 `영상_s.jpg`까지 짝지어 함께 이동한다.
- 끄기: GUI 체크박스 `루트 아래 폴더를 한 인물로 보고 폴더째 이동`, CLI `--per-video`.
- 제약: 출력 폴더는 입력의 최상위 폴더 안에 둘 수 없다.
- 구현 계획: `docs/superpowers/plans/2026-12-12-facesort-folder-units.md`
