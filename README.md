# FaceSort

동영상을 등장 인물별 폴더로 분류합니다. 같은 이름의 인덱스 시트 이미지(`영상.jpg` 또는 `영상.mp4.jpg`)도 함께 이동합니다.

## 설치

빌드본(`dist\facesort\facesort.exe`)을 쓰면 Python 설치가 필요 없습니다. 개발 환경:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

GPU 추론은 DirectML(DX12 GPU)로 동작하며 CUDA 설치가 필요 없습니다. GPU가 없으면 CPU로 동작합니다(`--cpu`로 강제).
첫 실행 시 InsightFace `buffalo_l` 모델(~280MB)을 `%USERPROFILE%\.facesort\models\buffalo_l`에 받습니다(`FACESORT_MODEL_DIR` 환경변수로 위치 변경, 오프라인 PC는 `det_10g.onnx`, `w600k_r50.onnx`를 그 폴더에 직접 복사).
**모델 라이선스: 비상업 연구용.**

## 사용

`facesort` = `dist\facesort\facesort.exe` (개발 환경에서는 `.venv\Scripts\facesort`).

```bash
facesort run  D:/videos  D:/sorted        # dry-run: 리포트 + plan 생성
# D:/sorted/facesort_report.html 확인
# 잘못된 분류는 D:/sorted/.facesort/plan.json 의 "person" 값을 수정(폴더 이름 하나만, 경로 불가)
facesort apply D:/sorted                   # 이동
facesort undo  D:/sorted                   # 마지막 apply 되돌리기
facesort rename D:/sorted Person_0003 홍길동  # 폴더/갤러리 이름 변경
```

- `_unsure/`: 다른 인물과 애매하게 닮아 자동 판단하지 않은 영상
- `_noface/`: 쓸 만한 얼굴이 없는 영상
- 한 영상에 여러 명이 나오면 얼굴이 가장 많이 잡힌 인물 폴더로 이동하고, 나머지 인물은 리포트에 `+ 이름`으로 표시됩니다(확신이 낮은 인물은 `이름?`).
- 얼굴 품질 필터: 고개 좌우 회전(yaw) 60° 초과(5점 랜드마크 추정) 등은 제외됩니다.
- 재실행 시 이미 분류된 인물은 같은 폴더명으로 매칭됩니다(`.facesort/gallery.npz`).
- 얼굴 분석 결과는 `.facesort/cache.sqlite`에 캐시되어, 임계값만 바꾼 재실행은 빠릅니다.

## 임계값 튜닝

| 증상 | 조치 |
|---|---|
| 다른 사람이 한 폴더에 섞임 | `--merge-sim` 올림 (0.55, 0.60) |
| 같은 사람이 여러 폴더로 쪼개짐 | `--merge-sim` 내림 (0.45) |
| 한 영상 속 동일인이 여러 track으로 쪼개짐 | `--within-sim` 내림 (0.30) |
| 얼굴 놓침 많음 | `--frames 80` |

## 실데이터 튜닝 절차

1. 대표 영상 30~50개(인물 5~10명, 정답을 아는 세트)를 별도 폴더에 복사.
2. `facesort run <샘플> <임시출력>` 후 리포트에서 오분류 수 확인.
3. `--merge-sim` 0.40/0.45/0.50/0.55/0.60으로 재실행(캐시 덕분에 수 초) 후 섞임·쪼개짐이 최소인 값 선택.
4. 정한 값을 `Config` 기본값에 반영.

## 빌드 (실행 파일)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
powershell -ExecutionPolicy Bypass -File packaginguild.ps1
```

`packagingacesort.spec`이 GUI(`FaceSort.exe`, 콘솔 없음)와 CLI(`facesort-cli.exe`)를 한 폴더로 묶습니다.
산출물: `dist\FaceSort\` 폴더 전체(폴더째 복사해 사용). CLI 실행: `dist\FaceSortacesort-cli.exe run <입력> <출력>`.
빌드 점검: `FaceSort.exe --smoke 1500`(1.5초 후 자동 종료, 종료코드 0).
