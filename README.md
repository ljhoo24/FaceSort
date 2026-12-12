# FaceSort

동영상을 등장 인물별 폴더로 분류합니다. 같은 이름의 인덱스 시트 이미지(`영상.jpg` 또는 `영상.mp4.jpg`)도 함께 이동합니다.

## 설치

빌드본(`dist\FaceSort\FaceSort.exe`)을 쓰면 Python 설치가 필요 없습니다. 개발 환경:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

GPU 추론은 DirectML(DX12 GPU)로 동작하며 CUDA 설치가 필요 없습니다. GPU가 없으면 CPU로 동작합니다(`--cpu`로 강제).
첫 실행 시 InsightFace `buffalo_l` 모델(~280MB)을 `%USERPROFILE%\.facesort\models\buffalo_l`에 받습니다(`FACESORT_MODEL_DIR` 환경변수로 위치 변경, 오프라인 PC는 `det_10g.onnx`, `w600k_r50.onnx`를 그 폴더에 직접 복사).
**모델 라이선스: 비상업 연구용.**

## GUI 사용 (FaceSort.exe)

`dist\FaceSort\FaceSort.exe`를 실행합니다(개발 환경: `.venv\Scripts\facesort-gui`).

1. **폴더 선택**: 입력 폴더(분류할 영상이 있는 폴더)와 출력 폴더(인물별 폴더가 만들어질 곳, 입력 폴더와 달라야 함)를 둘 다 고릅니다. 필요하면 `고급 설정`에서 임계값을 조정합니다.
2. **분석**: `분석 시작`을 누르면 진행률이 표시됩니다(`취소` 가능). 결과는 인물별로 나타납니다.
3. **검토**: 다음 작업을 할 수 있습니다.
   - 이동: 영상을 다른 인물 폴더로 옮김(`_unsure`, `_noface` 포함)
   - 합치기: 같은 사람인 두 인물 폴더를 하나로 합침
   - 이름 변경: `Person_0003` 같은 폴더 이름을 실제 이름으로 변경
   - 드래그: 영상을 다른 인물로 끌어다 놓아 이동
4. **이동 실행**: 검토가 끝나면 실행하여 실제 파일을 인물별 폴더로 옮깁니다(인덱스 시트 이미지 포함).
5. **되돌리기**: 마지막 이동을 취소하고 원래 위치로 복원합니다.

앱을 다시 열면 이전 분석 결과(plan)를 이어서 불러올지 묻습니다.

**폴더 단위 분류**: 입력 폴더 바로 아래의 각 폴더는 가중 투표로 한 인물을 판정하여 `출력/<인물>/<폴더명>/`으로 폴더째 이동합니다. 목록에는 폴더 단위가 신뢰도 열과 함께 표시되며, 신뢰도 60% 미만은 호박색 행으로 강조되니 우선 검토하세요. 루트에 직접 있는 영상은 기존처럼 개별 분류하며, 인덱스 시트(`clip_s.jpg` 같은 접미사형 이름 포함)도 함께 이동합니다. 폴더 단위를 끄려면 체크박스 `루트 아래 폴더를 한 인물로 보고 폴더째 이동`을 해제하세요(영상을 모두 개별 분류). 출력 폴더는 입력 폴더 바로 아래 폴더들 안에 둘 수 없습니다.

## CLI 사용

`facesort` = `dist\FaceSort\facesort-cli.exe` (개발 환경에서는 `.venv\Scripts\facesort`).

```bash
facesort run  D:/videos  D:/sorted        # dry-run: 리포트 + plan 생성
# D:/sorted/facesort_report.html 확인
# 잘못된 분류는 D:/sorted/.facesort/plan.json 의 "person" 값을 수정(폴더 이름 하나만, 경로 불가)
facesort apply D:/sorted                   # 이동
facesort undo  D:/sorted                   # 마지막 apply 되돌리기
facesort rename D:/sorted Person_0003 홍길동  # 폴더/갤러리 이름 변경
```

- 폴더 단위: 입력 루트 바로 아래 폴더는 가중 투표로 한 인물로 판정해 `출력/<인물>/<폴더명>/`으로 폴더째 이동합니다(신뢰도 60% 미만은 리포트에서 강조). 루트의 영상은 개별 분류하며 인덱스 시트(`clip_s.jpg` 같은 접미사형 포함)도 함께 이동합니다. `--per-video`를 주면 폴더 단위를 끄고 모든 영상을 개별 분류합니다. 출력 폴더는 입력의 최상위 폴더 안에 둘 수 없습니다.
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
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

`packaging\facesort.spec`이 GUI(`FaceSort.exe`, 콘솔 없음)와 CLI(`facesort-cli.exe`)를 한 폴더로 묶습니다.
산출물: `dist\FaceSort\` 폴더 전체(폴더째 복사해 사용). CLI 실행: `dist\FaceSort\facesort-cli.exe run <입력> <출력>`.
빌드 점검: `FaceSort.exe --smoke 1500`(1.5초 후 자동 종료, 종료코드 0).
