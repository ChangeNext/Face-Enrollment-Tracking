# Face Recognition PoC — 고정 ID(target_id) 추적 검증

사람 얼굴 인식 시스템의 **Production 버전이 아니라**, 다음 한 가지 질문에 답하기 위한 PoC 입니다.

> **등록된 사람이 화면을 나갔다가 다시 들어와 ByteTrack 의 `track_id` 가 바뀌더라도,
> 얼굴 Recognition 을 통해 동일한 사용자의 `target_id` 를 다시 복구할 수 있는가?**

```
Frame 100  유재석 등장   track_id = 7   → Recognition → person_001 → Fixed ID = 1
Frame 500  화면 이탈     track 7 expired
Frame 900  재등장       track_id = 21  → Recognition → person_001 → Fixed ID = 1   ← 이게 핵심
```

`track_id` 는 바뀌어도 `target_id` 는 1로 유지되어야 합니다.

> 이 PoC 에는 **로봇 제어 기능이 없습니다.** 구현하지 않습니다.

---

## 목차

1. [설치](#1-설치)
2. [모델 파일](#2-모델-파일)
3. [실행](#3-실행)
4. [Enrollment (인물 등록) 방법](#4-enrollment-인물-등록-방법)
5. [Tracking 테스트 방법](#5-tracking-테스트-방법)
6. [track_id / person_id / target_id 의 차이](#6-track_id--person_id--target_id-의-차이)
7. [Fixed ID 의 의미](#7-fixed-id-의-의미)
8. [Threshold 튜닝 방법](#8-threshold-튜닝-방법)
9. [CUDA / CPU 확인 방법](#9-cuda--cpu-확인-방법)
10. [테스트](#10-테스트)
11. [아키텍처](#11-아키텍처)
12. [알려진 한계](#12-알려진-한계)

---

## 1. 설치

Python 3.11 + conda 를 권장합니다.

```bash
conda create -n vision_poc python=3.11 -y
conda activate vision_poc
pip install -r requirements.txt
```

### GPU 를 쓰려면 (권장)

`requirements.txt` 는 CPU 용 PyTorch 를 가져올 수 있습니다. NVIDIA GPU 가 있다면 CUDA 빌드로 교체하세요.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --upgrade --force-reinstall
```

> **버전 주의 (중요)**
> `onnxruntime-gpu` 의 CUDA major 버전이 `torch` 의 CUDA major 버전과 **같아야** 합니다.
>
> | torch | onnxruntime-gpu |
> |---|---|
> | cu12x (`2.x+cu128` 등) | **1.22.x** (CUDA 12 + cuDNN 9) |
> | cu13x | 1.23 이상 |
>
> 맞지 않으면 CUDA provider 생성이 **조용히 실패하고 CPU 로 fallback** 됩니다.
> 동작은 하지만 encoder 가 12배 정도 느려집니다 (RTX 4090 기준 2.5ms → 31ms).
> 실제 사용 중인 provider 는 시작 시 로그에 찍히므로 반드시 확인하세요.

Windows 에서 onnxruntime 이 CUDA DLL 을 못 찾는 문제는 코드가 자동으로 처리합니다
(`torch/lib` 과 `nvidia/*/bin` 을 DLL 검색 경로에 등록 — [app/vision/face_encoder.py](app/vision/face_encoder.py) 참고).

---

## 2. 모델 파일

모델 파일은 `models/` 에 있어야 합니다.

| 파일 | 용도 | 크기 |
|---|---|---|
| `models/yolo26n-face.pt` | 얼굴 검출 원본 weight (export 소스) | ~5.9 MB |
| **`models/yolo26n-face_480.onnx`** | **실제 사용하는 검출기 (ONNX, 약 2배 빠름)** | ~10.2 MB |
| `models/w600k_r50.onnx` | ArcFace R50 @ WebFace600K, 512-D embedding | ~174 MB |
| `models/face_detection_yunet_2026may.onnx` | YuNet — landmark fallback | ~0.2 MB |

### 자동 다운로드 + ONNX export

```bash
python scripts/download_models.py     # .pt / ArcFace / YuNet 다운로드
python scripts/export_onnx.py         # yolo26n-face.pt -> yolo26n-face_480.onnx
```

`config.yaml` 은 기본적으로 ONNX 검출기를 사용합니다. 원본 `.pt` 를 쓰려면
`models.face_detector` 를 `models/yolo26n-face.pt` 로 바꾸면 됩니다(약 2배 느려짐).

> **export 모델은 입력 크기가 고정입니다.**
> `detection.imgsz` 와 export 시 `--imgsz` 가 반드시 같아야 합니다.
> 다르면 시작 시 경고가 출력됩니다. 크기를 바꾸려면 재export 하세요.
> ```bash
> python scripts/export_onnx.py --imgsz 640
> ```

- `w600k_r50.onnx` : InsightFace `buffalo_l` 패키지에서 추출
- `face_detection_yunet_2026may.onnx` : OpenCV Zoo (Git LFS)
- `yolo26n-face.pt` : `akanametov/yolo-face` 릴리스

특정 항목만 받으려면 `--only yolo` / `--only arcface` / `--only yunet`.

### 모델이 없으면

**임의의 다른 모델로 대체하지 않습니다.** 어떤 파일이 왜 필요한지 명확한 에러를 냅니다.

```
[모델 파일 없음] YOLO26 Face Detector
  필요한 파일 : D:\workspace\vision_poc\models\yolo26n-face.pt
  config 설정 : models/yolo26n-face.pt
  다운로드 방법: ...
```

파일명이 다르면 `config/config.yaml` 의 `models.face_detector` 경로만 바꾸면 됩니다.
YOLOv8 / v11 / v12 / 26 계열 face weight 는 그대로 동작합니다.

### 점검

```bash
python main.py --check
```

```
  [O] YOLO26 Face detector       models/yolo26n-face.pt  (5.9 MB)
  [O] Face encoder (ArcFace)     models/w600k_r50.onnx  (174.4 MB)
  [O] YuNet landmark fallback    models/face_detection_yunet_2026may.onnx  (0.2 MB)

  ONNX Runtime 1.22.0
    available providers : ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
    -> CUDAExecutionProvider 사용 가능 (GPU)

  PyTorch 2.11.0+cu128
    CUDA available : True
    device         : NVIDIA GeForce RTX 4090
```

---

## 3. 실행

```bash
conda activate vision_poc
python main.py
```

옵션:

```bash
python main.py --config config/config.yaml   # 다른 설정 파일 사용
python main.py --check                       # 모델/런타임 점검만 하고 종료
```

화면은 3개입니다. (좌측 Navigation + QStackedWidget, Dark 테마 통일)

1. **인물 등록** — 영상에서 얼굴 embedding 을 추출해 Gallery DB 에 저장
2. **실시간 인식** — 영상/웹캠 추적 + 비동기 얼굴 인식
3. **등록 인물 관리** — 등록된 인물 조회 / 상세 / 삭제

---

## 4. Enrollment (인물 등록) 방법

### 영상 준비 — 인식률을 좌우하는 가장 중요한 부분

Gallery 에 들어가는 embedding 의 품질이 곧 인식 정확도입니다. threshold 를 아무리 튜닝해도
등록 영상이 나쁘면 한계가 있습니다.

**촬영 요령**

| 항목 | 권장 | 이유 |
|---|---|---|
| 길이 | 약 10초 | 5 FPS 샘플링 → 후보 약 50장 |
| 회전 | **왼쪽 → 정면 → 오른쪽, 한 번만 천천히** | 왕복하면 같은 각도가 중복되어 다양성이 줄어듦 |
| 각도 | 좌우 각각 **30~45도** | 너무 돌리면 눈/코 landmark 가 사라져 정렬이 깨짐 |
| 얼굴 크기 | 화면 높이의 **1/3 이상** | `enrollment.min_face_size: 80` 미만은 버려짐 |
| 조명 | 밝고 고르게 | 역광·그림자는 blur/밝기 게이트에서 탈락 |
| 인원 | **반드시 한 명만** | 2명 이상 프레임은 통째로 skip (Gallery 오염 방지) |
| 안경/머리카락 | 눈이 가리지 않게 | 눈 landmark 가 정렬 기준점 |

**흔한 실패와 원인**

| 증상 | 원인 | 해결 |
|---|---|---|
| 한 방향이 0개 | 그쪽으로 덜 돌림 | 회전 폭을 키워 재촬영 |
| 유효 얼굴이 매우 적음 | 흐리거나 어두움 | 조명 개선, 또는 `min_blur_var` 완화 |
| "얼굴 N개 검출 → 건너뜀" 다발 | 배경에 다른 사람 | 배경 정리 후 재촬영 |
| embedding 이 3~4개뿐 | 영상이 짧거나 정지 | 10초 이상, 천천히 움직이며 촬영 |

**등록 후 진단 확인**

등록이 끝나면 요약에 촬영 품질이 표시됩니다.

```
촬영 품질
  고개 회전 폭: 0.412 (좋음 — 고개를 충분히 돌렸습니다)
  3방향 균형: 양호
```

| 회전 폭 | 판정 |
|---|---|
| ≥ 0.30 | 좋음 |
| 0.18 ~ 0.30 | 보통 — 조금 더 크게 돌리면 좋음 |
| < 0.18 | **부족 — 재촬영 권장** |

### 절차

1. `인물 등록` 화면
2. `영상 파일` → **파일 선택**
3. `이름` 입력 (예: 유재석)
4. `고정 ID (target_id)` 입력 (예: 1) — **중복 불가**
5. **등록 시작**

진행 중 실시간으로 표시되는 값:

```
처리 프레임 / 전체 프레임
검출된 얼굴  |  유효 얼굴  |  선택된 embedding
LEFT  |  FRONTAL  |  RIGHT
진행률 ProgressBar
```

완료 시 Summary:

```
이름: 유재석
Target ID: 1
Person ID: person_001
Embedding: 15개

LEFT: 5
FRONTAL: 5
RIGHT: 5

Gallery 등록 완료
```

### 내부 파이프라인

```
영상
 → 5 FPS 로 frame sampling (원본 FPS 에서 간격 자동 계산: 30fps → 6프레임마다)
 → YOLO face detection
     · 얼굴 0개  → skip
     · 얼굴 2개+ → skip (다른 사람이 Gallery 에 섞이는 것을 막는다)
     · 얼굴 1개  → 진행
 → Quality gate (크기 / blur / 밝기 / detection confidence)
 → Landmark (YOLO keypoint, 없으면 YuNet fallback)
 → Alignment (5-point → ArcFace 112x112 similarity transform)
 → Face Encoder (ArcFace R50 → 512-D, L2 normalize)
 → Pose 분류 (yaw_proxy → LEFT / FRONTAL / RIGHT, 아래 참고)
 → Candidate 선택 (품질 + 시간 간격 + embedding 다양성, pose 당 3~5개)
 → SQLite Gallery DB 저장
```

**Enrollment 은 training 이 아닙니다.** YOLO / encoder weight 를 전혀 수정하지 않습니다.
단지 embedding 을 추출해 DB 에 넣을 뿐입니다.

### 적응형 Pose 분류 — 왜 고정 임계값으로는 안 되는가

`yaw_proxy` 는 5-point landmark 의 기하 비율이라 **사람마다 '정면' 값이 다릅니다.**
얼굴 비대칭, 코 높이, 카메라 각도에 따라 분포 전체가 통째로 치우칩니다.

실측 (동일한 좌→정면→우 스윕 영상 2편, 각 50 프레임):

| | yaw 범위 | 중앙값 | 고정 ±0.15 | 33/67 분위수 |
|---|---|---:|---|---|
| 인물A | -0.364 ~ +0.131 | **-0.083** | L20 F30 **R0** | L17 F16 **R17** |
| 인물B | -0.123 ~ +0.214 | **+0.013** | **L0** F41 R9 | L17 F16 R17 |

두 사람 모두 고개는 제대로 돌렸는데, 고정 임계값이 개인차를 못 따라가 한쪽 pose 가 0개가 됩니다.

그래서 등록 스캔이 끝난 뒤 **전체 yaw_proxy 분포를 보고 경계를 정합니다.**

1. 중앙값으로 개인별 offset 을 제거
2. 회전 폭이 충분하면(`p90-p10 ≥ min_yaw_spread`) 33/67 분위수를 경계로 사용
3. 회전 폭이 부족하면 **고정 임계값으로 되돌아가고 재촬영을 권고**

3번이 중요합니다. 고개를 안 돌린 영상에 분위수를 적용하면 정면 프레임을
LEFT/RIGHT 로 잘못 라벨링해서 Gallery 가 오염됩니다. 억지로 3분할하지 않습니다.

```yaml
pose:
  adaptive: true          # false 면 중앙값 보정만 하고 고정 폭 사용
  min_yaw_spread: 0.18    # 이보다 회전이 작으면 적응형을 쓰지 않는다
  yaw_threshold: 0.15     # 고정 경계 폭
```

적용 결과 실제 등록 embedding 이 **10개(L5/F5/R0) → 15개(L5/F5/R5)** 로 개선되었습니다.

### target_id 중복

이미 존재하는 `target_id` 로 등록하면 **차단**되고 명확한 메시지가 나옵니다.

```
고정 ID 1 는 이미 사용 중입니다.

    이름      : 유재석
    Person ID : person_001

다른 고정 ID 를 입력하거나, [등록 인물 관리]에서 기존 인물을 삭제하세요.
```

같은 **이름**은 허용되지만 (동명이인) 확인 대화상자가 뜹니다.

---

## 5. Tracking 테스트 방법

### 실행

1. `실시간 인식` 화면
2. 입력: `영상 파일` (PoC 우선순위) 또는 `웹캠`
3. **영상 선택** → **Start**
4. `Pause` / `Stop` 으로 제어

### 화면 구성

- **큰 영상 Preview** — bbox overlay
- **Track 상태 표** — Track ID / Target ID / Name / Recognition State / Similarity / Last Seen
- **Debug View** — Raw Face Crop / 5-point Landmark / Aligned 112x112 / Person 별 Top-K similarity
- **이벤트 로그** — NEW_TRACK, IDENTITY_CANDIDATE, IDENTITY_CONFIRMED, TRACK_EXPIRED, **REIDENTIFIED**, IDENTITY_CONFLICT, UNKNOWN
- **하단 latency 바** — decode / yolo / tracker / landmark / align / encoder / match / recognition / processing FPS

### Overlay 표기

`target_id` 안정성을 검증하는 것이 목적이므로 **Fixed ID 를 가장 크게** 표시합니다.

| 상태 | 색 | 표시 |
|---|---|---|
| CONFIRMED | Green | `[ID 1] 유재석` / `Track: 7  Sim: 0.92` |
| CANDIDATE | Yellow | `Candidate` / `Track: 7  Sim: 0.55` |
| UNKNOWN | Gray | `Unknown` / `Track: 12` |
| CONFLICT | Red | `Conflict` |

### 합성 테스트 영상으로 바로 검증하기

실제 촬영 영상이 없어도 파이프라인 배선을 검증할 수 있습니다.

```bash
# 1) 얼굴 사진에서 테스트 영상 생성 (얼굴 3개가 필요)
python scripts/make_test_videos.py --source photo_a.jpg photo_b.jpg photo_c.jpg
#    또는 여러 사람이 함께 나온 사진 1장
python scripts/make_test_videos.py --source group_photo.jpg

# 2) Acceptance Test 자동 실행 (GUI 없이 실제 Worker 를 그대로 구동)
python scripts/run_acceptance_test.py
```

> **주의**: 얼굴 인식 데모의 *출력 이미지*(bbox / landmark 가 이미 그려진 것)를 소스로 쓰지 마세요.
> 그 주석이 영상에 그대로 들어가 인식 결과를 왜곡합니다. 반드시 **원본 사진**을 쓰세요.

생성되는 영상:

| 파일 | 내용 |
|---|---|
| `enroll_person_a.mp4` | A 등록용 (좌 → 정면 → 우) |
| `enroll_person_b.mp4` | B 등록용 |
| `reappear.mp4` | **핵심**: 등장(0-109) → 이탈(110-269) → 재등장(270-399) |
| `two_people.mp4` | A + B 동시 등장 |
| `unknown.mp4` | 미등록 인물 |

`run_acceptance_test.py` 출력 예:

```
[Test 4 & 6] 등장 -> 화면 이탈 -> 재등장  (*** 최종 성공 기준 ***)
      NEW_TRACK=2  CONFIRMED=2  EXPIRED=1  REIDENTIFIED=1
        frame   11: track_id=1 -> target_id=1 (인물A) score=0.929
        frame  282: track_id=2 -> target_id=1 (인물A) score=0.936
  [PASS] Test 4: 최초 등장에서 Fixed ID 부여됨
  [PASS] track 이 expire 됨 (화면 이탈 인식)
  [PASS] Test 6: 재등장 시 새 track_id 로 다시 확정됨  — track_id 들: [1, 2]
  [PASS] Test 6: 모든 확정이 동일한 target_id=1  — target_id 들: [1, 1]
  ...
  결과: 15/15 PASS
```

### 수동 테스트 시나리오

| # | 시나리오 | 기대 결과 |
|---|---|---|
| 1 | 인물 A 등록 (target_id=1) | `person_001`, embedding 9~15개 |
| 2 | 인물 B 등록 (target_id=2) | `person_002` |
| 3 | target_id=1 로 다른 사람 등록 | **등록 실패** |
| 4 | A 영상 실행 | 새 track → Recognition → `Fixed ID = 1` |
| 5 | A 가 잠깐 가려졌다 복귀 (track_buffer 내) | 동일 track_id 유지, Fixed ID 유지, 재인식 불필요 |
| 6 | **A 가 오래 사라졌다 재등장** | **track_id 7 → 21, target_id 1 → 1** ← 최종 성공 기준 |
| 7 | 미등록 인물 등장 | `Unknown`, target_id 없음, track 은 유지 |
| 8 | A + B 동시 등장 | 각각 target_id 1, 2 로 정확히 연결 |

### 이벤트 CSV

`data/events.csv` 에 자동 기록됩니다 (`logging.enable_event_csv`).

```csv
timestamp,frame_index,event,track_id,person_id,target_id,name,similarity,detail
2026-08-08 00:57:16,282,REIDENTIFIED,2,person_001,1,인물A,0.9360,old_track_id=1 new_track_id=2 ...
```

---

## 6. track_id / person_id / target_id 의 차이

이 PoC 에서 가장 중요한 개념입니다. 셋을 **엄격히 분리**합니다.

| | 누가 만드나 | 수명 | 예시 | 설명 |
|---|---|---|---|---|
| **track_id** | ByteTrack | **임시** | `7` → `21` | 화면을 나갔다 오면 **바뀐다**. 신뢰하면 안 된다. |
| **person_id** | 시스템 자동 | 영구 | `person_001` | Gallery DB 내부 인물 식별자 |
| **target_id** | **사용자가 직접 입력** | **영구** | `1` | 사람에게 영구 부여한 고정 ID. **UNIQUE** |

추가로 내부에는 **`track_uid`** 가 있습니다.

```
track_uid = session_id + track_id + first_seen_frame
예: video01_7_153
```

비동기 Recognition 결과가 늦게 돌아왔을 때, 그 사이 track 이 사라지고 같은 번호가
재사용되었을 수 있습니다. `track_uid` 가 현재 track 과 다르면 **결과를 폐기**합니다.
이것이 없으면 "늦게 온 인식 결과가 엉뚱한 사람에게 붙는" 버그가 생깁니다.

---

## 7. Fixed ID 의 의미

**Fixed ID = `target_id`** 입니다. UI 에서 가장 크게 표시되는 값입니다.

- Tracker 는 사람이 화면 밖으로 나가면 track 을 버립니다. 다시 들어오면 **새 번호**를 줍니다.
- Tracker 만으로는 "이 사람이 아까 그 사람"임을 알 수 없습니다.
- 그래서 **새 track 이 생길 때마다 얼굴 Recognition 을 수행**해서 Gallery 와 대조하고,
  같은 사람이면 **원래 쓰던 `target_id` 를 다시 붙여줍니다.**

이 복구가 일어나면 `REIDENTIFIED` 이벤트가 기록됩니다.

```
REIDENTIFIED old_track_id=1 new_track_id=2 target_id=1 person_id=person_001
```

`target_id` 소유권 규칙:

- 한 `target_id` 는 동시에 **하나의 ACTIVE track** 에만 붙습니다.
- 두 ACTIVE track 이 같은 `target_id` 를 주장하면 → `CONFLICT` (소유권을 뺏지 않음)
- 기존 track 이 EXPIRED 이고 새 track 이 같은 인물로 확인되면 → **소유권 정상 이전** (`REIDENTIFIED`)

---

## 8. Threshold 튜닝 방법

> ### 매우 중요
> `config/config.yaml` 의 threshold 는 **최종값이 아니라 placeholder** 입니다.
> 조명 / 해상도 / 카메라 / 인종에 따라 최적값이 크게 달라집니다.
> **반드시 실제 PoC 영상으로 재튜닝해야 합니다.**

```yaml
recognition:
  acquire_threshold: 0.50    # T_acquire : CONFIRMED 승격 하한
  maintain_threshold: 0.40   # T_maintain: 이미 CONFIRMED 인 track 유지 하한
  score_margin: 0.05         # 1위 - 2위 person score 차이 하한
  top_k: 3                   # person_score = 상위 K개 similarity 평균

  confirmation_window: 5     # 최근 N개의 유효 결과를 본다
  confirmation_required: 3   # 그 중 동일 person_id 가 M회 이상이면 CONFIRMED
```

### 튜닝 절차

1. **Debug View 를 켜고** 영상을 돌립니다. 각 track 의 Person 별 Top-K similarity 가 보입니다.

   ```
   Track 2  (frame 371)
     person_001 (인물A): 0.923
     person_002 (인물B): 0.079
     Winner: person_001  ->  Fixed ID: 1
   ```

2. **동일인 점수**와 **타인 최고 점수**의 분포를 확인합니다.
   - 동일인 점수가 threshold 아래로 자주 떨어지면 → `acquire_threshold` 를 낮춘다
   - 타인이 잘못 매칭되면 → `acquire_threshold` / `score_margin` 을 올린다

3. `data/events.csv` 의 `similarity` 컬럼으로 오프라인 분석(ROC)이 가능합니다.

4. 실무 감각: 잘 정렬된 ArcFace R50 기준 동일인은 대체로 **0.6 이상**,
   타인은 **0.3 이하**로 벌어집니다. 그 사이 어딘가에 threshold 를 둡니다.
   본 PoC 검증에서는 동일인 0.92~0.98, 타인 0.03~0.08 로 분리되었습니다.

### Recognition 실행 빈도 (성능 관련)

```yaml
recognition:
  retry_interval_frames: 5           # UNKNOWN/CANDIDATE 재시도 간격
  max_attempts_before_backoff: 8     # 이후에는 빈도를 낮춘다
  backoff_interval_frames: 45

  enable_periodic_revalidation: true # CONFIRMED 이후 주기적 재검증
  revalidation_interval_sec: 1.0

  queue_size: 16                     # RecognitionRequest 큐 길이
  max_request_lag_frames: 45         # 이보다 오래된 요청은 처리 전에 drop
  max_requests_per_frame: 3
```

**CONFIRMED 이후에는 매 프레임 Recognition 을 하지 않습니다.** 이것이 성능의 핵심입니다.

#### "유사도 비교를 매번 하면 FPS 가 떨어지지 않나?" — 실측

```bash
python scripts/benchmark_recognition.py
```

**결론부터: 유사도 비교(matmul)는 병목이 아닙니다. 비싼 건 encoder 입니다.**

**A) Gallery matching 자체 비용** (인원당 embedding 15개, 512-D, NumPy matmul)

| 인원 | embedding | 1회 매칭 | 이것만으로 낼 수 있는 FPS |
|---:|---:|---:|---:|
| 1 | 15 | 0.008 ms | 119,000 fps |
| 10 | 150 | 0.063 ms | 15,900 fps |
| 100 | 1,500 | 0.625 ms | 1,600 fps |
| 1,000 | 15,000 | 7.28 ms | 137 fps |

PoC 규모(수~수십 명)에서는 **0.01~0.07 ms**. 사실상 공짜라 FAISS 가 필요 없습니다.

**B) Recognition 단계별 비용** (RTX 4090, 245x355px 얼굴, 중앙값)

| 단계 | 비용 | 비중 |
|---|---:|---:|
| *[기준] YOLO detect (매 프레임 필수)* | *9.6 ms* | — |
| landmark — YOLO keypoint 재사용 | 0.00 ms | 0% |
| alignment (warpAffine) | 0.11 ms | 5% |
| **face encoder (ArcFace R50)** | **2.14 ms** | **94%** |
| gallery matching (2명) | 0.01 ms | 0.6% |
| **얼굴 1개당 합계** | **2.27 ms** | |

> **face weight 를 교체할 때의 주의 (지금 당장 바꿀 것은 없습니다)**
>
> 기본 제공되는 `yolo26n-face.pt` 는 5-point keypoint 를 직접 출력하므로(`task=pose`)
> landmark 비용이 **0 ms** 입니다. 이 상태가 최적이며 교체할 필요가 없습니다.
>
> 다만 나중에 **다른 face weight 로 바꿀 때**, 그 모델이 bbox 만 출력하면
> YuNet fallback 이 돌아가면서 **얼굴당 +9.56 ms** 가 추가됩니다.
> (얼굴 1개당 Recognition 2.27 ms → **11.8 ms**, 약 5배. YOLO detect 전체와 맞먹는 비용)
>
> 교체 후 다음 명령으로 즉시 확인할 수 있습니다.
>
> ```bash
> python main.py --check
> ```
> ```
>   Face detector capability
>     model    : yolo26n-face.pt  (device=0)
>     task     : pose
>     keypoints: 5
>     -> 5-point landmark 직접 출력 O   (landmark 비용 ~0ms, 권장)
> ```
>
> `-> 5-point landmark 출력 X` 가 나오면 성능이 5배 나빠진 상태입니다.
> 정확도상 꼭 필요한 교체가 아니라면 landmark 를 출력하는 weight 를 쓰세요.

**B-2) 매 프레임 무조건 드는 비용 — 프레임 루프 분해** (`--only loop`)

Recognition 은 비동기라 아래 루프에 포함되지 않습니다. 얼굴을 하나도 인식하지 않아도 드는 비용입니다.

| 단계 | 비용 | 비중 |
|---|---:|---:|
| decode | 1.24 ms | 8% |
| **YOLO detect + ByteTrack** | **11.18 ms** | **76%** |
| frame copy | 0.50 ms | 3% |
| overlay (bbox + 라벨) | 1.15 ms | 8% |
| HUD | 0.58 ms | 4% |
| **합계** | **14.73 ms** | → 최대 67.9 fps |

**가장 느린 곳은 YOLO detect + ByteTrack** 입니다. Recognition 전체(2.3ms)보다 5배 비쌉니다.

#### YOLO 를 더 빠르게 — imgsz 를 줄이는 건 답이 아니다

`imgsz` 를 낮추면 빨라질 것 같지만, **거의 효과가 없습니다.**

| | 순수 GPU forward | 비고 |
|---|---:|---|
| imgsz 640 fp32 | 8.58 ms | |
| imgsz 480 fp32 | 9.57 ms | 연산량 44% 인데 시간 동일 |
| imgsz 320 fp32 | 8.93 ms | 연산량 25% 인데 시간 동일 |
| imgsz 640 fp16 | 9.54 ms | FP16 도 효과 없음 |

원인은 **커널 실행(launch) 오버헤드**입니다. yolo26n 은 레이어가 305개인 작은 모델이라
레이어별 실행 오버헤드가 실제 연산을 압도합니다. 근거:

| 측정 | 결과 | 의미 |
|---|---|---|
| batch 1 → 16 | 8.33 ms → 10.77 ms | 일이 12배인데 시간은 1.3배 |
| **CUDA Graph replay** | **1.25 ms** | **실제 GPU 연산은 1.25ms 뿐** |
| GPU 사용률 / 클럭 / 전력 | 37% / 1350MHz / 34W | GPU 가 놀고 있음 (TDP 450W) |

즉 8.3ms 중 **7ms 가 순수 호출 오버헤드**입니다. 연산량을 줄여도 사라지지 않습니다.

**해결책: ONNX Runtime 백엔드** (그래프 융합으로 커널 수를 줄임)

PyTorch ↔ ONNX 를 교대로 실행해 GPU 클럭 드리프트를 상쇄한 A/B 측정:

| 백엔드 | 중앙값 | 속도 |
|---|---:|---:|
| PyTorch `.pt` imgsz=640 | 16.81 ms | 1.00x |
| PyTorch `.pt` imgsz=480 | 14.33 ms | 1.17x |
| **ONNX+ORT imgsz=480** | **7.21 ms** | **2.33x** |

검출 수와 5-point keypoint 는 동일하게 유지되며, Acceptance Test 15/15 도 그대로 통과합니다.
(`imgsz` 640→480 은 단독으로는 1.17x 에 불과하고, 진짜 이득은 백엔드 교체에서 나옵니다)

더 줄이고 싶다면 TensorRT export (`pip install tensorrt` 후
`YOLO(...).export(format="engine")`)가 다음 단계입니다. CUDA Graph 측정치인 1.25ms 가
이론적 하한이므로 아직 여유가 있습니다.

> **참고 — overlay 렌더링 성능 버그 (수정됨)**
> 초기 구현에서는 `TextRenderer.draw()` 가 텍스트 한 줄마다 1280x720 프레임 **전체**를
> BGR→RGB→PIL→RGB→BGR 로 왕복시켰습니다. 얼굴 2명이면 프레임당 7회라서
> overlay 가 **27.5 ms (전체의 65%)** 를 먹으며 YOLO 보다도 느렸습니다.
> 지금은 텍스트가 차지하는 작은 ROI 만 변환합니다.
>
> | | 수정 전 | 수정 후 |
> |---|---:|---:|
> | overlay (bbox+라벨) | 16.00 ms | **1.15 ms** |
> | HUD | 11.53 ms | **0.58 ms** |
> | 루프 합계 | 42.09 ms | **14.73 ms** |
> | 실제 앱 처리 FPS | 26.2 fps | **30.1 fps** (30fps 재생 따라잡음) |
>
> 이 병목이 오래 보이지 않았던 이유는 `LatencyStats` 에 overlay 항목이 없었기 때문입니다.
> **측정하지 않는 단계는 병목이 되어도 보이지 않습니다.** 지금은 `overlay_ms` 가
> UI 하단 latency 바에 표시됩니다.

**C) 매 프레임 인식을 한다면** (프레임당 추가 비용)

| 동시 얼굴 | 추가 비용 | YOLO 포함 총합 | 30fps(33ms) | 60fps(17ms) |
|---:|---:|---:|:--:|:--:|
| 1 | 2.3 ms | 11.9 ms | OK | OK |
| 2 | 4.5 ms | 14.2 ms | OK | OK |
| 4 | 9.1 ms | 18.7 ms | OK | **초과** |
| 8 | 18.2 ms | 27.8 ms | OK | **초과** |

**D) 현재 정책 (새 track 에서만 + 1초 주기 재검증)**

| 동시 얼굴 | 초당 인식 | 프레임당 평균 추가 | YOLO 대비 |
|---:|---:|---:|---:|
| 1 | 1회 | 0.08 ms | 0.8% |
| 2 | 2회 | 0.15 ms | 1.6% |
| 4 | 4회 | 0.30 ms | 3.1% |
| 8 | 8회 | 0.61 ms | 6.3% |

정상 상태에서 Recognition 은 **프레임당 1 ms 미만**입니다. 게다가 별도 스레드에서
비동기로 돌기 때문에 tracking loop 를 block 하지 않습니다.

**언제 문제가 되는가**

1. **CPU-only 환경** — encoder 가 2.1ms → 31ms (약 12~15배). 이때는 매 프레임 인식이 불가능합니다.
2. **동시 얼굴이 많을 때** — 비용이 얼굴 수에 선형 비례합니다.
3. **YuNet fallback 사용 시** — 얼굴당 비용이 5배가 됩니다.

이 경우 조정할 값:

```yaml
recognition:
  enable_periodic_revalidation: false   # 재검증을 끈다 (새 track 에서만 인식)
  revalidation_interval_sec: 3.0        # 또는 주기를 늘린다
  max_requests_per_frame: 1             # 프레임당 요청 수 제한
  max_request_lag_frames: 20            # 밀린 요청을 더 공격적으로 버린다
  min_face_size: 80                     # 작은 얼굴은 아예 요청하지 않는다
models:
  encoder_type: mobilefacenet           # 가벼운 encoder 로 교체
```

> **측정 방법에 대한 참고**
> 이 수치는 end-to-end FPS 비교가 아니라 **단계별 결정론적 비용**을 잰 것입니다.
> 수백 프레임짜리 짧은 영상에서는 GPU 가 idle clock(480MHz)에서 부스트로 올라가는
> 구간이 측정을 지배해서, 같은 정책이 8~25 fps 로 튀고 심지어 "인식 14회"가
> "인식 299회"보다 느리게 나오는 모순된 결과가 나옵니다.
> 그래서 스레드 스케줄링에 좌우되지 않는 단계별 비용을 재고 거기서 투영합니다.

### ByteTrack 튜닝

`config/bytetrack_face.yaml` — 얼굴은 몸통보다 작고 빠르며 옆모습에서 confidence 가
떨어지므로 기본값보다 threshold 를 낮게 잡았습니다.

```yaml
track_high_thresh: 0.25
track_low_thresh: 0.10
new_track_thresh: 0.25
track_buffer: 30        # 이 프레임 수 동안 미검출이면 track 제거
match_thresh: 0.8
fuse_score: true
```

`tracking.expire_after_frames` (기본 45) 는 `track_buffer` 와 맞추거나 조금 크게 잡습니다.

---

## 9. CUDA / CPU 확인 방법

### 방법 1 — `--check`

```bash
python main.py --check
```

### 방법 2 — 시작 로그

프로그램을 실행하면 encoder 로딩 시 **실제 사용 중인 provider** 가 찍힙니다.

```
ONNX Runtime available providers: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
[ArcFace-R50-W600K] 실제 사용 Provider: ['CUDAExecutionProvider', 'CPUExecutionProvider']  <-- GPU 가속
[ArcFace-R50-W600K] input: name=input.1 shape=['None', 3, 112, 112] type=tensor(float)
[ArcFace-R50-W600K] output: name=683 shape=[1, 512] type=tensor(float)
```

`<-- CPU 실행` 이라고 나오면 CPU fallback 중입니다.

### 방법 3 — UI

좌측 하단에 `Encoder provider: CUDAExecutionProvider` 가 표시됩니다.

### CPU fallback 이 뜬다면

1. `onnxruntime-gpu` 와 `torch` 의 CUDA major 버전이 맞는지 확인 ([1. 설치](#1-설치) 표 참고)
2. `pip list | findstr onnxruntime` — `onnxruntime` 와 `onnxruntime-gpu` 가 **동시에** 설치되어 있으면 충돌합니다. 하나만 남기세요.
3. 로그의 `Error loading ... which depends on "cublasLt64_XX.dll" which is missing` 메시지에서
   요구하는 CUDA 버전을 확인할 수 있습니다.

### 참고 성능 (RTX 4090, 1280x720, 동시 얼굴 2명)

매 프레임 무조건 드는 비용 (ONNX 검출기 기준):

| 단계 | GPU | 비고 |
|---|---:|---|
| **YOLO detect + ByteTrack** | **7.2~11 ms** | 최대 병목. ONNX 로 PyTorch 대비 2.33배 단축 |
| decode | 1.2 ms | |
| overlay + HUD | 1.7 ms | ROI 렌더링으로 27.5ms → 1.7ms |
| frame copy | 0.5 ms | |

새 track 이 나타났을 때만 추가로 드는 비용 (별도 스레드, 비동기):

| 단계 | GPU | CPU |
|---|---:|---:|
| landmark (YOLO keypoint 재사용) | 0.00 ms | — |
| alignment | 0.11 ms | — |
| ArcFace encoder | 2.14 ms | ~31 ms |
| gallery matching (2명) | 0.01 ms | — |
| 얼굴 1개당 합계 | 2.27 ms | ~31 ms |

Recognition 은 비동기라 YOLO tracking loop 를 block 하지 않습니다.

자세한 분해는 `python scripts/benchmark_recognition.py` 로 직접 측정할 수 있습니다.

---

## 10. 테스트

### 단위 테스트

```bash
python -m pytest tests -q
```

| 파일 | 내용 |
|---|---|
| `tests/test_gallery.py` | SQLite schema, person_id 자동 생성, **target_id 중복 차단**, embedding round-trip, norm 검증, CASCADE 삭제 |
| `tests/test_alignment.py` | Umeyama similarity transform 정확도, **scale/roll 불변성**, yaw_proxy 부호 규약 및 불변성, landmark 유효성 |
| `tests/test_matching.py` | cosine = dot product, Top-K 평균, threshold gate, **margin gate**, Unknown 처리 |
| `tests/test_identity_manager.py` | **Test 4~8 전체**, 특히 `test_6_reidentification_after_expiry` (최종 성공 기준), CONFLICT, 늦게 온 결과 폐기 |

### 통합 Acceptance Test

```bash
python scripts/make_test_videos.py --source <사진들>
python scripts/run_acceptance_test.py
```

GUI 없이 **실제 `EnrollmentWorker` / `InferenceWorker` / `RecognitionWorker`(QThread)** 를
그대로 구동하므로, 비동기 큐 배선과 IdentityManager Single-Writer 경로까지 검증합니다.

---

## 11. 아키텍처

### 스레드 설계

**UI Thread 에서 YOLO / ONNX inference 를 절대 실행하지 않습니다.**

```
                    RecognitionRequest Queue
InferenceWorker  ──────────────────────────────►  RecognitionWorker
 (QThread)                                          (QThread)
   · 영상 decode                                      · Landmark
   · YOLO26 Face                                      · Alignment
   · ByteTrack                                        · Face Encoder
   · Overlay 프레임 생성                               · Gallery Matching
   · IdentityManager 업데이트  ◄──────────────────────
                    RecognitionResult Queue

        │ Signal/Slot
        ▼
     PySide6 UI
```

**Single Writer 원칙**: `IdentityManager` 의 상태를 바꾸는 것은 **`InferenceWorker` 한 곳뿐**입니다.
`RecognitionWorker` 는 절대 직접 수정하지 않고 결과 큐로만 돌려줍니다. → race condition 원천 차단.

### 최적화 원칙

1. Recognition 을 매 프레임 돌리지 않는다 (**새 track** 일 때가 가장 중요한 조건)
2. Landmark 도 Recognition 이 필요한 프레임에만 실행
3. Gallery matching 은 NumPy matmul (**FAISS 사용 금지** — gallery 가 매우 작다)
4. Gallery embedding 은 시작 시 메모리 preload
5. track 별 `recognition_pending` flag 로 같은 track 요청이 쌓이지 않게 한다
6. 오래된 RecognitionRequest 는 처리 전에 drop (`max_request_lag_frames`)
7. 웹캠은 **latest-frame 우선** 정책으로 지연이 무한히 쌓이지 않게 한다

### State Machine

```
UNKNOWN ──► CANDIDATE ──► CONFIRMED
   ▲                          │
   └──────── SUSPECT ◄────────┘        CONFLICT / EXPIRED 는 별도
```

**Tracker Lost 와 Recognition State 를 섞지 않습니다.**
현재 프레임에 `track_id` 가 없다고 즉시 identity 를 지우지 않고,
`expire_after_frames` 동안 매핑을 유지합니다.

### 디렉터리

```
vision_poc/
├── main.py                     진입점 (--check 지원)
├── requirements.txt
├── README.md
├── config/
│   ├── config.yaml             모든 threshold / 경로 (하드코딩 금지)
│   └── bytetrack_face.yaml     ByteTrack 파라미터
├── models/                     yolo26n-face.pt / w600k_r50.onnx / yunet onnx
├── app/
│   ├── ui/                     main_window, enrollment_page, inference_page,
│   │                           gallery_page, widgets(테마/공용 위젯)
│   ├── workers/                enrollment_worker, inference_worker, recognition_worker
│   ├── vision/                 face_detector, tracker, landmark_provider,
│   │                           face_alignment, face_encoder, quality,
│   │                           pipeline(공용 파이프라인), overlay(렌더링)
│   ├── identity/               gallery_db, gallery_matcher, identity_manager
│   └── common/                 types, utils
├── data/                       gallery.db, previews/, events.csv, app.log, test_videos/
├── scripts/                    download_models, make_test_videos, run_acceptance_test
└── tests/                      pytest
```

### DB 스키마 (SQLite, 자동 생성)

```sql
persons(
    person_id    TEXT PRIMARY KEY,
    target_id    INTEGER UNIQUE NOT NULL,
    name         TEXT NOT NULL,
    created_at   TEXT,
    source_video TEXT
)

embeddings(
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id            TEXT NOT NULL,           -- FK → persons.person_id
    pose                 TEXT,                    -- LEFT / FRONTAL / RIGHT
    embedding            BLOB NOT NULL,           -- np.float32 512개, tobytes()
    embedding_dim        INTEGER,
    quality_score        REAL,
    yaw_proxy            REAL,
    detection_confidence REAL,
    frame_index          INTEGER,
    preview_path         TEXT
)
```

로드 시 모든 embedding 의 shape / `embedding_dim == 512` / norm 을 검증하고,
norm 이 1에서 벗어나면 warning 후 재정규화합니다.

---

## 12. 알려진 한계

이 PoC 를 실제 시스템으로 확장하기 전에 반드시 인지해야 할 부분입니다.

1. **Threshold 가 튜닝되지 않았습니다.**
   `config.yaml` 의 값은 placeholder 입니다. 실제 영상으로 ROC 를 그려 재설정하세요.

2. **`yaw_proxy` 는 실제 각도(degree)가 아닙니다.**
   5-point landmark 의 기하학적 비율일 뿐입니다. 코드/UI 어디에서도 각도로 표기하지 않습니다.
   정밀한 head pose 가 필요하면 별도 모델을 붙여야 합니다.

3. **합성 테스트 영상의 pose 다양성은 제한적입니다.**
   `make_test_videos.py` 는 정면 사진 1장을 3D 근사 warp 하는 것이라 실제 고개 회전만큼
   `yaw_proxy` 가 벌어지지 않습니다. LEFT/FRONTAL/RIGHT 3분할은 **실제 촬영 영상**으로 검증해야 합니다.
   (identity 로직 검증에는 영향 없음)

4. **Enrollment 에서 얼굴이 2개 이상인 프레임은 기본적으로 버립니다.**
   다른 사람이 Gallery 에 섞이는 것(contamination)을 막기 위함입니다.
   `enrollment.skip_multi_face_frames: false` 로 바꾸면 가장 큰 얼굴을 씁니다.

5. **성능 목표를 60 FPS 로 잡지 않았습니다.**
   먼저 파이프라인이 정확히 동작하는지 검증하고 단계별 latency 를 측정하는 것이 목적입니다.

6. **로봇 제어 기능은 없습니다.** 이번 PoC 범위 밖입니다.

---

## 라이선스 / 모델 출처

- YOLO face weight: [akanametov/yolo-face](https://github.com/akanametov/yolo-face)
- ArcFace R50 @ WebFace600K: [InsightFace](https://github.com/deepinsight/insightface) `buffalo_l`
- YuNet: [OpenCV Zoo](https://github.com/opencv/opencv_zoo)

각 모델의 라이선스는 해당 저장소를 따릅니다.
