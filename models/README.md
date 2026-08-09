# models/

모델 파일은 용량이 커서 저장소에 포함하지 않습니다
(`w600k_r50.onnx` 하나가 167MB 로 GitHub 파일 크기 제한 100MB 를 넘습니다).

아래 명령으로 받아서 채우세요.

```bash
python scripts/download_models.py   # .pt / ArcFace / YuNet 다운로드
python scripts/export_onnx.py       # yolo26n-face.pt -> yolo26n-face_480.onnx
python main.py --check              # 준비 상태 점검
```

## 채워져야 하는 파일

| 파일 | 용도 | 크기 | 출처 |
|---|---|---:|---|
| `yolo26n-face.pt` | 얼굴 검출 원본 weight (export 소스) | ~5.6 MB | [akanametov/yolo-face](https://github.com/akanametov/yolo-face) |
| `yolo26n-face_480.onnx` | 실제 사용하는 검출기 (약 2배 빠름) | ~9.7 MB | 위 `.pt` 에서 export |
| `w600k_r50.onnx` | ArcFace R50 @ WebFace600K, 512-D embedding | ~167 MB | [InsightFace](https://github.com/deepinsight/insightface) `buffalo_l` |
| `face_detection_yunet_2026may.onnx` | YuNet — 5-point landmark fallback | ~0.2 MB | [OpenCV Zoo](https://github.com/opencv/opencv_zoo) |

각 모델의 라이선스는 해당 저장소를 따릅니다.

## 참고

- `yolo26n-face.pt` 는 이 계열에서 **유일하게 5-point landmark 를 직접 출력**합니다.
  bbox-only 모델로 바꾸면 YuNet fallback 이 돌아가 얼굴당 +9.56ms 가 추가됩니다.
- ONNX 는 입력 크기가 고정입니다. `config.yaml` 의 `detection.imgsz` 와
  export 시 `--imgsz` 가 반드시 같아야 합니다 (다르면 시작 시 경고).
