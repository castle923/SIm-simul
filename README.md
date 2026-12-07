# SIm simul

3층 물류 창고 자율주행·운반 시뮬레이션 대시보드 (three.js, 단일 파일 `dashboard/index.html`).

## 실행

```bash
py -3 train/dataset_server.py
```

브라우저에서 `http://127.0.0.1:8765` 를 연다.

## YOLO 모델

모델 파일(`dashboard/models/*.onnx`)은 저장소에 없다. 만들려면:

1. 서버를 켠 상태에서 `http://127.0.0.1:8765/?dataset=4000` 을 열어 학습 이미지를 생성한다.
2. `train/.venv` 에 `ultralytics` 를 설치한 뒤 `bash train/train_all.sh` 를 실행한다.

Ultralytics 가중치로 만든 모델은 AGPL-3.0 을 따른다.
