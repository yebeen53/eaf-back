# EAF Backend

모델 기반 예측/추천을 제공하는 FastAPI 서비스입니다.

## 주요 기능
- 헬스체크 엔드포인트
- 학습된 모델을 사용하는 예측 API
- 최적화로 consume_rate 최소값을 찾는 추천 API

## 요구 사항
- Python 3.10+ (권장)
- `requirements.txt`에 정의된 패키지

## 설치 및 실행
1) 가상 환경 생성
2) 의존성 설치
3) `models/`에 모델 파일 배치 또는 `MODEL_PATH` 지정
4) API 실행

예시(PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.main
```

## 환경 변수
- `MODEL_PATH`: 모델 파일 전체 경로. 기본값 `models/xgb_model_38_features.pkl`.
- `MODEL_FEATURES`: 모델에 피처 정보가 없을 때 사용하는 콤마 구분 피처 목록.
- `FRONTEND_ORIGINS`: CORS 허용 origin 목록(콤마 구분). 기본값 `*`.
- `HOST`: Uvicorn 호스트, 기본값 `0.0.0.0`.
- `PORT`: Uvicorn 포트, 기본값 `8000`.

## API
### 헬스체크
- `GET /health/`

### 예측
- `GET /predict/features`
- `POST /predict`
  - 요청 바디:
    ```json
    {
      "features": {
        "feature_name": 0.0
      }
    }
    ```
  - 응답:
    ```json
    {
      "consume_rate": 0.0
    }
    ```

### 추천
- `POST /recommend`
  - 요청 바디:
    ```json
    {
      "base_input": { "feature_name": 0.0 },
      "search_space": {
        "feature_name": { "min": 0, "max": 10, "step": 1, "fixed": false }
      },
      "n_trials": 200
    }
    ```
  - 응답:
    ```json
    {
      "recommended_setting": {},
      "consume_rate": 0.0,
      "num_candidates": 0,
      "num_trials": 0
    }
    ```

## 참고
- `models/README.md`에 모델 아티팩트 위치와 검색 순서가 정리되어 있습니다.
- 추천은 `search_space`로 정의된 범위를 기준으로 베이지안 최적화(기본 200회)로 최솟값을 탐색합니다.
