# 투매 이후 60거래일의 주가 경로 생성

고급기계학습 DATA303 Team 1 프로젝트입니다. 급락(투매)한 종목의 이후 60거래일 주가 경로를 조건부 VAE로 500개 생성하고, 그 경로에서 +30% 도달 확률과 저점을 계산합니다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| [`ipynb/`](ipynb) | 최종 노트북. `01_data_prep.ipynb`(데이터 수집·전처리), `02_cvae_train.ipynb`(학습·생성·평가) |
| [`data_prep/`](data_prep) | 데이터셋을 만든 실행 기록과 설정별 학습 결과 ([설명](data_prep/README.md)) |
| [`변동성 조건 실험/`](<변동성 조건 실험>) | 기존 필터와 변동성 필터 비교, `point_in_time/`(2024년 이후 시험·저점 보정·모의매매) |
| [`real_run/`](real_run) | 새 투매 자리 예측 코드와 결과, 2021–2023 순차 검증(`walk_forward/`), 시세 스냅샷 |
| [`요약/`](요약) | 요약 PDF, 시각자료, 한계와 보완 계획 |

## 실행

**Colab 노트북**

1. `ipynb/01_data_prep.ipynb`를 실행하면 Google Drive `고기계 프로젝트/data`에 `dataset.npz`, `meta.csv`가 만들어집니다. marcap 저장소에 접속되지 않으면 `real_run/marcap/*.parquet`을 marcap 폴더에 넣고 실행합니다.
2. `ipynb/02_cvae_train.ipynb`의 설정 셀에서 `DECODER`와 `HIT_LOSS`를 고르고 실행합니다. 최종 모델은 `DECODER = "REVERT"`, `HIT_LOSS = True`입니다.

이미 만든 데이터는 Google Drive에서 받을 수 있습니다: [기존 조건](https://drive.google.com/drive/folders/11DowrabvHBHU5C-AccH4e-vpitHGDbUF) · [변동성 조건](https://drive.google.com/drive/folders/1Es6sukwKteOjJTZXxynTCum_EwtbZICs) · [학습 결과 포함 전체](https://drive.google.com/drive/folders/1eXayEevnWjGxjbpDwEJzcUIrPvaZkkkd)

**비교 실험과 시험 평가**

저장소 바로 아래에 Drive에서 받은 `data-20261206*/data/`, `data_vol-20261206*/data_vol/` 폴더와 `data_prep/01_data_prep_변동성조건_최종.ipynb` 사본을 둔 뒤 실행합니다.

```bash
pip install -r "변동성 조건 실험/requirements.txt"
python "변동성 조건 실험/run_experiment.py"
python "변동성 조건 실험/point_in_time/run_all.py"
```

**새 투매 자리 예측 (Windows)**

저장된 모델과 저장소의 시세로 2026-11-12 예시를 다시 만듭니다. `--cached-only`를 빼면 최신 시세를 받아 가장 최근 거래일을 검사합니다.

```bash
pip install -r requirements.txt
python real_run/run_daily.py --date 2026-11-12 --cached-only
```

## 결과 요약

2024년 이후 시험 투매 자리 84건(실제 +30% 도달 34.5%)의 Brier 점수입니다. 낮을수록 좋습니다.

| 모델 | Brier |
|---|---|
| 기준선 (과거 도달률 20%) | 0.246 |
| 로지스틱 회귀 | 0.241 |
| 조건부 VAE (REVERT) | 0.286 |

생성 분포는 실제보다 좁았습니다. 80% 생성 범위에 실제 종가가 들어간 비율은 65%로, 기준 80%에 못 미쳤습니다. 자세한 결과와 한계는 [`요약/`](요약)에 있습니다.

## 데이터 출처

종목 시세는 [FinanceData/marcap](https://github.com/FinanceData/marcap)(상장폐지 종목 포함), 코스피 지수는 `real_run/index/`입니다. 이 저장소의 결과는 수업 과제용 분석이며 투자 권유가 아닙니다.
