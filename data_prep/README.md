# data_prep (권영현)

투매 자리 데이터셋을 만드는 노트북과 그 데이터로 학습한 결과 파일입니다.

## 폴더 구성
| 경로 | 내용 |
|---|---|
| `01_data_prep_변동성조건.ipynb` | 데이터 수집과 전처리 노트북 (실행 결과 포함). `COND_MODE = "VOL"`이면 변동성 대비 조건, `"ABS"`이면 기존 조건(+100%, −30%)으로 투매 자리를 고릅니다. |
| `02_cvae_train_실행기록.ipynb` | `results/`, `results_vol/`을 만든 학습 노트북 사본. 02 노트북과 코드는 같고 설정 셀만 바꿔 8번 실행했습니다. 저장된 출력은 마지막 실행(`data_vol`, RW, 도달 확률 항 켬)입니다. |
| `data/` | 기존 조건으로 만든 데이터 중 작은 파일 (events.csv, events_named.csv, config.json, 그림) |
| `data_vol/` | 변동성 조건으로 만든 데이터 중 작은 파일 (events.csv, config.json) |
| `results/` | `data`로 학습한 02 결과, 설정 4가지 |
| `results_vol/` | `data_vol`로 학습한 02 결과, 설정 4가지 |

## 결과 파일 이름
`FUTURE_<디코더>[_hit]_*` 형식입니다. `_hit`이 붙으면 손실에 도달 확률 항을 넣은 실행입니다.

| 실행 | 디코더 | 도달 확률 항 |
|---|---|---|
| `FUTURE_DIRECT` | DIRECT | 끔 |
| `FUTURE_DIRECT_hit` | DIRECT | 켬 |
| `FUTURE_REVERT_hit` | REVERT | 켬 |
| `FUTURE_RW_hit` | RW | 켬 |

실행마다 `history.csv`(학습 기록), `train.png`(학습 곡선), `calibration.png`(예측 확률 대 실제 성공률), `plan_*.png`(예시 투매 자리의 경로와 매매 계획), `result.json`(AUC·Brier 점수), `.pt`(학습된 모델)가 있습니다.

## 큰 파일
`dataset.npz`(약 200MB)와 `meta.csv`(약 25MB)는 GitHub 용량 제한 때문에 올리지 않았습니다.
Google Drive에서 받을 수 있습니다.

| 폴더 | 링크 |
|---|---|
| 기존 조건 데이터 (`data`) | [Google Drive](https://drive.google.com/drive/folders/11DowrabvHBHU5C-AccH4e-vpitHGDbUF) |
| 변동성 조건 데이터 (`data_vol`) | [Google Drive](https://drive.google.com/drive/folders/1Es6sukwKteOjJTZXxynTCum_EwtbZICs) |
| 전체 (`results`, `results_vol` 포함) | [Google Drive](https://drive.google.com/drive/folders/1eXayEevnWjGxjbpDwEJzcUIrPvaZkkkd) |

받은 파일을 노트북의 `DATA_DIR` 경로에 두면 02 노트북을 바로 실행할 수 있습니다.

## 다시 실행하려면
Colab에서 노트북을 열고 런타임 → 모두 실행합니다. 첫 셀이 marcap 주가 데이터 저장소(github.com/FinanceData/marcap)를 내려받습니다.
2026-12-09 기준으로 이 저장소에 접속되지 않아, 지금은 marcap parquet 파일(2014~2026)을 `marcap/data/`에 직접 넣어야 실행됩니다.

## 결과 요약
| | 기존 조건 | 변동성 조건 |
|---|---|---|
| 투매 자리 (중복 제거 후) | 442 | 518 |
| 학습 구간(2022년까지) 표본 | 68,296 | 68,349 |
| 그중 투매 자리 | 259 | 330 |
| 변동성 조건 기준값 | — | 상승 1.539배, 낙폭 0.523배 (1년 변동성 대비) |

