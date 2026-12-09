# 투매 이후 60거래일의 주가 경로 생성

DATA303 Team 1. 조건부 VAE로 투매 이후 60거래일 주가 경로 500개를 생성하고, +30% 도달 확률과 저점을 계산합니다.

## 구성

```
.
├── ipynb/              최종 노트북 (01 데이터, 02 학습·생성·평가)
├── data_prep/          데이터셋 생성 기록, 설정별 학습 결과
├── 변동성 조건 실험/     필터 비교, point_in_time/ (시험·저점 보정·모의매매)
├── real_run/           새 투매 자리 예측, walk_forward/ (순차 검증), 시세 스냅샷
├── 요약/               요약 PDF, 시각자료, 한계와 보완 계획
└── requirements.txt
```

## 실행

### Colab

1. `ipynb/01_data_prep.ipynb` → `dataset.npz`, `meta.csv`
2. `ipynb/02_cvae_train.ipynb` (`DECODER = "REVERT"`, `HIT_LOSS = True`)

데이터: [기존 조건](https://drive.google.com/drive/folders/11DowrabvHBHU5C-AccH4e-vpitHGDbUF) · [변동성 조건](https://drive.google.com/drive/folders/1Es6sukwKteOjJTZXxynTCum_EwtbZICs) · [전체](https://drive.google.com/drive/folders/1eXayEevnWjGxjbpDwEJzcUIrPvaZkkkd)

### 비교 실험, 시험 평가

```bash
# 루트에 data-20261206*/data/, data_vol-20261206*/data_vol/, 01_data_prep_변동성조건_최종.ipynb 필요
pip install -r "변동성 조건 실험/requirements.txt"
python "변동성 조건 실험/run_experiment.py"
python "변동성 조건 실험/point_in_time/run_all.py"
```

### 새 투매 자리 예측 (Windows)

```bash
pip install -r requirements.txt
python real_run/run_daily.py --date 2026-11-12 --cached-only
```

## 결과

2024년 이후 시험, 투매 84건 (실제 +30% 도달 34.5%)

| 모델 | Brier ↓ |
|---|---|
| 기준선 (과거 도달률 20%) | 0.246 |
| 로지스틱 회귀 | 0.241 |
| 조건부 VAE (REVERT) | 0.286 |

- 80% 생성 범위 포함률: 65.1% (기준 80%)
- 저점 예상선 이탈, 보정 전 → 후: 26 → 10건 (기준 약 8건)

## 데이터

- 종목 시세: [FinanceData/marcap](https://github.com/FinanceData/marcap)
- 코스피 지수: `real_run/index/`

## 부록

### A. 도달 확률 손실 λ의 연도별 효과

2021–2023 순차 검증 (해마다 그 이전 자료로만 학습), Brier ↓

| 검증 연도 | 투매 자리 | 실제 도달률 | λ=0 | λ=5 | λ=20 | 로지스틱 회귀 |
|---|---|---|---|---|---|---|
| 2021 | 18 | 22% | 0.144 | 0.147 | 0.160 | 0.142 |
| 2022 | 37 | 22% | 0.324 | 0.288 | 0.247 | 0.174 |
| 2023 | 14 | 14% | 0.177 | 0.165 | 0.179 | 0.170 |
| 합계 | 69 | 20% | 0.248 | 0.226 | 0.211 | 0.165 |

### B. 디코더

| 디코더 | 출력 | 경로 생성 방식 | 시험 비교 |
|---|---|---|---|
| DIRECT | 60일 × 3채널 값 | 경로를 직접 출력 (강의 예제 방식) | 공통 84건 점수 없음 |
| RW | 추세 μ, 변동성 σ | 매일 같은 추세 + 잡음 | 공통 84건 점수 없음 |
| REVERT | ρ, κ, σ | 낙폭의 ρ배 수준으로 κ 속도로 회귀 + 잡음 | 최종 모델 (λ=20) |

특징 17개(VOL17, `rally_z`·`dd_z` 추가): 공통 시험 85건 Brier 0.325, AUC 0.50

### C. 재현 순서

| 순서 | 파일 | 작업 | 산출물 |
|---|---|---|---|
| 1 | `ipynb/01_data_prep.ipynb` | 시세 수집, 수정주가 보정, 유니버스, 조건 15개, 투매 규칙, 시간 분할 | `dataset.npz`, `meta.csv` |
| 2 | `ipynb/02_cvae_train.ipynb` | 조건부 VAE 학습, 경로 생성, 매매 계획, 평가 | 모델 `.pt`, 결과 `json`, 그림 |
| 3 | `변동성 조건 실험/run_experiment.py` | ABS15·VOL15·VOL17 학습과 비교 | `results/` |
| 4 | `변동성 조건 실험/point_in_time/run_all.py` | 시험 후보 확정, 저점 보정, 모의매매 | `point_in_time/results/` |
| 5 | `real_run/run_daily.py` | 저장된 모델로 투매 자리 탐지, 경로 500개 생성 | `real_run/daily_forecasts/` |
