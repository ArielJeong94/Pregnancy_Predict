# 🫄🏻 Pregnancy Predict — 난임 환자 임신 성공 확률 예측

> 난임 시술 환자의 임상 데이터를 기반으로 **임신 성공 확률**을 예측하는 이진 분류 프로젝트
> (AI Healthcare 해커톤 · 6조 · 평가지표 **ROC-AUC**)

📓 **실험 디자인 · 결과 상세 기록(Notion):** [Pregnancy Prediction 실험 로그](https://app.notion.com/p/Pregnancy-Prediction-34fa687bc3d980ce941ceb2c9363b73c)

---

## 🏆 모델 실험별 성능 추이

![모델 실험별 성능 추이](assets/experiment_performance.png)

> 9종 이상의 실험을 진행했지만, **가장 단순한 튜닝 CatBoost(Public 0.7401)** 를
> 복잡한 앙상블/잔차/분기 구조가 끝내 넘어서지 못한 **`0.739` 벽**이 이 프로젝트의 핵심 서사다.
> (위 그래프는 `submissions/`의 Public LB 점수와 Notion 실험 로그의 OOF AUC를 정리한 것 —
> 재생성: `python assets/make_perf_chart.py`)

| 단계 | 실험 | Public LB AUC | 결과 요약 |
|------|------|:---:|------|
| 1 | **CatBoost v1 (baseline)** | **0.7401** | 튜닝 없는 베이스라인이 최고 점수 |
| 2 | CatBoost Tuned (Optuna+Grid) | 0.7400 | 튜닝으로도 baseline 초과 실패 |
| 3 | + 파생변수 (with features) | 0.7399 | OOF는 소폭↑, LB는 정체 |
| 4 | + AutoEncoder Latent | 0.7398 | 비지도 표현 학습 피처 추가 |
| 5 | Residual Learning | 0.7395 | 2-stage 잔차 교정, 이득 +0.00001 |
| 6 | SMOTE | 0.7395 | **오버샘플링이 오히려 성능 하락** |
| 7 | Multi-Stream Stacking v2 | 0.7385 | 이종 모델 3-스트림 + 메타모델 |
| 8 | DI/IVF Split | 0.7214 | 시술 유형 분기 — DI 서브셋에서 급락 |
| 9 | v2 Meta Ensemble | 0.73994 | 최종 메타 앙상블 |

---

## 🧪 모델 실험별 세부 내용 (실험 디자인)

> 모든 실험은 **80/20 Hold-out 으로 튜닝 → 전체 데이터 5-Fold StratifiedKFold 재학습 → OOF AUC 평가**
> 의 동일한 검증 프로토콜을 따랐다. (`SEED=42`, `eval_metric="AUC"`, early stopping)

### ① CatBoost Baseline & 하이퍼파라미터 튜닝
- **무엇을 바꿨나:** 베이스라인 CatBoost에 `auto_class_weights="Balanced"` 도입(클래스 불균형 완화) → Optuna + GridSearch 2단계 튜닝.
- **튜닝 전략:** Optuna(TPE Sampler + `MedianPruner`, `n_trials=100`)로 광역 탐색 후, Optuna best ±1 단계로 `depth·learning_rate·l2_leaf_reg`만 GridSearch(최대 27조합). Optuna Val AUC vs GridSearch Val AUC 비교 후 높은 쪽 자동 선택.
- **탐색 공간:** `learning_rate` 0.03~0.07(log), `depth` 5~7, `l2_leaf_reg` 2~5, `bagging_temperature` 0~0.5, `border_count` 96~160.
- **최적 파라미터(260425):** `lr=0.0421`, `depth=7`, `l2=3.06`, `bagging_temp=0.437`, `border_count=140`.
- **결과:** OOF AUC **0.73993 ± 0.0019** (baseline LB 0.7401 대비 정체).

### ② 파생변수 / 피처엔지니어링
- **무엇을 바꿨나:** `특정 시술 유형`을 13개 `proc_*` 이진 컬럼으로 분화, 시술 이력 기반 비율 피처(`과거임신성공률`, `feat_embryo_transfer_rate`, `배아활용률` 등), 교차 피처(`장기시도_배란자극없음`, `난관질환_IVF없음`) 추가.
- **노이즈 제거:** RFECV / 오류분석 기반으로 설명력 없는 피처 정리(예: `착상 전 유전 검사/진단 사용 여부`, `남성·여성·부부 부 불임 원인`).

### ③ AutoEncoder Latent (멀티 스트림 앙상블)
- **무엇을 바꿨나:** 환자 데이터를 Stream A(일반 피처) / Stream B(`proc_*` 시술 분화 피처)로 분리. AutoEncoder로 비지도 latent 16차원을 추출해 CatBoost 피처로 추가.
- **구성:** 비이진 선별 36 + AE Latent 16 = **52 피처**(범주형 11, 수치형 41).
- **결과:** OOF AUC **0.73929 ± 0.00179**.

### ④ Residual Learning (잔차 학습)
- **무엇을 바꿨나:** Stage1 CatBoost OOF 예측의 **잔차(실제−예측)** 를 Stage2 LightGBM Regressor가 학습. 입력은 기존 피처 + `s1_pred`.
- **결합:** `final = clip(S1 + α·S2, 0.001, 0.999)`, α는 0~1을 0.05 단위 그리드로 OOF AUC 기준 탐색.
- **결과:** 0.73947 → 0.73948 (**+0.00001**, 사실상 무이득).

### ⑤ SMOTE / 불균형 처리
- **무엇을 바꿨나:** SMOTENC 변형 5종(A~E)과 `scale_pos_weight` 비교.
- **결과:** 최고 SMOTE(A) OOF 0.73949 로 무처리 대비 개선 없음 → **결론: SMOTE는 AUC를 오히려 낮춤.** 비용민감 가중치(`Balanced`)가 더 안정적.

### ⑥ Multi-Stream 이종 스태킹 v2
- **무엇을 바꿨나:** "모델보다 데이터 구조"에 맞춰 피처를 3개 스트림으로 분리해 이종 학습 후 메타모델로 결합.
  - **Stream 2** FN/FP 패턴 피처(6) → **XGBoost**
  - **Stream 3** 이진/(-1,0,1) 피처(~45) → **Self-Attention Transformer** (`nhead=4`, `n_layers=2`, 각 피처를 token으로)
  - **Stream 4** 수치형/범주형 → **CatBoost**
  - **Meta** OOF(2,3,4) + 불확실성 피처 → **LightGBM** (반드시 OOF만 사용)
- **관찰:** Stream3–Stream4 상관 0.597로 높아 앙상블 이득 제한 → 잔차 타깃·피처 마스킹·diversity loss로 다양성 확보 시도.

### ⑦ DI/IVF 분기 학습
- **무엇을 바꿨나:** 시술 유형으로 데이터를 분기. **DI**(정자/배란 중심) → CatBoost, **IVF**(배아/이식 중심) → LightGBM. 각 Optuna `n_trials=30`, 5-Fold, SHAP 해석.
- **결과:** DI OOF 0.6866 / IVF OOF 0.7256 / 결합 **0.7214** → DI 서브셋이 작고 노이즈가 많아 분기가 오히려 손해.

---

## 🌱 새롭게 배우고 성장한 점

1. **"복잡함 ≠ 성능"을 체감.** 멀티스트림 스태킹, 잔차 학습, DI/IVF 분기 등 정교한 구조가 단순 튜닝 CatBoost(0.74)를 넘지 못했다. **견고한 베이스라인 + 좋은 피처 + 올바른 CV** 가 화려한 아키텍처보다 강력하다는 것을 데이터로 확인했다.
2. **불균형 처리에 대한 통념 교정.** SMOTE가 항상 정답이 아니며(오히려 AUC↓), `auto_class_weights="Balanced"`·`scale_pos_weight` 같은 비용민감 학습이 더 안정적임을 **실험으로 검증**했다.
3. **Data Leakage 방지 설계.** 모든 전처리 통계를 train에서만 추정해 `fill_stats.json`으로 영속화하고, 메타모델은 OOF 예측만 사용. 대회 규정 준수가 모델링의 전제 조건임을 내면화했다.
4. **재현 가능한 튜닝 파이프라인.** Optuna(TPE+MedianPruner) 광역 탐색 → GridSearch 국소 탐색 → 80/20 Hold-out 평가 → 전체 5-Fold 재학습으로 이어지는 일관된 루틴을 만들었다.
5. **오류 기반 피처엔지니어링 & XAI.** FP/FN 오예측을 분석해 노이즈 피처를 제거하고 교차 피처를 설계했으며, SHAP로 모델 판단 근거를 해석했다.
6. **앙상블의 다양성이 핵심.** 스트림 간 예측 상관이 높으면(0.597) 앙상블 이득이 작다는 것을 확인하고, 잔차 타깃·피처 마스킹·diversity loss로 다양성을 확보하는 방법을 학습했다.
7. **도메인 이해의 양면성.** DI/IVF 시술 메커니즘 차이를 모델에 반영하는 시도는 가치 있었지만, 데이터가 작은 서브셋에서는 분기가 독이 될 수 있다는 trade-off를 배웠다.

---

## 📊 데이터셋 개요

| 구분 | 파일 | 행(Rows) | 컬럼(Cols) | 설명 |
|------|------|-----------|------------|------|
| 학습 데이터 | `train.csv` | 256,351 | 69 | 피처 67개 + ID + 타깃 |
| 평가 데이터 | `test.csv` | 90,067 | 68 | 피처 67개 + ID |
| 제출 양식 | `sample_submission.csv` | 90,067 | 2 | ID + probability |

**타깃:** `임신 성공 여부` — 성공 `1` (66,228 · 25.8%) / 실패 `0` (190,123 · 74.2%)
⚠️ 음성(실패) 샘플이 양성 대비 약 2.9배 — **클래스 불균형** 주의

**피처 구성(67개):** ① 시술 기본정보(4) ② 불임 원인(17) ③ 시술 이력(9) ④ 배아 관련 수치(14) ⑤ 난자·정자 정보(8) ⑥ 시술 관련 날짜(5). 전체 컬럼 설명은 `Data/raw/데이터 명세.xlsx` 참고.

---

## 📁 프로젝트 구조

```
PREGNANCY_PREDICT/
├── Data/                  # raw / preprocessed 데이터 (gitignore — 대회 제공 데이터)
├── notebooks/             # EDA · 전처리 · 모델링 실험 노트북
│   ├── 전처리 & 파생변수 관련/
│   └── 베이스/
├── models/                # 학습된 모델 · OOF/Test 예측 (gitignore)
├── outputs/               # 시각화 결과 · fill_stats.json (gitignore)
├── submissions/           # 버전별 제출 파일 (gitignore)
├── assets/                # README용 그래프
├── README.md
└── requirements.txt
```

> 📌 **데이터 파이프라인:** `Data/raw` → (전처리 노트북) → `Data/preprocessed/*.csv` →
> (모델 노트북) → `models/*.{cbm,txt,pt}` + `*_oof.npy`/`*_test.npy` →
> (앙상블 노트북) → `submissions/<model>_auc<score>_<date>.csv`
> 단계는 함수 호출이 아니라 디스크의 파일로 느슨하게 연결된다.

---

## ⚙️ 환경 설정

```bash
pip install -r requirements.txt
```

노트북은 **Google Colab** 환경(Drive 마운트)을 기준으로 작성되었다. 로컬 실행 시 각 노트북 상단의
`drive.mount(...)` / `!pip install` 셀을 제거하고 `BASE_DIR`을 저장소 루트로 바꾼다.

---

## 🚦 대회 규정 — Data Leakage 금지 (적발 시 실격)

**허용:** train 통계 기반 test 전처리 · 행 단위 독립 파생변수 · 논문 공개 사전학습 모델
**금지:** `LabelEncoder/StandardScaler.fit(test)` · test 통계로 결측치 보간 · 외부 데이터 · test를 학습에 직접 활용(준지도 등)
