# Deep Learning — 미세먼지(PM10) 예측

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/Library-pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/Library-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/Model-TensorFlow%20%2F%20Keras-FF6F00?logo=tensorflow&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

대기오염 측정 데이터로 **1시간 뒤 미세먼지(PM10) 농도를 예측**하는 프로젝트입니다.
단순 선형회귀 베이스라인에서 시작해, 이상치·결측 처리와 정규화를 거쳐 Keras 회귀 모델로 개선하는
과정을 Jupyter 노트북에 그대로 남겼고, 같은 내용을 정리한 발표 자료(19장)가 함께 들어 있습니다.

| 실험 | 입력 특성 | 정규화 | 모델 | R² (test) |
| --- | --- | --- | --- | --- |
| 베이스라인 | PM10 | 없음 | LinearRegression | 0.474 |
| 이상치 제거 후 | PM10 | 없음 | LinearRegression | 0.860 |
| 딥러닝 ① | PM10 | z-score | Dense 1–8–8–1 | 0.855 |
| 딥러닝 ② | PM10, PM25, SO2, O3, NO2, CO | MinMax | Dense 6–8–8–8–1 | 0.865 |
| 딥러닝 ③ | PM10, SO2, O3, NO2, CO | MinMax | Dense 20–16–12–8–1 | 0.855 |

> 위 값은 노트북에 저장된 실행 결과입니다. 평가 방식과 한계는 [모델과 결과](#모델과-결과)에 정리했습니다.

---

## 목차

1. [저장소 구성](#저장소-구성)
2. [데이터](#데이터)
3. [문제 정의](#문제-정의)
4. [전처리](#전처리)
5. [모델과 결과](#모델과-결과)
6. [사용 기술](#사용-기술)
7. [실행 방법](#실행-방법)
8. [배운 점과 다음 단계](#배운-점과-다음-단계)
9. [발표 자료](#발표-자료)

---

## 저장소 구성

| 파일 | 설명 |
| --- | --- |
| `Dust Deep Learning Project.ipynb` | 본 실습. 2013~2017년 측정 자료 중 **지산동** 측정소 데이터로 1시간 후 PM10 예측 |
| `Deep+Learning.ipynb` | 초안 실습. 서울 대기질 CSV를 합쳐 **강남구** 데이터로 단순 선형회귀부터 시험 |
| `Deep_Learning.pdf` | 발표 자료 PDF (19페이지) |
| `제목을-입력해주세요_-2.pptx` | 발표 자료 원본 (19장) |

---

## 데이터

대기오염 측정 자료(측정소·자치구별 연도별 CSV)를 사용했습니다.

- **초안 실습 (`Deep+Learning.ipynb`)**: `1.csv` ~ `5.csv`(euc-kr)를 이어 붙여 사용. `구분`이 자치구·평균으로 된
  서울 지역 대기질 자료이며, 컬럼은 `일시`, `구분`, `미세먼지(PM10)`, `초미세먼지(PM25)`, `초미세먼지(PM2.5)`.
- **본 실습 (`Dust Deep Learning Project.ipynb`)**: `2013.csv` ~ `2017.csv`(EUC_KR)를 연도별로 읽어,
  `측정소명`이 `지산동`인 행만 추려 사용. 사용한 컬럼은 `측정소명`, `PM10`, `PM25`, `SO2`, `O3`, `NO2`, `CO`.

> **CSV 원본은 저장소에 포함되어 있지 않습니다.** 노트북을 그대로 실행하려면 같은 파일 이름으로
> 데이터를 준비해야 합니다. (파일이 없으면 첫 데이터 로딩 셀에서 멈춥니다.)

---

## 문제 정의

- **입력**: 현재 시점의 대기 지표 (PM10, 또는 PM10·PM25·SO2·O3·NO2·CO)
- **출력**: 1시간 뒤의 PM10 농도
- **문제 유형**: 회귀
- **평가지표**: R²(test), RMSE, 학습 손실은 MSE

---

## 전처리

1. **결과 컬럼 만들기**: `shift(-1)`로 다음 시점의 PM10(·PM25) 값을 붙이고, 값이 비는 마지막 행을 제거했습니다.
2. **이상치·결측 제거**: PM10이 400 이상이거나 0인 행을 제거하고, PM25와 SO2·O3·NO2·CO에도 같은 기준을 적용했습니다.
   (측정값 0은 결측으로 판단)
3. **분포 확인**: 지표별 scatter·boxplot을 그려 제거 전후 분포를 비교했고, CO는 값의 흐름이 이상해
   **센서 고장으로 추정**했습니다.
4. **정규화**: z-score(평균·표준편차)와 MinMax(최소·최대) 두 방식을 각각 실험했습니다.

`Deep+Learning.ipynb`에서는 평균 대체(`SimpleImputer`)와 표준화(`StandardScaler`)를 적용한 뒤
같은 구조의 선형회귀를 먼저 시험해, 회귀선이 데이터를 따라가지 못하는 것을 확인하고 이상치 제거의 필요성을 정리했습니다.

---

## 모델과 결과

| # | 입력 특성 | 정규화 | 모델 구조 | 학습 설정 | R² (test) |
| --- | --- | --- | --- | --- | --- |
| 1 | PM10 | 없음 | LinearRegression | — | 0.474 |
| 2 | PM10 | 없음 | LinearRegression | 이상치 제거 후 | 0.860 (RMSE ≈ 1.48) |
| 3 | PM10 | z-score | Dense(1) → 8 → 8 → 1, relu | Adam(0.001), MSE, 100 epochs, EarlyStopping(patience=10, val_loss) | 0.855 |
| 4 | PM10, PM25, SO2, O3, NO2, CO | MinMax | Dense(6) → 8 → 8 → 8 → 1, relu | Adam(0.001), MSE, 100 epochs, EarlyStopping(patience=10, val_loss) | 0.865 |
| 5 | PM10, SO2, O3, NO2, CO | MinMax | Dense(20) → 16 → 12 → 8 → 1, relu | Adam(0.001), MSE, 100 epochs, EarlyStopping(patience=10, val_loss) | 0.855 |

**결과 해석**

- 이상치와 0값을 걷어내는 것만으로 선형회귀 성능이 0.474 → 0.860으로 크게 올라갔습니다.
  이 데이터에서는 모델보다 **전처리**가 성능을 좌우했습니다.
- 특성을 PM10 하나에서 6개로 늘려도 R²는 0.855~0.865 구간에 머물렀습니다.
  현재 시점의 농도가 다음 시점을 강하게 설명하기 때문에, 다른 지표를 더하는 것만으로는 개선 폭이 작았습니다.
- 세 딥러닝 모델의 차이는 0.01 수준으로, 이 규모의 데이터에서는 구조를 키우는 것보다
  시간 특성(요일·계절·시간대)이나 과거 이력(lag)을 넣는 편이 유효해 보입니다.

**한계**

- 단일 측정소의 시계열을 `train_test_split(random_state=5)`로 무작위 분할해 평가했습니다.
  시간 순서를 지킨 분할(뒤 구간을 검증으로 두는 방식)이나 시계열 교차검증이 아니라서,
  실제 예측 성능은 이 수치보다 낮게 나올 수 있습니다.
- R²는 정규화된 값을 되돌리지 않은 상태로 계산한 셀도 있어, 단위가 섞여 있습니다. 모델 간 비교용으로만 보는 것이 안전합니다.

---

## 사용 기술

- **Python**, **Jupyter Notebook**
- **pandas**, **NumPy** — CSV 로딩, 결측·이상치 처리, `shift` 기반 결과 컬럼 생성
- **scikit-learn** — `train_test_split`, `LinearRegression`, `StandardScaler`, `SimpleImputer`, `mean_squared_error`
- **TensorFlow / Keras** — `Sequential`, `Dense`, `Adam`, `EarlyStopping`
- **matplotlib** — 시계열 그래프, scatter, boxplot 시각화

---

## 실행 방법

1. Jupyter Notebook 또는 Google Colab에서 노트북을 엽니다.
2. 노트북과 같은 폴더에 데이터 CSV를 둡니다.
   - `Dust Deep Learning Project.ipynb` → `2013.csv` ~ `2017.csv` (EUC_KR)
   - `Deep+Learning.ipynb` → `1.csv` ~ `5.csv` (euc-kr)
3. 필요한 패키지를 설치합니다.

   ```bash
   pip install numpy pandas scikit-learn matplotlib tensorflow jupyter
   ```

4. 셀을 위에서부터 순서대로 실행합니다.

> 두 노트북은 실험 과정을 가감 없이 남긴 기록입니다. 일부 셀은 앞에서 만든 변수(`JSDong_drop` 등)에 의존하므로
> 중간부터 실행하면 오류가 납니다.

---

## 배운 점과 다음 단계

- 모델을 바꾸기 전에 **데이터를 먼저 의심하기**: 0값·센서 이상치는 선형회귀 결과를 완전히 망가뜨렸고,
  제거 후 같은 모델이 두 배 가까이 좋아졌습니다.
- 시각화로 원인 찾기: 시계열 그래프와 boxplot으로 이상 구간과 고장 난 지표(CO)를 눈으로 확인하고 처리 기준을 정했습니다.
- 다음 단계로는 ① 시간 순서를 지킨 검증, ② 시간·요일·계절과 lag 특성 추가, ③ LSTM·GRU 같은 시계열 모델,
  ④ 여러 측정소를 함께 쓰는 모델을 시도해 볼 수 있습니다.

---

## 발표 자료

<details>
<summary>발표 자료(PPT) 슬라이드 보기 (19장)</summary>

<br>

![deep1](https://github.com/user-attachments/assets/7f51236f-6a16-4d61-a837-efe145376f77)
![deep2](https://github.com/user-attachments/assets/6beb0aa1-9549-49f4-9102-44d942a17854)
![deep3](https://github.com/user-attachments/assets/988ed5dd-a520-4bf4-b337-34ea8370a6a7)
![deep4](https://github.com/user-attachments/assets/b3ae5395-cf2e-4ef8-b2ab-e9e348d889ed)
![deep5](https://github.com/user-attachments/assets/7825fd24-726b-4fe0-91b0-4d68ae10298c)
![deep6](https://github.com/user-attachments/assets/09201ef8-35ba-4024-b931-2007c4f92c76)
![deep7](https://github.com/user-attachments/assets/c24d29fd-8f8e-4eff-92f3-b49ef2770616)
![deep8](https://github.com/user-attachments/assets/3cd4b624-428b-41bc-8aac-606e3a6750bf)
![deep9](https://github.com/user-attachments/assets/df5b5116-322c-4be2-86a5-41f0387745d0)
![deep10](https://github.com/user-attachments/assets/16e3ed1d-d3f4-43e3-be3f-4cecd2d9f42d)
![deep11](https://github.com/user-attachments/assets/ab963849-740a-4e30-ab5e-b22648f0fee5)
![deep12](https://github.com/user-attachments/assets/f6f5d679-cbae-4f72-a24d-57b417759a02)
![deep13](https://github.com/user-attachments/assets/26778f8f-98a6-499b-9213-13f627ea2428)
![deep14](https://github.com/user-attachments/assets/99a11d9b-5f60-4c95-8f77-823190258a76)
![deep15](https://github.com/user-attachments/assets/5d494c01-50da-418e-a726-a90110712c0f)
![deep16](https://github.com/user-attachments/assets/f807e34e-f859-4fa9-9ead-d498eced723a)
![deep17](https://github.com/user-attachments/assets/c6822000-55bb-4219-8d9e-6c9ce2fe0072)
![deep18](https://github.com/user-attachments/assets/e326811b-59ca-4fff-9a8c-7d728fe3ac39)
![deep19](https://github.com/user-attachments/assets/88de0b0e-80a4-4277-bbb1-42978349ca44)

</details>
