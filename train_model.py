import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# 1. 데이터 불러오기 및 전처리
df = pd.read_csv("cpi_data.csv")
df["date"] = pd.to_datetime(df["date"], format="%Y-%m")
df = df.sort_values("date").reset_index(drop=True)

# 2. 독립변수와 종속변수 설정
X = df[["Dubai", "Oman", "exchange_rate"]]
y = df["CPI"]

# 3. 시간순으로 학습 데이터와 테스트 데이터 분리
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("===== 데이터 분리 결과 =====")
print("학습 데이터:", len(X_train))
print("테스트 데이터:", len(X_test))

print("학습 기간:",
      df["date"].iloc[0],
      "~", df["date"].iloc[split - 1])

print("테스트 기간:",
      df["date"].iloc[split],
      "~", df["date"].iloc[-1])

# 4. 머신러닝 모델 설정
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    )
}

# 5. 모델 학습 및 성능 평가
print("\n===== 모델 성능 평가 =====")

for name, model in models.items():

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n{name}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

print("\n회귀 모델 학습 완료!")


# 6. 결정트리 및 앙상블 모델 추가
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import AdaBoostRegressor

ensemble_models = {
    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        random_state=42
    ),
    "AdaBoost": AdaBoostRegressor(
        n_estimators=100,
        random_state=42
    )
}

# 7. 기존 회귀 모델과 앙상블 모델 통합
all_models = {**models, **ensemble_models}

# 8. 전체 모델 성능 비교
results = []

for name, model in all_models.items():

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# 9. 모델별 성능 비교표 생성
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE")

print("\n===== 전체 머신러닝 모델 성능 비교 =====")
print(results_df.to_string(index=False))

# 10. 성능 비교 결과 저장
results_df.to_csv(
    "model_comparison.csv",
    index=False
)

print("\n전체 모델 학습 및 성능 비교 완료!")


# 11. 특성 공학: 이전 달 CPI 추가
df["CPI_lag1"] = df["CPI"].shift(1)

df_improved = df.dropna().reset_index(drop=True)

print("\n===== 특성 공학 결과 =====")
print(df_improved[["date", "CPI", "CPI_lag1"]].head())
print("전체 데이터:", len(df_improved))

# 12. 개선된 독립변수와 종속변수 설정
features = ["Dubai", "Oman", "exchange_rate", "CPI_lag1"]

X_improved = df_improved[features]
y_improved = df_improved["CPI"]

# 13. 학습 데이터와 테스트 데이터 분리
# 기존 모델과 동일한 테스트 기간 유지
split_improved = split - 1

X_train_improved = X_improved.iloc[:split_improved]
X_test_improved = X_improved.iloc[split_improved:]

y_train_improved = y_improved.iloc[:split_improved]
y_test_improved = y_improved.iloc[split_improved:]

# 14. 개선된 모델 학습 및 성능 평가
from sklearn.base import clone

improved_results = []

for name, model in all_models.items():

    improved_model = clone(model)

    improved_model.fit(
        X_train_improved,
        y_train_improved
    )

    y_pred = improved_model.predict(X_test_improved)

    improved_results.append({
        "Model": name,
        "MAE": mean_absolute_error(
            y_test_improved, y_pred
        ),
        "RMSE": np.sqrt(mean_squared_error(
            y_test_improved, y_pred
        )),
        "R2": r2_score(y_test_improved, y_pred)
    })

# 15. 단순 예측 모델 평가
baseline_pred = X_test_improved["CPI_lag1"]

improved_results.append({
    "Model": "Baseline (Previous CPI)",
    "MAE": mean_absolute_error(
        y_test_improved, baseline_pred
    ),
    "RMSE": np.sqrt(mean_squared_error(
        y_test_improved, baseline_pred
    )),
    "R2": r2_score(
        y_test_improved, baseline_pred
    )
})

# 16. 개선된 모델 성능 비교
improved_results_df = pd.DataFrame(improved_results)
improved_results_df = improved_results_df.sort_values("MAE")

print("\n===== 개선된 모델 성능 비교 =====")
print(improved_results_df.to_string(index=False))

# 17. 개선 전후 성능 비교
comparison = results_df.merge(
    improved_results_df,
    on="Model",
    suffixes=("_Before", "_After")
)

comparison["MAE_Reduction(%)"] = (
    (comparison["MAE_Before"] - comparison["MAE_After"])
    / comparison["MAE_Before"] * 100
)

print("\n===== 개선 전후 성능 비교 =====")
print(comparison[
    ["Model", "MAE_Before", "MAE_After", "MAE_Reduction(%)"]
].to_string(index=False))

# 18. 분석 결과 저장
improved_results_df.to_csv(
    "improved_model_comparison.csv",
    index=False
)

comparison.to_csv(
    "before_after_comparison.csv",
    index=False
)

print("\n모델 성능 개선 및 비교 완료!")


# 19. 시계열 교차검증 및 하이퍼파라미터 튜닝
from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score

tscv = TimeSeriesSplit(n_splits=5)

param_grids = {
    "Linear Regression": {},

    "Ridge Regression": {
        "ridge__alpha": [0.001, 0.01, 0.1, 1, 10, 100]
    },

    "Decision Tree": {
        "max_depth": [3, 5, 10, None],
        "min_samples_split": [2, 5, 10]
    },

    "Random Forest": {
        "n_estimators": [50, 100, 200],
        "max_depth": [3, 5, 10, None]
    },

    "Gradient Boosting": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.05, 0.1]
    },

    "AdaBoost": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 1.0]
    }
}

# 20. 모델별 최적 하이퍼파라미터 탐색
tuning_results = []
tuned_models = {}

print("\n===== 하이퍼파라미터 튜닝 시작 =====")

for name, model in all_models.items():

    print(f"\n{name} 튜닝 중...")

    grid_search = GridSearchCV(
        estimator=clone(model),
        param_grid=param_grids[name],
        cv=tscv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    grid_search.fit(
        X_train_improved,
        y_train_improved
    )

    tuned_models[name] = grid_search.best_estimator_

    tuning_results.append({
        "Model": name,
        "CV_MAE": -grid_search.best_score_,
        "Best_Parameters": str(grid_search.best_params_)
    })

    print("최적 파라미터:", grid_search.best_params_)
    print("교차검증 MAE:", -grid_search.best_score_)

# 21. 이전 달 CPI만 사용하는 선형회귀 비교
lag_only_scores = cross_val_score(
    LinearRegression(),
    X_train_improved[["CPI_lag1"]],
    y_train_improved,
    cv=tscv,
    scoring="neg_mean_absolute_error"
)

print("\n===== 이전 달 CPI 단독 모델 =====")
print("교차검증 MAE:", -lag_only_scores.mean())

# 22. 단순 예측 모델의 교차검증 성능
baseline_cv_errors = []

for train_idx, val_idx in tscv.split(X_train_improved):

    baseline_val = X_train_improved.iloc[val_idx]["CPI_lag1"]
    actual_val = y_train_improved.iloc[val_idx]

    baseline_cv_errors.append(
        mean_absolute_error(actual_val, baseline_val)
    )

print("\n===== Baseline 교차검증 결과 =====")
print("교차검증 MAE:", np.mean(baseline_cv_errors))

# 23. 튜닝 결과 비교 및 저장
tuning_results_df = pd.DataFrame(tuning_results)
tuning_results_df = tuning_results_df.sort_values("CV_MAE")

print("\n===== 최종 교차검증 성능 비교 =====")
print(tuning_results_df.to_string(index=False))

tuning_results_df.to_csv(
    "hyperparameter_tuning_results.csv",
    index=False
)

best_model_name = tuning_results_df.iloc[0]["Model"]

print("\n교차검증 기준 최우수 모델:", best_model_name)
print("\n하이퍼파라미터 튜닝 완료!")


# 24. 이전 달 CPI 단독 모델의 테스트 성능 평가
lag_only_model = LinearRegression()

lag_only_model.fit(
    X_train_improved[["CPI_lag1"]],
    y_train_improved
)

lag_only_pred = lag_only_model.predict(
    X_test_improved[["CPI_lag1"]]
)

# 25. 최종 서비스용 모델 선정
final_model_name = best_model_name
final_model = tuned_models[final_model_name]

final_pred = final_model.predict(X_test_improved)

# 26. 최종 모델 성능 비교
final_results = []

predictions = {
    "Baseline": baseline_pred,
    "CPI Only Regression": lag_only_pred,
    "Full Feature Regression": final_pred
}

for name, pred in predictions.items():

    final_results.append({
        "Model": name,
        "MAE": mean_absolute_error(
            y_test_improved, pred
        ),
        "RMSE": np.sqrt(mean_squared_error(
            y_test_improved, pred
        )),
        "R2": r2_score(
            y_test_improved, pred
        )
    })

final_results_df = pd.DataFrame(final_results)

print("\n===== 최종 모델 성능 비교 =====")
print(final_results_df.to_string(index=False))

final_results_df.to_csv(
    "final_model_evaluation.csv",
    index=False
)

# 27. 실제값 및 예측값 저장
prediction_df = pd.DataFrame({
    "date": df_improved["date"].iloc[
        split_improved:
    ].to_numpy(),
    "Actual_CPI": y_test_improved.to_numpy(),
    "Predicted_CPI": final_pred,
    "Baseline_CPI": baseline_pred.to_numpy(),
    "Lag_Only_CPI": lag_only_pred
})

prediction_df.to_csv(
    "prediction_results.csv",
    index=False
)

# 28. 서비스용 모델 전체 데이터 재학습
service_model = clone(final_model)

service_model.fit(
    X_improved,
    y_improved
)

# 29. 회귀계수 확인
print("\n===== 최종 서비스 모델 =====")
print("모델 이름:", final_model_name)

if hasattr(service_model, "coef_"):

    coefficient_df = pd.DataFrame({
        "Feature": features,
        "Coefficient": service_model.coef_
    })

    print("\n===== 독립변수별 회귀계수 =====")
    print(coefficient_df.to_string(index=False))
    print("절편:", service_model.intercept_)

    coefficient_df.to_csv(
        "model_coefficients.csv",
        index=False
    )

# 30. 최종 모델 저장
import joblib

joblib.dump(
    service_model,
    "cpi_model.joblib"
)

print("\n최종 모델 저장 완료!")
print("파일 이름: cpi_model.joblib")
print("전체 머신러닝 학습 과정 완료!")
