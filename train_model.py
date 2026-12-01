from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "cpi_data.csv"
REQUIRED_COLUMNS = ["date", "Dubai", "Oman", "exchange_rate", "CPI"]
NUMERIC_COLUMNS = ["Dubai", "Oman", "exchange_rate", "CPI"]
FEATURES = ["Dubai", "Oman", "exchange_rate", "CPI_lag1"]
MINIMUM_DATA_ROWS = 9


def load_and_validate_data(data_path=DATA_FILE):
    """Load monthly CPI data and validate it before training."""
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {data_path}")

    df = pd.read_csv(data_path)

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            "필수 컬럼이 없습니다: " + ", ".join(missing_columns)
        )

    missing_values = df[REQUIRED_COLUMNS].isna().sum()
    columns_with_missing_values = missing_values[missing_values > 0]
    if not columns_with_missing_values.empty:
        details = ", ".join(
            f"{column}({count}개)"
            for column, count in columns_with_missing_values.items()
        )
        raise ValueError(f"필수 데이터에 결측치가 있습니다: {details}")

    try:
        df["date"] = pd.to_datetime(
            df["date"],
            format="%Y-%m",
            errors="raise",
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "date 컬럼은 YYYY-MM 형식의 월별 날짜여야 합니다."
        ) from exc

    if df["date"].isna().any():
        raise ValueError("date 컬럼에 유효하지 않은 날짜가 있습니다.")

    for column in NUMERIC_COLUMNS:
        try:
            df[column] = pd.to_numeric(df[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{column} 컬럼에는 숫자만 포함되어야 합니다."
            ) from exc

        if not np.isfinite(df[column].to_numpy(dtype=float)).all():
            raise ValueError(
                f"{column} 컬럼에 유한하지 않은 숫자가 있습니다."
            )

    if len(df) < MINIMUM_DATA_ROWS:
        raise ValueError(
            f"학습 데이터는 최소 {MINIMUM_DATA_ROWS}개 월이 필요합니다. "
            f"현재 데이터: {len(df)}개 월"
        )

    months = df["date"].dt.to_period("M")
    duplicated_months = months[months.duplicated(keep=False)].unique()
    if len(duplicated_months) > 0:
        duplicate_list = ", ".join(str(month) for month in duplicated_months)
        raise ValueError(f"중복된 월이 있습니다: {duplicate_list}")

    df = df.sort_values("date").reset_index(drop=True)
    observed_months = df["date"].dt.to_period("M")
    expected_months = pd.period_range(
        start=observed_months.iloc[0],
        end=observed_months.iloc[-1],
        freq="M",
    )
    missing_months = expected_months.difference(observed_months)
    if len(missing_months) > 0:
        missing_list = ", ".join(str(month) for month in missing_months)
        raise ValueError(f"누락된 월이 있습니다: {missing_list}")

    return df


def create_models():
    """Create the existing model set used for comparison and tuning."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0),
        ),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            random_state=42,
        ),
        "AdaBoost": AdaBoostRegressor(
            n_estimators=100,
            random_state=42,
        ),
    }


def create_param_grids():
    """Return the existing hyperparameter search ranges."""
    return {
        "Linear Regression": {},
        "Ridge Regression": {
            "ridge__alpha": [0.001, 0.01, 0.1, 1, 10, 100]
        },
        "Decision Tree": {
            "max_depth": [3, 5, 10, None],
            "min_samples_split": [2, 5, 10],
        },
        "Random Forest": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 10, None],
        },
        "Gradient Boosting": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.05, 0.1],
        },
        "AdaBoost": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 1.0],
        },
    }


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


def run_training(data_path=DATA_FILE, output_dir=BASE_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and validate the source data.
    df = load_and_validate_data(data_path)

    # Split the original data in chronological order.
    X = df[["Dubai", "Oman", "exchange_rate"]]
    y = df["CPI"]
    split = int(len(df) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    print("===== 데이터 분리 결과 =====")
    print("학습 데이터:", len(X_train))
    print("테스트 데이터:", len(X_test))
    print(
        "학습 기간:",
        df["date"].iloc[0],
        "~",
        df["date"].iloc[split - 1],
    )
    print(
        "테스트 기간:",
        df["date"].iloc[split],
        "~",
        df["date"].iloc[-1],
    )

    # Compare the original feature set using the chronological holdout.
    all_models = create_models()
    print("\n===== 모델 성능 평가 =====")
    for name, model in all_models.items():
        model.fit(X_train, y_train)
        metrics = calculate_metrics(y_test, model.predict(X_test))
        print(f"\n{name}")
        print(f"MAE: {metrics['MAE']:.4f}")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"R2 Score: {metrics['R2']:.4f}")
    print("\n회귀 모델 학습 완료!")

    results = []
    for name, model in all_models.items():
        model.fit(X_train, y_train)
        metrics = calculate_metrics(y_test, model.predict(X_test))
        results.append({"Model": name, **metrics})

    results_df = pd.DataFrame(results).sort_values("MAE")
    print("\n===== 전체 머신러닝 모델 성능 비교 =====")
    print(results_df.to_string(index=False))
    results_df.to_csv(output_dir / "model_comparison.csv", index=False)
    print("\n전체 모델 학습 및 성능 비교 완료!")

    # Add the previous month's CPI and preserve the original holdout dates.
    df["CPI_lag1"] = df["CPI"].shift(1)
    df_improved = df.dropna().reset_index(drop=True)

    print("\n===== 특성 공학 결과 =====")
    print(df_improved[["date", "CPI", "CPI_lag1"]].head())
    print("전체 데이터:", len(df_improved))

    X_improved = df_improved[FEATURES]
    y_improved = df_improved["CPI"]
    split_improved = split - 1

    X_train_improved = X_improved.iloc[:split_improved]
    X_test_improved = X_improved.iloc[split_improved:]
    y_train_improved = y_improved.iloc[:split_improved]
    y_test_improved = y_improved.iloc[split_improved:]

    improved_results = []
    for name, model in all_models.items():
        improved_model = clone(model)
        improved_model.fit(X_train_improved, y_train_improved)
        metrics = calculate_metrics(
            y_test_improved,
            improved_model.predict(X_test_improved),
        )
        improved_results.append({"Model": name, **metrics})

    baseline_pred = X_test_improved["CPI_lag1"]
    improved_results.append({
        "Model": "Baseline (Previous CPI)",
        **calculate_metrics(y_test_improved, baseline_pred),
    })

    improved_results_df = pd.DataFrame(improved_results).sort_values("MAE")
    print("\n===== 개선된 모델 성능 비교 =====")
    print(improved_results_df.to_string(index=False))

    comparison = results_df.merge(
        improved_results_df,
        on="Model",
        suffixes=("_Before", "_After"),
    )
    comparison["MAE_Reduction(%)"] = (
        (comparison["MAE_Before"] - comparison["MAE_After"])
        / comparison["MAE_Before"]
        * 100
    )
    print("\n===== 개선 전후 성능 비교 =====")
    print(
        comparison[
            ["Model", "MAE_Before", "MAE_After", "MAE_Reduction(%)"]
        ].to_string(index=False)
    )

    improved_results_df.to_csv(
        output_dir / "improved_model_comparison.csv",
        index=False,
    )
    comparison.to_csv(
        output_dir / "before_after_comparison.csv",
        index=False,
    )
    print("\n모델 성능 개선 및 비교 완료!")

    # Tune models with the same five-fold time-series cross-validation.
    tscv = TimeSeriesSplit(n_splits=5)
    param_grids = create_param_grids()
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
            n_jobs=-1,
        )
        grid_search.fit(X_train_improved, y_train_improved)
        tuned_models[name] = grid_search.best_estimator_
        tuning_results.append({
            "Model": name,
            "CV_MAE": -grid_search.best_score_,
            "Best_Parameters": str(grid_search.best_params_),
        })
        print("최적 파라미터:", grid_search.best_params_)
        print("교차검증 MAE:", -grid_search.best_score_)

    lag_only_scores = cross_val_score(
        LinearRegression(),
        X_train_improved[["CPI_lag1"]],
        y_train_improved,
        cv=tscv,
        scoring="neg_mean_absolute_error",
    )
    print("\n===== 이전 달 CPI 단독 모델 =====")
    print("교차검증 MAE:", -lag_only_scores.mean())

    baseline_cv_errors = []
    for _, val_idx in tscv.split(X_train_improved):
        baseline_val = X_train_improved.iloc[val_idx]["CPI_lag1"]
        actual_val = y_train_improved.iloc[val_idx]
        baseline_cv_errors.append(
            mean_absolute_error(actual_val, baseline_val)
        )
    print("\n===== Baseline 교차검증 결과 =====")
    print("교차검증 MAE:", np.mean(baseline_cv_errors))

    tuning_results_df = pd.DataFrame(tuning_results).sort_values("CV_MAE")
    print("\n===== 최종 교차검증 성능 비교 =====")
    print(tuning_results_df.to_string(index=False))
    tuning_results_df.to_csv(
        output_dir / "hyperparameter_tuning_results.csv",
        index=False,
    )

    best_model_name = tuning_results_df.iloc[0]["Model"]
    print("\n교차검증 기준 최우수 모델:", best_model_name)
    print("\n하이퍼파라미터 튜닝 완료!")

    # Evaluate the tuned full-feature model against the existing baselines.
    lag_only_model = LinearRegression()
    lag_only_model.fit(
        X_train_improved[["CPI_lag1"]],
        y_train_improved,
    )
    lag_only_pred = lag_only_model.predict(
        X_test_improved[["CPI_lag1"]]
    )

    final_model_name = best_model_name
    final_model = tuned_models[final_model_name]
    final_pred = final_model.predict(X_test_improved)

    predictions = {
        "Baseline": baseline_pred,
        "CPI Only Regression": lag_only_pred,
        "Full Feature Regression": final_pred,
    }
    final_results = [
        {"Model": name, **calculate_metrics(y_test_improved, pred)}
        for name, pred in predictions.items()
    ]
    final_results_df = pd.DataFrame(final_results)
    print("\n===== 최종 모델 성능 비교 =====")
    print(
        "Full Feature Regression에 선정된 모델:",
        final_model_name,
    )
    print(final_results_df.to_string(index=False))
    final_results_df.to_csv(
        output_dir / "final_model_evaluation.csv",
        index=False,
    )

    prediction_df = pd.DataFrame({
        "date": df_improved["date"].iloc[split_improved:].to_numpy(),
        "Actual_CPI": y_test_improved.to_numpy(),
        "Predicted_CPI": final_pred,
        "Baseline_CPI": baseline_pred.to_numpy(),
        "Lag_Only_CPI": lag_only_pred,
    })
    prediction_df.to_csv(
        output_dir / "prediction_results.csv",
        index=False,
    )

    # Refit the selected model on all available data for the service.
    service_model = clone(final_model)
    service_model.fit(X_improved, y_improved)

    print("\n===== 최종 서비스 모델 =====")
    print("모델 이름:", final_model_name)
    if hasattr(service_model, "coef_"):
        coefficient_df = pd.DataFrame({
            "Feature": FEATURES,
            "Coefficient": service_model.coef_,
        })
        print("\n===== 독립변수별 회귀계수 =====")
        print(coefficient_df.to_string(index=False))
        print("절편:", service_model.intercept_)
        coefficient_df.to_csv(
            output_dir / "model_coefficients.csv",
            index=False,
        )

    joblib.dump(service_model, output_dir / "cpi_model.joblib")
    print("\n최종 모델 저장 완료!")
    print("파일 이름:", output_dir / "cpi_model.joblib")
    print("전체 머신러닝 학습 과정 완료!")


def main():
    run_training()


if __name__ == "__main__":
    main()
