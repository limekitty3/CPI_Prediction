import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. 그래프 저장 폴더 생성
os.makedirs("graphs", exist_ok=True)

# 2. 분석 결과 불러오기
predictions = pd.read_csv("prediction_results.csv")
comparison = pd.read_csv("before_after_comparison.csv")
evaluation = pd.read_csv("final_model_evaluation.csv")
tuning = pd.read_csv("hyperparameter_tuning_results.csv")

predictions["date"] = pd.to_datetime(predictions["date"])

# 3. 실제 CPI와 예측 CPI 비교
plt.figure(figsize=(12, 6))

plt.plot(
    predictions["date"],
    predictions["Actual_CPI"],
    label="Actual CPI",
    color="black",
    linewidth=2
)

plt.plot(
    predictions["date"],
    predictions["Predicted_CPI"],
    label="Predicted CPI",
    color="royalblue",
    linestyle="--",
    linewidth=1.8
)

plt.title("Actual vs Predicted CPI")
plt.xlabel("Date")
plt.ylabel("Consumer Price Index")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/actual_vs_predicted.png",
    dpi=300
)
plt.close()

# 4. 특성 공학 전후 모델 성능 비교
x = np.arange(len(comparison))
width = 0.35

plt.figure(figsize=(12, 6))

plt.bar(
    x - width / 2,
    comparison["MAE_Before"],
    width,
    label="Before Feature Engineering",
    color="gray"
)

plt.bar(
    x + width / 2,
    comparison["MAE_After"],
    width,
    label="After Feature Engineering",
    color="royalblue"
)

plt.xticks(
    x,
    comparison["Model"],
    rotation=20
)

plt.title("Model Performance Before and After Feature Engineering")
plt.ylabel("Mean Absolute Error")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/before_after_mae.png",
    dpi=300
)
plt.close()

# 5. 최종 모델 성능 비교
plt.figure(figsize=(9, 6))

bars = plt.bar(
    ["Baseline", "CPI Only", "Full Feature"],
    evaluation["MAE"],
    color=["gray", "silver", "royalblue"]
)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.005,
        f"{height:.4f}",
        ha="center"
    )

plt.title("Final Model Performance Comparison")
plt.ylabel("Mean Absolute Error")
plt.ylim(0, evaluation["MAE"].max() * 1.2)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/final_model_comparison.png",
    dpi=300
)
plt.close()

# 6. 예측 오차 분석
predictions["Residual"] = (
    predictions["Actual_CPI"]
    - predictions["Predicted_CPI"]
)

plt.figure(figsize=(12, 5))

plt.plot(
    predictions["date"],
    predictions["Residual"],
    color="royalblue",
    marker="o",
    markersize=3
)

plt.axhline(
    y=0,
    color="black",
    linestyle="--"
)

plt.title("CPI Prediction Residuals")
plt.xlabel("Date")
plt.ylabel("Actual CPI - Predicted CPI")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/prediction_residuals.png",
    dpi=300
)
plt.close()

# 7. 시계열 교차검증 성능 비교
cv_comparison = tuning[["Model", "CV_MAE"]].copy()

cv_baselines = pd.DataFrame({
    "Model": ["Baseline", "CPI Only Regression"],
    "CV_MAE": [
        0.26764651162790687,
        0.2783767525296195
    ]
})

cv_comparison = pd.concat(
    [cv_comparison, cv_baselines],
    ignore_index=True
).sort_values("CV_MAE")

plt.figure(figsize=(10, 6))

plt.barh(
    cv_comparison["Model"],
    cv_comparison["CV_MAE"],
    color="royalblue"
)

plt.gca().invert_yaxis()

plt.title("Time Series Cross-Validation Performance")
plt.xlabel("Cross-Validation MAE")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/cross_validation_comparison.png",
    dpi=300
)
plt.close()

# 8. 시각화 완료 안내
print("===== 모델 성능 시각화 완료 =====")
print("1. actual_vs_predicted.png")
print("2. before_after_mae.png")
print("3. final_model_comparison.png")
print("4. prediction_residuals.png")
print("5. cross_validation_comparison.png")
print("모든 그래프가 graphs 폴더에 저장되었습니다!")
