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
