import pandas as pd

# 1. 데이터 불러오기
df = pd.read_csv("cpi_data.csv")

# 2. 데이터 미리보기
print("===== 데이터 미리보기 =====")
print(df.head())

# 3. 데이터 크기 확인
print("\n===== 데이터 크기 =====")
print(df.shape)

# 4. 데이터 기본 정보 확인
print("\n===== 데이터 기본 정보 =====")
df.info()

# 5. 결측치 확인
print("\n===== 결측치 확인 =====")
print(df.isnull().sum())

# 6. 기초 통계량 확인
print("\n===== 기초 통계량 =====")
print(df.describe())
# 7. 데이터 전처리
df["date"] = pd.to_datetime(df["date"], format="%Y-%m")
df = df.sort_values("date").reset_index(drop=True)

# 8. 중복 데이터 확인
print("\n===== 중복 데이터 확인 =====")
print("중복 행 개수:", df.duplicated().sum())
print("중복 날짜 개수:", df["date"].duplicated().sum())

# 9. 데이터 기간 확인
print("\n===== 데이터 기간 =====")
print("시작 날짜:", df["date"].min())
print("종료 날짜:", df["date"].max())

# 10. 월별 데이터 연속성 확인
expected_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="MS"
)

missing_dates = expected_dates.difference(df["date"])
print("누락된 월 개수:", len(missing_dates))

# 11. 전처리 완료
print("\n데이터 전처리 완료!")
# 12. 데이터 시각화
import matplotlib.pyplot as plt
import os

# 그래프 저장 폴더 생성
os.makedirs("graphs", exist_ok=True)

# 그래프 기본 설정
fig, axes = plt.subplots(3, 1, figsize=(12, 12))

# 국제유가 변화
axes[0].plot(df["date"], df["Dubai"], label="Dubai")
axes[0].plot(df["date"], df["Oman"], label="Oman")
axes[0].set_title("International Oil Prices")
axes[0].set_ylabel("USD per barrel")
axes[0].legend()
axes[0].grid(alpha=0.3)

# 환율 변화
axes[1].plot(df["date"], df["exchange_rate"], color="green")
axes[1].set_title("KRW/USD Exchange Rate")
axes[1].set_ylabel("KRW per USD")
axes[1].grid(alpha=0.3)

# 소비자물가지수 변화
axes[2].plot(df["date"], df["CPI"], color="red")
axes[2].set_title("Consumer Price Index")
axes[2].set_ylabel("CPI")
axes[2].set_xlabel("Year")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("graphs/time_series.png", dpi=300)
plt.show()

print("시계열 그래프 생성 완료!")


# 13. 상관관계 분석
import seaborn as sns

# 수치형 변수 선택
numeric_df = df[["Dubai", "Oman", "exchange_rate", "CPI"]]

# 피어슨 상관계수 계산
correlation = numeric_df.corr()

print("\n===== 상관관계 분석 =====")
print(correlation.round(3))

# 상관관계 히트맵 생성
plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=0.5
)

plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("graphs/correlation_heatmap.png", dpi=300)
plt.show()

print("상관관계 분석 완료!")
