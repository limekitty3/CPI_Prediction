import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# 1. 학습된 머신러닝 모델 불러오기
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "cpi_model.joblib"
)

# 2. 학습에 사용된 데이터 불러오기
data = pd.read_csv(
    BASE_DIR / "cpi_data.csv"
)

# 3. 입력 변수 설정
features = [
    "Dubai",
    "Oman",
    "exchange_rate",
    "CPI_lag1"
]

# 4. 숫자 입력 및 예외 처리
def get_positive_number(message):

    while True:

        try:
            value = float(input(message))

            if not np.isfinite(value) or value <= 0:
                print("0보다 큰 유효한 숫자를 입력하세요.")
                continue

            return value

        except ValueError:
            print("숫자만 입력해 주세요.")


# 5. 사용자 입력값 받기
def get_user_inputs():

    dubai = get_positive_number(
        "두바이유 가격($/배럴): "
    )

    oman = get_positive_number(
        "오만유 가격($/배럴): "
    )

    exchange_rate = get_positive_number(
        "원/달러 환율(원): "
    )

    previous_cpi = get_positive_number(
        "이전 달 소비자물가지수: "
    )

    return dubai, oman, exchange_rate, previous_cpi


# 6. CPI 예측 함수
def predict_cpi(
    dubai,
    oman,
    exchange_rate,
    previous_cpi
):

    input_data = pd.DataFrame(
        [[dubai, oman, exchange_rate, previous_cpi]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    return prediction


# 7. 학습 데이터 범위 확인
def check_input_range(
    dubai,
    oman,
    exchange_rate,
    previous_cpi
):

    values = {
        "Dubai": dubai,
        "Oman": oman,
        "exchange_rate": exchange_rate,
        "CPI": previous_cpi
    }

    for name, value in values.items():

        minimum = data[name].min()
        maximum = data[name].max()

        if value < minimum or value > maximum:

            print(
                f"[주의] {name} 입력값이 "
                "기존 데이터 범위를 벗어났습니다."
            )

            print(
                f"기존 범위: "
                f"{minimum:.2f} ~ {maximum:.2f}"
            )


# 8. 소비자물가지수 예측 서비스
def prediction_service():

    print("\n===== 소비자물가지수 예측 =====")

    dubai, oman, exchange_rate, previous_cpi = (
        get_user_inputs()
    )

    check_input_range(
        dubai,
        oman,
        exchange_rate,
        previous_cpi
    )

    predicted_cpi = predict_cpi(
        dubai,
        oman,
        exchange_rate,
        previous_cpi
    )

    change = predicted_cpi - previous_cpi

    change_rate = (
        change / previous_cpi
    ) * 100

    print("\n===== CPI 예측 결과 =====")

    print(f"두바이유: ${dubai:.2f}")
    print(f"오만유: ${oman:.2f}")
    print(f"원/달러 환율: {exchange_rate:,.2f}원")

    print(f"\n이전 달 CPI: {previous_cpi:.3f}")
    print(f"Baseline 예측값: {previous_cpi:.3f}")
    print(f"머신러닝 예측 CPI: {predicted_cpi:.3f}")

    print(f"전월 대비 변화: {change:+.3f}p")
    print(f"전월 대비 변화율: {change_rate:+.3f}%")

    print("\n※ 2024년 5월까지의 데이터로 학습된 모델입니다.")
    print("※ 예측값은 실제 물가지수와 다를 수 있습니다.")
    print("※ 입력한 당월 유가와 환율을 전제로 한 예측입니다.")


# 9. 프로그램 실행
if __name__ == "__main__":

    print("=" * 50)
    print("CPI Prediction Service")
    print("머신러닝 기반 소비자물가지수 예측 서비스")
    print("=" * 50)

    prediction_service()
