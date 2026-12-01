import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# 1. 학습된 머신러닝 모델 불러오기
BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "cpi_model.joblib"
DATA_FILE = BASE_DIR / "cpi_data.csv"

model = None
data = None


def load_resources():
    global model, data

    missing_files = [
        path.name
        for path in (MODEL_FILE, DATA_FILE)
        if not path.is_file()
    ]

    if missing_files:
        print(
            "[오류] 필요한 파일을 찾을 수 없습니다: "
            + ", ".join(missing_files)
        )
        print(
            "프로젝트 폴더에 모델 파일과 데이터 파일이 있는지 "
            "확인해 주세요."
        )
        return False

    model = joblib.load(MODEL_FILE)
    data = pd.read_csv(DATA_FILE)
    return True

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

    if model is None:
        print("[오류] 학습된 모델이 로드되지 않았습니다.")
        return None

    input_data = pd.DataFrame(
        [[dubai, oman, exchange_rate, previous_cpi]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    if not validate_finite_values({"모델 예측값": prediction}):
        return None

    return prediction


def validate_finite_values(values):
    invalid_values = []

    for name, value in values.items():
        try:
            is_finite = np.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            is_finite = False

        if not is_finite:
            invalid_values.append(name)

    if invalid_values:
        print(
            "[오류] 계산 결과가 유한한 숫자가 아닙니다: "
            + ", ".join(invalid_values)
        )
        return False

    return True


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

    if predicted_cpi is None:
        return

    change = predicted_cpi - previous_cpi

    change_rate = (
        change / previous_cpi
    ) * 100

    if not validate_finite_values({
        "전월 대비 변화량": change,
        "전월 대비 변화율": change_rate,
    }):
        return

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


# 9. 변동률 입력 및 예외 처리
def get_change_rate(message):

    while True:

        try:
            rate = float(input(message))

            if not np.isfinite(rate) or rate <= -100:
                print("변동률은 -100%보다 커야 합니다.")
                continue

            return rate

        except ValueError:
            print("숫자만 입력해 주세요.")


# 10. 국제유가 변동 시뮬레이션
def oil_simulation():

    print("\n===== 국제유가 변동 시뮬레이션 =====")

    dubai, oman, exchange_rate, previous_cpi = (
        get_user_inputs()
    )

    oil_change = get_change_rate(
        "국제유가 변동률(%): "
    )

    # 기존 조건에서 CPI 예측
    original_prediction = predict_cpi(
        dubai,
        oman,
        exchange_rate,
        previous_cpi
    )

    if original_prediction is None:
        return

    # 국제유가 변동 적용
    new_dubai = dubai * (1 + oil_change / 100)
    new_oman = oman * (1 + oil_change / 100)

    if not validate_finite_values({
        "변동 후 두바이유": new_dubai,
        "변동 후 오만유": new_oman,
    }):
        return

    # 기존 조건의 데이터 범위 확인
    check_input_range(
        dubai,
        oman,
        exchange_rate,
        previous_cpi
    )

    # 변동 후 데이터 범위 확인
    check_input_range(
        new_dubai,
        new_oman,
        exchange_rate,
        previous_cpi
    )

    # 변동 후 CPI 예측
    new_prediction = predict_cpi(
        new_dubai,
        new_oman,
        exchange_rate,
        previous_cpi
    )

    if new_prediction is None:
        return

    difference = new_prediction - original_prediction

    if not validate_finite_values({"예측 CPI 변화량": difference}):
        return

    print("\n===== 국제유가 시뮬레이션 결과 =====")

    print(f"국제유가 변동률: {oil_change:+.2f}%")

    print(
        f"두바이유: ${dubai:.2f} -> "
        f"${new_dubai:.2f}"
    )

    print(
        f"오만유: ${oman:.2f} -> "
        f"${new_oman:.2f}"
    )

    print(f"원/달러 환율: {exchange_rate:,.2f}원 (고정)")
    print(f"이전 달 CPI: {previous_cpi:.3f} (고정)")

    print(f"\n기존 예측 CPI: {original_prediction:.3f}")
    print(f"변동 후 예측 CPI: {new_prediction:.3f}")
    print(f"예측 CPI 변화: {difference:+.3f}p")

    print("\n※ 두바이유와 오만유에 동일한 변동률을 적용합니다.")
    print("※ 환율과 이전 달 CPI는 일정하다고 가정합니다.")
    print("※ 2024년 5월까지의 데이터로 학습된 모델입니다.")
    print("※ 실제 경제적 인과관계를 의미하지 않습니다.")

# 11. 환율 변동 시뮬레이션
def exchange_simulation():

    print("\n===== 환율 변동 시뮬레이션 =====")

    dubai, oman, exchange_rate, previous_cpi = (
        get_user_inputs()
    )

    exchange_change = get_change_rate(
        "원/달러 환율 변동률(%): "
    )

    # 기존 조건에서 CPI 예측
    original_prediction = predict_cpi(
        dubai,
        oman,
        exchange_rate,
        previous_cpi
    )

    if original_prediction is None:
        return

    # 환율 변동 적용
    new_exchange_rate = (
        exchange_rate * (1 + exchange_change / 100)
    )

    if not validate_finite_values({
        "변동 후 원/달러 환율": new_exchange_rate,
    }):
        return

    # 기존 조건의 데이터 범위 확인
    check_input_range(
        dubai,
        oman,
        exchange_rate,
        previous_cpi
    )

    # 변동 후 데이터 범위 확인
    check_input_range(
        dubai,
        oman,
        new_exchange_rate,
        previous_cpi
    )

    # 변동 후 CPI 예측
    new_prediction = predict_cpi(
        dubai,
        oman,
        new_exchange_rate,
        previous_cpi
    )

    if new_prediction is None:
        return

    difference = new_prediction - original_prediction

    if not validate_finite_values({"예측 CPI 변화량": difference}):
        return

    print("\n===== 환율 시뮬레이션 결과 =====")

    print(f"환율 변동률: {exchange_change:+.2f}%")

    print(
        f"원/달러 환율: {exchange_rate:,.2f}원 -> "
        f"{new_exchange_rate:,.2f}원"
    )

    print(f"두바이유: ${dubai:.2f} (고정)")
    print(f"오만유: ${oman:.2f} (고정)")
    print(f"이전 달 CPI: {previous_cpi:.3f} (고정)")

    if exchange_change > 0:
        print("환율 상승: 원화 가치 하락")

    elif exchange_change < 0:
        print("환율 하락: 원화 가치 상승")

    else:
        print("환율 변동 없음")

    print(f"\n기존 예측 CPI: {original_prediction:.3f}")
    print(f"변동 후 예측 CPI: {new_prediction:.3f}")
    print(f"예측 CPI 변화: {difference:+.3f}p")

    print("\n※ 국제유가와 이전 달 CPI는 일정하다고 가정합니다.")
    print("※ 2024년 5월까지의 데이터로 학습된 모델입니다.")
    print("※ 실제 경제적 인과관계를 의미하지 않습니다.")


# 12. 통합 서비스 메뉴
def main():

    if not load_resources():
        return

    while True:

        print("\n" + "=" * 50)
        print("CPI Prediction Service")
        print("머신러닝 기반 소비자물가지수 예측 서비스")
        print("=" * 50)

        print("1. 소비자물가지수 예측")
        print("2. 국제유가 변동 시뮬레이션")
        print("3. 환율 변동 시뮬레이션")
        print("4. 프로그램 종료")

        print("-" * 50)

        choice = input(
            "원하는 기능의 번호를 입력하세요 (1~4): "
        ).strip()

        if choice == "1":
            prediction_service()

        elif choice == "2":
            oil_simulation()

        elif choice == "3":
            exchange_simulation()

        elif choice == "4":
            print("\n서비스를 이용해 주셔서 감사합니다.")
            print("프로그램을 종료합니다.")
            break

        else:
            print("\n잘못된 입력입니다.")
            print("1부터 4까지의 번호를 입력해 주세요.")
            continue

        input("\n메인 메뉴로 돌아가려면 Enter를 누르세요.")


# 13. 프로그램 실행
if __name__ == "__main__":
    main()

