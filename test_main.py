import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import main


class FakeModel:
    def __init__(self):
        self.inputs = []

    def predict(self, input_data):
        self.inputs.append(input_data.copy())
        row = input_data.iloc[0]
        prediction = (
            row["CPI_lag1"]
            + row["Dubai"] * 0.01
            + row["Oman"] * 0.01
            + row["exchange_rate"] * 0.001
        )
        return np.array([prediction])


class NonFiniteModel:
    def predict(self, input_data):
        return np.full(len(input_data), np.nan)


class MainServiceTests(unittest.TestCase):
    def setUp(self):
        self.fake_model = FakeModel()
        self.model_patcher = patch.object(main, "model", self.fake_model)
        self.data_patcher = patch.object(
            main,
            "data",
            pd.DataFrame({
                "Dubai": [10.0, 150.0],
                "Oman": [10.0, 150.0],
                "exchange_rate": [800.0, 1500.0],
                "CPI": [50.0, 150.0],
            }),
        )
        self.model_patcher.start()
        self.data_patcher.start()

    def tearDown(self):
        self.model_patcher.stop()
        self.data_patcher.stop()

    def test_cpi_prediction_service(self):
        output = io.StringIO()
        with patch.object(
            main, "get_user_inputs", return_value=(80.0, 81.0, 1300.0, 100.0)
        ), patch.object(main, "check_input_range"), redirect_stdout(output):
            main.prediction_service()

        self.assertIn("머신러닝 예측 CPI: 102.910", output.getvalue())
        self.assertEqual(
            list(self.fake_model.inputs[0].columns),
            ["Dubai", "Oman", "exchange_rate", "CPI_lag1"],
        )

    def test_oil_price_simulation(self):
        output = io.StringIO()
        with patch.object(
            main, "get_user_inputs", return_value=(80.0, 81.0, 1300.0, 100.0)
        ), patch.object(main, "get_change_rate", return_value=10.0), patch.object(
            main, "check_input_range"
        ), redirect_stdout(output):
            main.oil_simulation()

        self.assertIn("$80.00 -> $88.00", output.getvalue())
        self.assertIn("$81.00 -> $89.10", output.getvalue())
        self.assertEqual(len(self.fake_model.inputs), 2)

    def test_exchange_rate_simulation(self):
        output = io.StringIO()
        with patch.object(
            main, "get_user_inputs", return_value=(80.0, 81.0, 1300.0, 100.0)
        ), patch.object(main, "get_change_rate", return_value=5.0), patch.object(
            main, "check_input_range"
        ), redirect_stdout(output):
            main.exchange_simulation()

        self.assertIn("1,300.00원 -> 1,365.00원", output.getvalue())
        self.assertIn("환율 상승: 원화 가치 하락", output.getvalue())
        self.assertEqual(len(self.fake_model.inputs), 2)

    def test_invalid_positive_number_inputs_are_rejected(self):
        output = io.StringIO()
        with patch(
            "builtins.input",
            side_effect=["abc", "nan", "inf", "0", "12.5"],
        ), redirect_stdout(output):
            value = main.get_positive_number("값: ")

        self.assertEqual(value, 12.5)
        self.assertIn("숫자만 입력해 주세요.", output.getvalue())
        self.assertIn("0보다 큰 유효한 숫자를 입력하세요.", output.getvalue())

    def test_invalid_change_rates_are_rejected(self):
        output = io.StringIO()
        with patch(
            "builtins.input",
            side_effect=["abc", "-100", "inf", "5"],
        ), redirect_stdout(output):
            value = main.get_change_rate("변동률: ")

        self.assertEqual(value, 5.0)
        self.assertIn("변동률은 -100%보다 커야 합니다.", output.getvalue())

    def test_oil_simulation_reports_non_finite_derived_prices(self):
        output = io.StringIO()
        with patch.object(
            main,
            "get_user_inputs",
            return_value=(1e308, 81.0, 1300.0, 100.0),
        ), patch.object(main, "get_change_rate", return_value=1e308), patch.object(
            main, "check_input_range"
        ), redirect_stdout(output):
            main.oil_simulation()

        self.assertIn("변동 후 두바이유", output.getvalue())
        self.assertEqual(len(self.fake_model.inputs), 1)

    def test_exchange_simulation_reports_non_finite_derived_rate(self):
        output = io.StringIO()
        with patch.object(
            main,
            "get_user_inputs",
            return_value=(80.0, 81.0, 1e308, 100.0),
        ), patch.object(main, "get_change_rate", return_value=1e308), patch.object(
            main, "check_input_range"
        ), redirect_stdout(output):
            main.exchange_simulation()

        self.assertIn("변동 후 원/달러 환율", output.getvalue())
        self.assertEqual(len(self.fake_model.inputs), 1)

    def test_non_finite_model_prediction_is_reported(self):
        output = io.StringIO()
        main.model = NonFiniteModel()
        with patch.object(
            main, "get_user_inputs", return_value=(80.0, 81.0, 1300.0, 100.0)
        ), patch.object(main, "check_input_range"), redirect_stdout(output):
            main.prediction_service()

        self.assertIn("모델 예측값", output.getvalue())
        self.assertNotIn("머신러닝 예측 CPI:", output.getvalue())

    def test_menu_exit(self):
        output = io.StringIO()
        with patch.object(main, "load_resources", return_value=True), patch(
            "builtins.input", return_value="4"
        ), redirect_stdout(output):
            main.main()

        self.assertIn("프로그램을 종료합니다.", output.getvalue())

    def test_missing_model_file_has_user_friendly_message(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                main, "MODEL_FILE", Path(directory) / "missing-model.joblib"
            ), patch.object(
                main, "DATA_FILE", Path(directory) / "cpi_data.csv"
            ), redirect_stdout(output):
                main.main()

        self.assertIn("필요한 파일을 찾을 수 없습니다", output.getvalue())
        self.assertIn("missing-model.joblib", output.getvalue())

    def test_missing_data_file_has_user_friendly_message(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.joblib"
            joblib.dump(self.fake_model, model_path)
            with patch.object(main, "MODEL_FILE", model_path), patch.object(
                main, "DATA_FILE", Path(directory) / "missing-data.csv"
            ), redirect_stdout(output):
                main.main()

        self.assertIn("필요한 파일을 찾을 수 없습니다", output.getvalue())
        self.assertIn("missing-data.csv", output.getvalue())


if __name__ == "__main__":
    unittest.main()
