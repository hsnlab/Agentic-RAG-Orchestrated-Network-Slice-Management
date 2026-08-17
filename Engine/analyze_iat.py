from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

csv_path = BASE_DIR / "iot_flows.csv"

df = pd.read_csv(csv_path)

for col in ["Flow IAT Mean", "Flow IAT Std"]:
    print("\n" + "=" * 60)
    print(col)
    print("=" * 60)

    print(
        df[col].describe(
            percentiles=[
                0.01,
                0.05,
                0.25,
                0.50,
                0.75,
                0.95,
                0.99
            ]
        )
    )

    print("\nQuantiles:")

    print(
        df[col].quantile(
            [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
        )
    )