import pandas as pd


def standardize_timestamps(
    input_csv: str,
    output_csv: str,
    timestamp_col: str = "Timestamp"
):
    """
    Converts timestamps to YYYY-MM-DD HH:MM:SS format and sorts the dataset.
    Supports both:
        2017-07-03 01:00:02
        03/11/2022 11:00:20 PM
    """

    df = pd.read_csv(input_csv)

    if timestamp_col not in df.columns:
        raise ValueError(f"Column '{timestamp_col}' not found.")

    # First try ISO format
    timestamps = pd.to_datetime(
        df[timestamp_col],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce"
    )

    # Parse remaining rows as dd/mm/yyyy hh:mm:ss AM/PM
    missing = timestamps.isna()
    timestamps.loc[missing] = pd.to_datetime(
        df.loc[missing, timestamp_col],
        format="%d/%m/%Y %I:%M:%S %p",
        errors="coerce"
    )

    if timestamps.isna().any():
        bad_rows = timestamps.isna().sum()
        raise ValueError(f"Failed to parse {bad_rows} timestamp(s).")

    df[timestamp_col] = timestamps

    # Sort chronologically
    df = df.sort_values(timestamp_col).reset_index(drop=True)

    # Convert to desired format
    df[timestamp_col] = df[timestamp_col].dt.strftime("%Y-%m-%d %H:%M:%S")

    df.to_csv(output_csv, index=False)

    print(f"Saved standardized dataset to: {output_csv}")


if __name__ == "__main__":
    standardize_timestamps(
        input_csv="GNN/data_csv/data-20221207.csv",
        output_csv="data-20221207.csv",
        timestamp_col="Timestamp"
    )
