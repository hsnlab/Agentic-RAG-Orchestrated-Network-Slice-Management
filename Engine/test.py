
import pandas as pd

# Input and output files
INPUT_FILE = "iot_flows.csv"
OUTPUT_FILE = "iot_flows_statistics.csv"

def main():
    # Load the dataset
    df = pd.read_csv(INPUT_FILE, low_memory=False)

    # Convert columns to numeric where possible.
    # Invalid values become NaN and are excluded from calculations.
    numeric_df = df.apply(pd.to_numeric, errors="coerce")

    # Exclude columns that contain no valid numerical values
    numeric_df = numeric_df.dropna(axis=1, how="all")

    # Calculate mean and median for each numerical feature
    statistics = pd.DataFrame({
        "Feature": numeric_df.columns,
        "Mean": numeric_df.mean().values,
        "Median": numeric_df.median().values,
        "Valid Count": numeric_df.count().values,
        "Missing Count": numeric_df.isna().sum().values
    })

    # Display the results
    print(f"Dataset shape: {df.shape}")
    print(f"Number of numerical features: {len(numeric_df.columns)}")
    print("\nMean and median of numerical features:\n")
    print(statistics.to_string(index=False))

    # Save the results
    statistics.to_csv(OUTPUT_FILE, index=False)
    print(f"\nStatistics saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()