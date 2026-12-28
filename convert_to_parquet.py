import pandas as pd

if __name__ == "__main__":
    print("Reading raw CSVs...")
    train = pd.read_csv(r"C:\Users\miron\.cache\kagglehub\competitions\playground-series-s6e12\train.csv")
    test = pd.read_csv(r"C:\Users\miron\.cache\kagglehub\competitions\playground-series-s6e12\test.csv")

    train.to_parquet("data/train.parquet", index=False)
    test.to_parquet("data/test.parquet", index=False)
    print("Saved train.parquet and test.parquet!")