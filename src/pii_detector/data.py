import pandas as pd

DATASET_REVISION = "02741d9f99a91b8fdcf48f4316a2c73be7a7449a"


def load_data():
    url = (
        f"hf://datasets/roei-ar/AdvPIIBench@{DATASET_REVISION}/"
        "data/train-00000-of-00001.parquet"
    )
    return pd.read_parquet(url)


def clean_data(df):
    df = df.copy()

    # Create the binary target
    df["contains_pii"] = (df["category"] == "positive").astype(int)

    # Remove repeated text
    df = df.drop_duplicates(subset=["llm_input"])

    # Reset the row index
    df = df.reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = load_data()
    print("Original shape:", df.shape)

    cleaned = clean_data(df)
    print("Cleaned shape:", cleaned.shape)

    print("\nTarget counts:")
    print(cleaned["contains_pii"].value_counts())

    print("\nRemaining duplicate text:")
    print(cleaned["llm_input"].duplicated().sum())


def data_fingerprint(df):
    import hashlib

    data = df[["uid", "input_id", "llm_input", "contains_pii"]]
    data = data.sort_values("uid")
    content = data.to_csv(index=False, lineterminator="\n")

    return hashlib.sha256(content.encode("utf-8")).hexdigest()
