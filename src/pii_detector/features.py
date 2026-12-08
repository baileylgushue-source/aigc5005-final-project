FEATURES = ["llm_input"]
TARGET = "contains_pii"
GROUP = "input_id"

EXCLUDED = ["uid", "category", "attack_target", "pii_spans"]


def get_features_target(df):
    X = df[FEATURES[0]]
    y = df[TARGET]

    return X, y
