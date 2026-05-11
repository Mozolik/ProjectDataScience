import argparse
import json
import joblib
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Predict customer churn probability")
    parser.add_argument("--model", default="models/churn_model.pkl")
    parser.add_argument("--json", required=True, help="Customer data as JSON string")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    features = bundle["features"]

    customer = json.loads(args.json)
    X = pd.DataFrame([customer])
    X = X.reindex(columns=features)

    probability = float(model.predict_proba(X)[0][1])
    prediction = int(probability >= 0.5)

    print(json.dumps({
        "churn_probability": round(probability, 4),
        "prediction": prediction,
        "result": "Клієнт має високу ймовірність відтоку" if prediction == 1 else "Клієнт має низьку ймовірність відтоку"
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
