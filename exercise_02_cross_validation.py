#!/usr/bin/env python3

from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    housing = fetch_california_housing()
    X, y = housing["data"], housing["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.1,
        shuffle=True,
        random_state=43,
    )

    _ = (X_test, y_test)

    pipeline = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("lr", LinearRegression()),
    ]
    pipe = Pipeline(pipeline)

    cv_results = cross_validate(pipe, X_train, y_train, cv=10)

    scores = cv_results["test_score"]

    print("Scores on validation sets:")
    print(scores)
    print()
    print("Mean of scores on validation sets:")
    print(scores.mean())
    print()
    print("Standard deviation of scores on validation sets:")
    print(scores.std())


if __name__ == "__main__":
    main()
