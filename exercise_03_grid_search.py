#!/usr/bin/env python3

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split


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

    param_grid = {
        "max_depth": [1, 5, 10, 15, 20],
        "n_estimators": [1, 10, 50, 100],
    }

    grid_search = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42, n_jobs=1),
        param_grid=param_grid,
        scoring="neg_mean_squared_error",
        cv=5,
        n_jobs=-1,
        return_train_score=True,
    )

    grid_search.fit(X_train, y_train)

    best_estimator = grid_search.best_estimator_
    validation_mse = -grid_search.best_score_
    y_pred = best_estimator.predict(X_test)
    test_mse = mean_squared_error(y_test, y_pred)

    cv_results = pd.DataFrame(grid_search.cv_results_).sort_values(
        by="rank_test_score"
    )

    print("Best estimator:")
    print(best_estimator)
    print()
    print("Best parameters:")
    print(grid_search.best_params_)
    print()
    print("Best validation score (neg_mean_squared_error):")
    print(grid_search.best_score_)
    print()
    print("Best validation MSE:")
    print(validation_mse)
    print()
    print("Grid search cv_results_:")
    print(
        cv_results[
            [
                "param_max_depth",
                "param_n_estimators",
                "mean_test_score",
                "std_test_score",
                "mean_train_score",
                "rank_test_score",
            ]
        ].to_string(index=False)
    )
    print()
    print("Test MSE:")
    print(test_mse)


if __name__ == "__main__":
    main()
