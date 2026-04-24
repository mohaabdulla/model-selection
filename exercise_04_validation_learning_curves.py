#!/usr/bin/env python3

import argparse
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import learning_curve, validation_curve


def plot_validation_curve(
    X: np.ndarray,
    y: np.ndarray,
    param_range: np.ndarray,
    cv: int,
    n_estimators: int,
    output_path: str,
) -> None:

    train_scores, test_scores = validation_curve(
        RandomForestClassifier(
            n_estimators=n_estimators, random_state=42, n_jobs=1
        ),
        X,
        y,
        param_name="max_depth",
        param_range=param_range,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    test_mean = test_scores.mean(axis=1)
    test_std = test_scores.std(axis=1)

    plt.figure(figsize=(10, 6))
    plt.title("Validation Curve for RandomForestClassifier")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.plot(param_range, train_mean, label="Training score", color="tab:blue")
    plt.plot(param_range, test_mean, label="Validation score", color="tab:orange")
    plt.fill_between(
        param_range,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.2,
        color="tab:blue",
    )
    plt.fill_between(
        param_range,
        test_mean - test_std,
        test_mean + test_std,
        alpha=0.2,
        color="tab:orange",
    )
    plt.xticks(param_range)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_learning_curve_figure(
    X: np.ndarray,
    y: np.ndarray,
    cv: int,
    n_estimators: int,
    train_sizes: np.ndarray,
    output_path: str,
) -> None:
    estimator = RandomForestClassifier(
        max_depth=12,
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=1,
    )

    train_sizes, train_scores, test_scores, fit_times, _ = learning_curve(
        estimator,
        X,
        y,
        cv=cv,
        n_jobs=-1,
        train_sizes=train_sizes,
        return_times=True,
        scoring="accuracy",
    )

    train_scores_mean = train_scores.mean(axis=1)
    train_scores_std = train_scores.std(axis=1)
    test_scores_mean = test_scores.mean(axis=1)
    test_scores_std = test_scores.std(axis=1)
    fit_times_mean = fit_times.mean(axis=1)
    fit_times_std = fit_times.std(axis=1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].set_title("Learning Curve")
    axes[0].set_xlabel("Training examples")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid()
    axes[0].fill_between(
        train_sizes,
        train_scores_mean - train_scores_std,
        train_scores_mean + train_scores_std,
        alpha=0.2,
        color="tab:blue",
    )
    axes[0].fill_between(
        train_sizes,
        test_scores_mean - test_scores_std,
        test_scores_mean + test_scores_std,
        alpha=0.2,
        color="tab:orange",
    )
    axes[0].plot(train_sizes, train_scores_mean, "o-", color="tab:blue", label="Train")
    axes[0].plot(
        train_sizes,
        test_scores_mean,
        "o-",
        color="tab:orange",
        label="Cross-validation",
    )
    axes[0].legend(loc="best")

    axes[1].set_title("Scalability of the Model")
    axes[1].set_xlabel("Training examples")
    axes[1].set_ylabel("Fit times (s)")
    axes[1].grid()
    axes[1].fill_between(
        train_sizes,
        fit_times_mean - fit_times_std,
        fit_times_mean + fit_times_std,
        alpha=0.2,
        color="tab:green",
    )
    axes[1].plot(train_sizes, fit_times_mean, "o-", color="tab:green")

    axes[2].set_title("Performance of the Model")
    axes[2].set_xlabel("Fit times (s)")
    axes[2].set_ylabel("Accuracy")
    axes[2].grid()
    axes[2].plot(fit_times_mean, test_scores_mean, "o-", color="tab:red")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot validation and learning curves for a random forest classifier."
    )
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--features", type=int, default=30)
    parser.add_argument("--informative", type=int, default=10)
    parser.add_argument("--flip-y", type=float, default=0.2)
    parser.add_argument("--rf-estimators", type=int, default=100)
    parser.add_argument("--validation-cv", type=int, default=5)
    parser.add_argument("--learning-cv", type=int, default=10)
    parser.add_argument("--max-depth-stop", type=int, default=20)
    parser.add_argument("--train-size-points", type=int, default=5)
    parser.add_argument("--validation-output", default="validation_curve.png")
    parser.add_argument("--learning-output", default="learning_curve.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    X, y = make_classification(
        n_samples=args.samples,
        n_features=args.features,
        n_informative=args.informative,
        flip_y=args.flip_y,
        random_state=42,
    )

    param_range = np.arange(1, args.max_depth_stop + 1)
    train_sizes = np.linspace(0.1, 1.0, args.train_size_points)

    plot_validation_curve(
        X,
        y,
        param_range=param_range,
        cv=args.validation_cv,
        n_estimators=args.rf_estimators,
        output_path=args.validation_output,
    )
    plot_learning_curve_figure(
        X,
        y,
        cv=args.learning_cv,
        n_estimators=args.rf_estimators,
        train_sizes=train_sizes,
        output_path=args.learning_output,
    )

    print(f"Saved {args.validation_output}")
    print(f"Saved {args.learning_output}")


if __name__ == "__main__":
    main()
