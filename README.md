# Model Selection Exercises

This repository contains runnable solutions for the advanced model selection
exercise set:

- `exercise_01_kfold.py`
- `exercise_02_cross_validation.py`
- `exercise_03_grid_search.py`
- `exercise_04_validation_learning_curves.py`

## Environment

Create the requested virtual environment and install dependencies:

```bash
python3 -m venv ex00
source ex00/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```bash
python exercise_01_kfold.py
python exercise_02_cross_validation.py
python exercise_03_grid_search.py
python exercise_04_validation_learning_curves.py
```

`exercise_04_validation_learning_curves.py` saves:

- `validation_curve.png`
- `learning_curve.png`

The last two exercises are computationally heavier than the first ones.

For a faster smoke test of exercise 4, you can override the defaults:

```bash
python exercise_04_validation_learning_curves.py \
  --samples 5000 \
  --rf-estimators 20 \
  --validation-cv 3 \
  --learning-cv 3 \
  --max-depth-stop 8 \
  --train-size-points 3
```
