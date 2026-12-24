# Predator

AI Lab university project (BS CS 5-A). Predicts whether an online shopping session ends in a purchase (UCI Online Shoppers Purchasing Intention dataset) and explains which features drive the prediction.

## Stack

Python 3.15+ (deps in `pyproject.toml`, locked in `uv.lock`; `uv sync`), pandas, scikit-learn, XGBoost (benchmark only), matplotlib/seaborn, joblib, Streamlit, pytest. No deep learning, no synthetic data.

## Layout

- `predator/` the package: `style.py`, `data.py`, `preprocess.py`, `models.py`, `train.py`, `evaluate.py`, `significance.py`, `curves.py`, `explain.py`, `calibration.py`, `threshold.py`, `errors.py`, `predict.py`, `hunt.py` (turns a shop visit into a session and judges it)
- `main.py` runs the full pipeline; `app.py` is the Streamlit demo: the hunt first, then the evidence room
- `hunt_page/` the hunt's page (plain HTML, CSS and JS, no build step), shown by `app.py` as a Streamlit component; open `index.html?demo=caught&hold&scene=pack` to see one scene without Python
- `assets/` logo and tab icon
- `notebooks/predator_walkthrough.ipynb` walkthrough that imports the package
- `kaggle/predator-kaggle.ipynb` self-contained copy of the pipeline for Kaggle (no package imports)
- `outputs/` generated figures and CSV tables (committed), `models/` saved models, model_info.json and out-of-fold probabilities (committed for the hosted app; re-run `main.py` and commit after dependency upgrades), `data/` dataset (ignored)
- `docs/` methodology, algorithms, business threshold, error analysis, code guide, results, model card, deploy, Kaggle publishing

## Commands

- Full pipeline: `python main.py` (needs `data/online_shoppers_intention.csv`)
- Demo app: `streamlit run app.py`
- Prediction: `python -m predator.predict examples/session_buyer.json`
- Tests: `pytest -q`; lint: `ruff check . && ruff format --check .`
- Rebuild the Kaggle notebook after changing package code: `python scripts/build_notebooks.py`

## Conventions

- Match the instructor's lab sample code and patterns (lecture PDFs listed in CONTINUITY.md open problems). The user asked for this over custom or more complex approaches.
- Code is written in a beginner-student style on purpose: very simple Python, plain functions and loops, descriptive names, and one or two line `#` comments explaining the steps. No long docstrings, no decorative comments (dashes, banners), no advanced techniques. Keep it that way.
- `random_state=42` everywhere. Preprocessing is fitted inside the Pipeline on training data only.
- XGBoost is always labelled as a benchmark beyond the course.
- Checks: after code changes run `pytest -q`; after pipeline changes run `python main.py` and refresh `docs/results.md` and the README results table.
