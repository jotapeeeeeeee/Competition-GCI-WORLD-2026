# %% [markdown]
# # Home Credit Default Risk — Honors/Outstanding Solution
#
# **Run from the competition directory**: `python solution.py`
#
# This reproducible workflow produces:
# - `output/submission.csv`
# - `tutorial.ipynb` (converted from this source file)
# - `tutorial.zip` (notebook, submission, and source code)
#
# Install dependencies via `pip install -r requirements.txt`.

# %% [markdown]
# ## Project objective and evaluation protocol
#
# Binary classifier for loan default probability (`TARGET=1`) using only the
# competition-supplied training and test tables. `SK_ID_CURR` is excluded from
# model features and retained solely for submission alignment.
#
# All preprocessing (missingness indicators, categorical vocabularies, scalers,
# and imputers) is fit strictly on training data to prevent train/test leakage.

# %%
from __future__ import annotations

from contextlib import suppress
import importlib
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import warnings
import zipfile


SEED = 42
N_FOLDS = 5
RUN_OPTUNA = False
N_TRIALS_LGB = 8

ALLOWED_AUTO_PACKAGES = frozenset(
    {"lightgbm", "xgboost", "catboost", "optuna", "nbformat"}
)
PACKAGE_VERSION_PIN_PATTERN = re.compile(r"^[a-z0-9_-]+$")

CAT_COLS = [
    "NAME_CONTRACT_TYPE",
    "CODE_GENDER",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE",
]
BUREAU_COLS = [
    "AMT_REQ_CREDIT_BUREAU_HOUR",
    "AMT_REQ_CREDIT_BUREAU_MON",
    "AMT_REQ_CREDIT_BUREAU_QRT",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
]
FLAG_COLS = ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE"]
EXT_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
LOG_AMOUNT_COLS = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
]


def parse_version_tuple(version_str: str) -> tuple[int, int]:
    """Extract (major, minor) integers safely from strings like '2.1.3rc1' or '3.0.0'."""
    match = re.match(r"^\s*(\d+)\.(\d+)", str(version_str))
    if not match:
        return (0, 0)
    return int(match.group(1)), int(match.group(2))


def validate_auto_install_package(pkg: str) -> str:
    """Restrict optional package installation strictly to known whitelisted ML libraries."""
    normalized = pkg.strip().lower()
    if not PACKAGE_VERSION_PIN_PATTERN.match(normalized) or normalized not in ALLOWED_AUTO_PACKAGES:
        raise ValueError(f"Paquete no permitido para auto-instalación: {pkg!r}")
    return normalized


def ensure_optional_package(
    pkg: str,
    import_name: str | None = None,
    *,
    allow_auto_install: bool | None = None,
) -> bool:
    """Check whether an optional ML dependency is importable; only pip-install if explicitly enabled."""
    target_import = import_name or pkg
    try:
        importlib.import_module(target_import)
        return True
    except ImportError:
        pass

    auto_enabled = (
        os.getenv("GCI_AUTO_INSTALL", "0") == "1"
        if allow_auto_install is None
        else allow_auto_install
    )
    if not auto_enabled:
        return False

    safe_pkg = validate_auto_install_package(pkg)
    print(f"Instalando paquete opcional permitido: {safe_pkg}...")
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pip", "install", "-q", safe_pkg],
        check=False,
    )
    if result.returncode != 0:
        print(f"No se pudo instalar {safe_pkg}; se omitirá.")
        return False
    try:
        importlib.import_module(target_import)
        return True
    except ImportError:
        return False


# %% [markdown]
# ## 1. Feature engineering and leakage-free categorical encoding
#
# Transform sentinel values (`DAYS_EMPLOYED == 365243`) and implausible car-age
# values (`OWN_CAR_AGE >= 60`) into missing observations, convert relative day
# counts into years, and derive financial ratios and log-scaled amounts.
# Categorical vocabularies and missingness thresholds are learned exclusively
# on `train` so zero test-distribution information leaks into training.

# %%
def compute_financial_features_row(row: dict[str, float | None]) -> dict[str, float | int]:
    """Pure-Python row transformer mirroring vectorized pandas feature formulas (used for unit verification)."""
    days_emp = row.get("DAYS_EMPLOYED")
    emp_anomaly = 1 if days_emp == 365243 else 0
    clean_days_emp = None if (days_emp is None or days_emp == 365243) else float(days_emp)

    car_age = row.get("OWN_CAR_AGE")
    clean_car_age = None if (car_age is None or float(car_age) >= 60.0) else float(car_age)

    age_years = -float(row["DAYS_BIRTH"]) / 365.0
    years_employed = (-clean_days_emp / 365.0) if clean_days_emp is not None else math.nan

    income = float(row.get("AMT_INCOME_TOTAL") or 0.0)
    credit = float(row.get("AMT_CREDIT") or 0.0)
    annuity = float(row.get("AMT_ANNUITY") or 0.0)
    goods = float(row.get("AMT_GOODS_PRICE") or 0.0)
    fam = float(row.get("CNT_FAM_MEMBERS") or 0.0)
    children = float(row.get("CNT_CHILDREN") or 0.0)

    return {
        "DAYS_EMPLOYED_ANOMALY": emp_anomaly,
        "OWN_CAR_AGE_CLEAN": math.nan if clean_car_age is None else clean_car_age,
        "AGE_YEARS": age_years,
        "YEARS_EMPLOYED": years_employed,
        "CREDIT_INCOME_RATIO": credit / (income + 1.0),
        "ANNUITY_INCOME_RATIO": annuity / (income + 1.0),
        "CREDIT_TERM": annuity / (credit + 1.0),
        "GOODS_CREDIT_RATIO": goods / (credit + 1.0),
        "INCOME_PER_PERSON": income / (fam + 1.0),
        "CHILDREN_RATIO": children / (fam + 1.0),
        "INCOME_CREDIT_RATIO": income / (credit + 1.0),
        "EMPLOYED_BIRTH_RATIO": (
            years_employed / (age_years + 1e-3)
            if not math.isnan(years_employed)
            else math.nan
        ),
        "LOG_AMT_CREDIT": math.log1p(max(credit, 0.0)),
    }


def feature_engineering(df):
    import numpy as np

    out = df.copy()
    out["DAYS_EMPLOYED_ANOMALY"] = (out["DAYS_EMPLOYED"] == 365243).astype(np.int8)
    out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].replace(365243, np.nan)
    out.loc[out["OWN_CAR_AGE"] >= 60, "OWN_CAR_AGE"] = np.nan

    out["AGE_YEARS"] = -out["DAYS_BIRTH"] / 365.0
    out["YEARS_EMPLOYED"] = -out["DAYS_EMPLOYED"] / 365.0
    out["REGISTRATION_YEARS"] = -out["DAYS_REGISTRATION"] / 365.0
    out["ID_PUBLISH_YEARS"] = -out["DAYS_ID_PUBLISH"] / 365.0
    out["LAST_PHONE_CHANGE_YEARS"] = -out["DAYS_LAST_PHONE_CHANGE"] / 365.0

    out["CREDIT_INCOME_RATIO"] = out["AMT_CREDIT"] / (out["AMT_INCOME_TOTAL"] + 1.0)
    out["ANNUITY_INCOME_RATIO"] = out["AMT_ANNUITY"] / (out["AMT_INCOME_TOTAL"] + 1.0)
    out["CREDIT_TERM"] = out["AMT_ANNUITY"] / (out["AMT_CREDIT"] + 1.0)
    out["GOODS_CREDIT_RATIO"] = out["AMT_GOODS_PRICE"] / (out["AMT_CREDIT"] + 1.0)
    out["INCOME_PER_PERSON"] = out["AMT_INCOME_TOTAL"] / (out["CNT_FAM_MEMBERS"] + 1.0)
    out["CHILDREN_RATIO"] = out["CNT_CHILDREN"] / (out["CNT_FAM_MEMBERS"] + 1.0)
    out["INCOME_CREDIT_RATIO"] = out["AMT_INCOME_TOTAL"] / (out["AMT_CREDIT"] + 1.0)
    out["EMPLOYED_BIRTH_RATIO"] = out["YEARS_EMPLOYED"] / (out["AGE_YEARS"] + 1e-3)

    for col in LOG_AMOUNT_COLS:
        out[f"LOG_{col}"] = np.log1p(out[col].clip(lower=0))

    out["EXT_SOURCE_MEAN"] = out[EXT_COLS].mean(axis=1)
    out["EXT_SOURCE_STD"] = out[EXT_COLS].std(axis=1)
    out["EXT_SOURCE_MIN"] = out[EXT_COLS].min(axis=1)
    out["EXT_SOURCE_MAX"] = out[EXT_COLS].max(axis=1)
    out["EXT_SOURCE_PROD"] = out[EXT_COLS].prod(axis=1, min_count=1)
    out["EXT_SOURCE_NA_CNT"] = out[EXT_COLS].isna().sum(axis=1)

    out["BUREAU_REQ_SUM"] = out[BUREAU_COLS].sum(axis=1, min_count=1)
    out["BUREAU_REQ_NA_CNT"] = out[BUREAU_COLS].isna().sum(axis=1)
    out["FLAG_SUM"] = out[FLAG_COLS].sum(axis=1)
    return out


def add_missing_indicators(train_df, test_df, threshold: float = 0.30):
    """Learn high-missingness columns strictly from train_df and add binary flags to both."""
    import numpy as np

    tr = train_df.copy()
    te = test_df.copy()
    high_missing = [
        col
        for col in tr.columns
        if tr[col].isna().mean() > threshold and col not in CAT_COLS
    ]
    for col in high_missing:
        tr[f"{col}_MISSING"] = tr[col].isna().astype(np.int8)
        te[f"{col}_MISSING"] = te[col].isna().astype(np.int8)
    return tr, te, high_missing


def fit_transform_categorical_lists(
    train_values: list[object],
    test_values: list[object],
) -> tuple[list[int], list[int], list[str]]:
    """Leakage-free categorical vocabulary encoder (pure Python core)."""
    null_tokens = {"XNA", "nan", "None", "<NA>", ""}

    def _clean(values: list[object]) -> list[str]:
        cleaned = []
        for val in values:
            text = "Unknown" if val is None else str(val).strip()
            cleaned.append("Unknown" if text in null_tokens else text)
        return cleaned

    tr_clean = _clean(train_values)
    te_clean = _clean(test_values)

    vocab_set = set(tr_clean) | {"Unknown"}
    vocab = sorted(vocab_set)
    code_map = {cat: idx for idx, cat in enumerate(vocab)}
    unknown_code = code_map["Unknown"]

    tr_codes = [code_map[val] for val in tr_clean]
    te_codes = [code_map.get(val, unknown_code) for val in te_clean]
    return tr_codes, te_codes, vocab


def encode_categoricals(tr, te, cat_cols: list[str] | None = None):
    """Encode categorical columns fitting vocabulary exclusively on train (`tr`)."""
    cols = CAT_COLS if cat_cols is None else cat_cols
    tr_out, te_out = tr.copy(), te.copy()
    for col in cols:
        if col not in tr_out.columns:
            continue
        tr_codes, te_codes, _ = fit_transform_categorical_lists(
            tr_out[col].tolist(),
            te_out[col].tolist(),
        )
        tr_out[col] = tr_codes
        te_out[col] = te_codes
    return tr_out, te_out


def rank_norm_list(values: list[float]) -> list[float]:
    """Average-tie percentile rank normalization in (0, 1] without external dependencies."""
    n = len(values)
    if n == 0:
        return []
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        pct = avg_rank / n
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = pct
        i = j + 1
    return ranks


def rank_norm(arr):
    try:
        import pandas as pd

        return pd.Series(arr).rank(pct=True).to_numpy()
    except ImportError:
        return rank_norm_list([float(x) for x in arr])


# %% [markdown]
# ## 2. Notebook export and archive helpers
#
# Partition percent-formatted source into clean Markdown and code cells and
# package reproducible competition artifacts using relative archive paths.

# %%
def parse_percent_cells(source_text: str) -> list[tuple[str, str]]:
    """Parse `# %%` and `# %% [markdown]` blocks into `(cell_type, content)` tuples."""
    cells: list[tuple[str, str]] = []
    cur_type = "code"
    cur_lines: list[str] = []

    def flush() -> None:
        nonlocal cur_lines
        if cur_lines and any(line.strip() for line in cur_lines):
            cells.append((cur_type, "\n".join(cur_lines)))
        cur_lines = []

    for line in source_text.splitlines():
        if line.startswith("# %% [markdown]"):
            flush()
            cur_type = "markdown"
        elif line.startswith("# %%"):
            flush()
            cur_type = "code"
        else:
            cur_lines.append(line)
    flush()

    formatted: list[tuple[str, str]] = []
    for ctype, ctext in cells:
        if ctype == "markdown":
            md = "\n".join(
                (
                    raw_line[2:]
                    if raw_line.startswith("# ")
                    else (raw_line[1:] if raw_line.startswith("#") else raw_line)
                )
                for raw_line in ctext.splitlines()
            )
            formatted.append(("markdown", md))
        else:
            formatted.append(("code", ctext))
    return formatted


def _parse_percent_source(source_text: str):
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

    nb_cells = [
        new_markdown_cell(content) if ctype == "markdown" else new_code_cell(content)
        for ctype, content in parse_percent_cells(source_text)
    ]
    return new_notebook(
        cells=nb_cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
    )


# %% [markdown]
# ## 3. End-to-end training, cross-validation, rank blending, and export
#
# Five-fold stratified cross-validation evaluates LightGBM, XGBoost, CatBoost,
# RandomForest, and LogisticRegression. Vectorized Nelder-Mead optimization
# finds nonnegative blend weights over OOF percentile ranks.

# %%
def run_pipeline(base_dir: Path | None = None) -> Path:
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    warnings.filterwarnings("ignore")
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    t_start = time.time()
    current_dir = base_dir or (
        Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    )
    train_file = current_dir / "input" / "train.csv"
    test_file = current_dir / "input" / "test.csv"
    sub_file = current_dir / "input" / "sample_submission.csv"
    for req_path in (train_file, test_file, sub_file):
        if not req_path.exists():
            raise FileNotFoundError(
                f"Archivo de datos requerido no encontrado: {req_path.relative_to(current_dir)}"
            )

    have_lgb = ensure_optional_package("lightgbm")
    have_xgb = ensure_optional_package("xgboost")
    have_cat = ensure_optional_package("catboost")
    have_opt = ensure_optional_package("optuna")
    have_nbf = ensure_optional_package("nbformat")

    lgb = importlib.import_module("lightgbm") if have_lgb else None
    xgb = importlib.import_module("xgboost") if have_xgb else None
    cat_cls = (
        importlib.import_module("catboost").CatBoostClassifier if have_cat else None
    )
    optuna = importlib.import_module("optuna") if have_opt else None
    nbformat = importlib.import_module("nbformat") if have_nbf else None

    print(f"Disponibles -> LGB={have_lgb} XGB={have_xgb} CAT={have_cat} OPT={have_opt}")

    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    sample_sub = pd.read_csv(sub_file)

    print("train:", train.shape, "| test:", test.shape)
    if not (test["SK_ID_CURR"].to_numpy() == sample_sub["SK_ID_CURR"].to_numpy()).all():
        raise ValueError("SK_ID_CURR del test NO coincide con sample_submission")

    y = train["TARGET"].to_numpy(dtype=np.int8)
    test_ids = test["SK_ID_CURR"].to_numpy()

    train_fe = feature_engineering(train.drop(columns=["TARGET", "SK_ID_CURR"]))
    test_fe = feature_engineering(test.drop(columns=["SK_ID_CURR"]))
    train_fe, test_fe, _ = add_missing_indicators(train_fe, test_fe, threshold=0.30)
    train_enc, test_enc = encode_categoricals(train_fe, test_fe)

    if list(train_enc.columns) != list(test_enc.columns):
        raise ValueError("Desalineación de columnas entre train y test tras encoding")
    if "SK_ID_CURR" in train_enc.columns:
        raise ValueError("SK_ID_CURR sigue presente como feature")

    x_train = train_enc.to_numpy(dtype=np.float32)
    x_test = test_enc.to_numpy(dtype=np.float32)
    feature_names = train_enc.columns.tolist()
    cat_idx = [feature_names.index(c) for c in CAT_COLS]

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(x_train, y))

    def fit_with_eval(model, x_tr, y_tr, x_va, y_va) -> None:
        cls_name = model.__class__.__name__
        if cls_name == "LGBMClassifier" and lgb is not None:
            try:
                model.fit(
                    x_tr,
                    y_tr,
                    eval_set=[(x_va, y_va)],
                    eval_metric="auc",
                    callbacks=[
                        lgb.early_stopping(200, verbose=False),
                        lgb.log_evaluation(0),
                    ],
                )
            except TypeError:
                model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], eval_metric="auc")
        elif cls_name == "XGBClassifier" and xgb is not None:
            try:
                model.fit(
                    x_tr,
                    y_tr,
                    eval_set=[(x_va, y_va)],
                    verbose=False,
                    early_stopping_rounds=200,
                )
            except TypeError:
                model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
        elif cls_name == "CatBoostClassifier" and cat_cls is not None:
            model.fit(x_tr, y_tr, eval_set=(x_va, y_va), verbose=False)
        else:
            model.fit(x_tr, y_tr)

    def cv_auc(model_factory, label: str):
        oof = np.zeros(len(x_train), dtype=np.float64)
        test_preds = np.zeros(len(x_test), dtype=np.float64)
        t0 = time.time()
        for fold, (tr_idx, va_idx) in enumerate(folds):
            model = model_factory(fold)
            fit_with_eval(
                model,
                x_train[tr_idx],
                y[tr_idx],
                x_train[va_idx],
                y[va_idx],
            )
            oof[va_idx] = model.predict_proba(x_train[va_idx])[:, 1]
            test_preds += model.predict_proba(x_test)[:, 1] / len(folds)
        auc = float(roc_auc_score(y, oof))
        print(f"[{label:20s}] OOF AUC = {auc:.5f}  ({time.time() - t0:.1f}s)")
        return oof, test_preds, auc

    results: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    if lgb is not None:
        lgb_params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "learning_rate": 0.0245967747,
            "num_leaves": 37,
            "max_depth": 7,
            "min_child_samples": 38,
            "subsample": 0.8906590942,
            "subsample_freq": 1,
            "colsample_bytree": 0.6723651931,
            "reg_alpha": 4.4716229470,
            "reg_lambda": 2.9917712366,
            "min_split_gain": 0.0198715682,
            "n_estimators": 5000,
            "random_state": SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        results["lgb"] = cv_auc(
            lambda _f: lgb.LGBMClassifier(**lgb_params, categorical_feature=cat_idx),
            "LightGBM",
        )

    if xgb is not None:
        xgb_params: dict[str, object] = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "learning_rate": 0.03,
            "max_depth": 4,
            "min_child_weight": 5,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.1,
            "reg_lambda": 2.0,
            "n_estimators": 5000,
            "tree_method": "hist",
            "random_state": SEED,
            "n_jobs": -1,
        }
        if parse_version_tuple(xgb.__version__) >= (2, 1):
            xgb_params["early_stopping_rounds"] = 200
        results["xgb"] = cv_auc(
            lambda _f: xgb.XGBClassifier(**xgb_params),
            "XGBoost",
        )

    if cat_cls is not None:
        results["cat"] = cv_auc(
            lambda _f: cat_cls(
                iterations=3000,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=3,
                loss_function="Logloss",
                eval_metric="AUC",
                random_seed=SEED,
                od_type="Iter",
                od_wait=200,
                verbose=False,
                allow_writing_files=False,
                task_type="CPU",
            ),
            "CatBoost",
        )

    results["rf"] = cv_auc(
        lambda f: Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=20,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        random_state=SEED + f,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "RandomForest",
    )

    results["lr"] = cv_auc(
        lambda f: Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                (
                    "lr",
                    LogisticRegression(
                        C=0.1,
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=SEED + f,
                    ),
                ),
            ]
        ),
        "LogisticRegression",
    )

    if RUN_OPTUNA and optuna is not None and lgb is not None:

        def objective(trial):
            params = {
                "objective": "binary",
                "metric": "auc",
                "boosting_type": "gbdt",
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 20, 96),
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
                "n_estimators": 5000,
                "random_state": SEED,
                "n_jobs": -1,
                "verbose": -1,
            }
            oof_trial = np.zeros(len(x_train))
            for tr_idx, va_idx in folds:
                model = lgb.LGBMClassifier(**params, categorical_feature=cat_idx)
                model.fit(
                    x_train[tr_idx],
                    y[tr_idx],
                    eval_set=[(x_train[va_idx], y[va_idx])],
                    callbacks=[lgb.early_stopping(150, verbose=False)],
                )
                oof_trial[va_idx] = model.predict_proba(x_train[va_idx])[:, 1]
            return float(roc_auc_score(y, oof_trial))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
        )
        study.optimize(objective, n_trials=N_TRIALS_LGB, show_progress_bar=False)
        best_lgb = {**lgb_params, **study.best_params}
        results["lgb_tuned"] = cv_auc(
            lambda _f: lgb.LGBMClassifier(**best_lgb, categorical_feature=cat_idx),
            "LightGBM-tuned",
        )

    names = list(results.keys())
    oof_matrix = np.vstack([rank_norm(results[n][0]) for n in names]).astype(np.float64)
    test_matrix = np.vstack([rank_norm(results[n][1]) for n in names]).astype(np.float64)

    def neg_auc(raw_weights: np.ndarray) -> float:
        w = np.abs(raw_weights)
        w = w / (w.sum() + 1e-12)
        blend = w @ oof_matrix
        return -float(roc_auc_score(y, blend))

    rng = np.random.default_rng(SEED)
    best_weights = np.ones(len(names), dtype=np.float64) / len(names)
    best_val = -1.0
    for init_idx in range(4):
        if init_idx == 0:
            x0 = np.ones(len(names), dtype=np.float64) / len(names)
        else:
            rand_w = rng.random(len(names))
            x0 = rand_w / rand_w.sum()
        opt_res = minimize(
            neg_auc,
            x0=x0,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 500},
        )
        if -opt_res.fun > best_val:
            best_val = float(-opt_res.fun)
            w_cand = np.abs(opt_res.x)
            best_weights = w_cand / w_cand.sum()

    blend_oof = best_weights @ oof_matrix
    blend_test = best_weights @ test_matrix
    auc_blend = float(roc_auc_score(y, blend_oof))

    print("\nPesos del ensemble:")
    for model_name, weight in zip(names, best_weights, strict=True):
        print(f"  {model_name:15s} : {weight:.4f}  (OOF individual = {results[model_name][2]:.5f})")
    print(f"\nEnsemble OOF AUC = {auc_blend:.5f}")

    best_single = max(results, key=lambda key: results[key][2])
    best_auc = results[best_single][2]
    if auc_blend >= best_auc:
        final_pred = blend_test
        print(f"Usando ENSEMBLE ({auc_blend:.5f})")
    else:
        final_pred = results[best_single][1]
        print(f"Usando {best_single} ({best_auc:.5f})")

    final_pred = np.clip(final_pred, 1e-6, 1.0 - 1e-6)
    output_dir = current_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    submission_path = output_dir / "submission.csv"

    pred_df = pd.DataFrame({"SK_ID_CURR": test_ids, "TARGET": final_pred})
    sub = sample_sub[["SK_ID_CURR"]].merge(pred_df, on="SK_ID_CURR", how="left")
    if not sub["TARGET"].notna().all() or len(sub) != len(sample_sub):
        raise ValueError("Error de integridad en IDs del archivo submission.csv")
    sub.to_csv(submission_path, index=False)
    print(f"output/submission.csv guardado ({len(sub)} filas)")

    if nbformat is not None and not callable(globals().get("get_ipython")):
        nb_path = current_dir / "tutorial.ipynb"
        with suppress(NameError):
            src_text = Path(__file__).resolve().read_text(encoding="utf-8")
            nb = _parse_percent_source(src_text)
            nbformat.write(nb, str(nb_path))
            zip_path = current_dir / "tutorial.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(nb_path, arcname="tutorial.ipynb")
                zf.write(submission_path, arcname="output/submission.csv")
                zf.write(Path(__file__).resolve(), arcname="solution.py")

    print(f"Tiempo total: {time.time() - t_start:.1f}s")
    return submission_path


if __name__ == "__main__":
    run_pipeline()
