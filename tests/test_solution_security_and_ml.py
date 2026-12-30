from __future__ import annotations

import json
import math
from pathlib import Path
import pytest

import solution


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_security_auto_install_disabled_by_default(monkeypatch):
    monkeypatch.delenv("GCI_AUTO_INSTALL", raising=False)
    called = False

    def fake_run(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess.run must NEVER execute when GCI_AUTO_INSTALL != 1")

    monkeypatch.setattr(solution.subprocess, "run", fake_run)
    assert solution.ensure_optional_package("nonexistent_pkg_xyz_123") is False
    assert called is False


def test_security_package_allowlist_blocks_arbitrary_injection():
    for malicious in (
        "evil-pkg",
        "lightgbm; rm -rf /",
        "git+https://evil.example/repo.git",
        "--index-url=https://evil.example",
        "../../etc/passwd",
    ):
        with pytest.raises(ValueError, match="no permitido"):
            solution.validate_auto_install_package(malicious)

    assert solution.validate_auto_install_package("LightGBM") == "lightgbm"


def test_security_no_hardcoded_user_paths_in_notebooks():
    nb_path = PROJECT_ROOT / "tutorial.ipynb"
    raw = nb_path.read_text(encoding="utf-8")
    assert "C:\\\\Users\\\\" not in raw
    assert "C:\\Users\\" not in raw
    assert "Downloads\\\\Competition" not in raw
    json.loads(raw)


def test_leakage_free_categorical_encoding():
    # Unseen test category 'Crypto_DAO' MUST NOT expand training vocabulary or leak into train codes
    train_vals = ["Working", "State servant", "XNA", None, "Working"]
    test_vals = ["Working", "Crypto_DAO", "nan", "Pensioner"]
    tr_codes, te_codes, vocab = solution.fit_transform_categorical_lists(train_vals, test_vals)

    assert "Crypto_DAO" not in vocab
    assert "Pensioner" not in vocab
    assert "Unknown" in vocab
    unknown_idx = vocab.index("Unknown")
    # Unseen test categories map deterministically to 'Unknown'
    assert te_codes[1] == unknown_idx
    assert te_codes[2] == unknown_idx
    assert te_codes[3] == unknown_idx
    # Known category matches train code
    assert te_codes[0] == tr_codes[0]


def test_financial_feature_engineering_sentinels_and_ratios():
    row = {
        "DAYS_EMPLOYED": 365243,  # Home Credit sentinel for pensioners/unemployed
        "OWN_CAR_AGE": 65,  # Outlier >= 60 -> NaN
        "DAYS_BIRTH": -14600,  # 40 years
        "AMT_INCOME_TOTAL": 100_000.0,
        "AMT_CREDIT": 500_000.0,
        "AMT_ANNUITY": 25_000.0,
        "AMT_GOODS_PRICE": 450_000.0,
        "CNT_FAM_MEMBERS": 3.0,
        "CNT_CHILDREN": 1.0,
    }
    feats = solution.compute_financial_features_row(row)
    assert feats["DAYS_EMPLOYED_ANOMALY"] == 1
    assert math.isnan(feats["YEARS_EMPLOYED"])
    assert math.isnan(feats["OWN_CAR_AGE_CLEAN"])
    assert math.isclose(feats["AGE_YEARS"], 40.0)
    assert math.isclose(feats["CREDIT_INCOME_RATIO"], 500_000.0 / 100_001.0)
    assert math.isclose(feats["INCOME_PER_PERSON"], 100_000.0 / 4.0)


def test_rank_norm_ties_and_bounds():
    ranks = solution.rank_norm_list([10.0, 20.0, 20.0, 50.0])
    assert ranks == [0.25, 0.625, 0.625, 1.0]
    assert solution.rank_norm_list([]) == []


def test_parse_version_tuple_handles_xgboost_2_and_3_and_rc():
    assert solution.parse_version_tuple("2.0.3") == (2, 0)
    assert solution.parse_version_tuple("2.1.4rc1") >= (2, 1)
    assert solution.parse_version_tuple("3.0.1") >= (2, 1)
    assert solution.parse_version_tuple("invalid") == (0, 0)


def test_percent_notebook_parser_extracts_markdown_and_code():
    cells = solution.parse_percent_cells((PROJECT_ROOT / "solution.py").read_text(encoding="utf-8"))
    types = [ctype for ctype, _ in cells]
    assert "markdown" in types
    assert "code" in types
    assert types[0] == "markdown"


def test_submission_csv_integrity():
    sub_path = PROJECT_ROOT / "output" / "submission.csv"
    assert sub_path.exists()
    with sub_path.open("r", encoding="utf-8") as handle:
        header = handle.readline().strip()
        assert header == "SK_ID_CURR,TARGET"
        row_count = 0
        for line in handle:
            if not line.strip():
                continue
            row_count += 1
            sk_id, prob = line.strip().split(",")
            assert int(sk_id) > 0
            p = float(prob)
            assert 0.0 < p < 1.0
    assert row_count == 61_500
