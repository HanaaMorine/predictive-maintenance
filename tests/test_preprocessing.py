"""Tests de la préparation des données : cible, absence de fuite, découpage."""
import pandas as pd
import pytest

from src.preprocessing import (RAW_PATH, add_target, build_features, feature_columns, load_raw,
                               split_by_device)


def _jouet():
    """Petite machine fictive de 10 jours tombant en panne le 10e jour."""
    dates = pd.date_range("2015-01-01", periods=10, freq="D")
    df = pd.DataFrame({"date": dates, "device": "S1F0TEST", "failure": [0] * 9 + [1]})
    for i in [1, 2, 3, 4, 5, 6, 7, 9]:
        df[f"metric{i}"] = range(10)
    return df


def test_cible_horizon_7_jours():
    df = add_target(_jouet(), horizon=7)
    # jours 4 à 10 (J-6 à J) -> 1 ; jours 1 à 3 -> 0
    assert df["target"].tolist() == [0, 0, 0] + [1] * 7
    assert df["days_to_failure"].iloc[-1] == 0


def test_variables_n_utilisent_pas_le_futur():
    """Modifier les jours futurs ne doit pas changer les variables des jours passés."""
    a = build_features(_jouet())
    futur = _jouet()
    futur.loc[7:, [c for c in futur.columns if c.startswith("metric")]] = 10_000
    b = build_features(futur)
    num, _ = feature_columns(a)
    pd.testing.assert_frame_equal(a.loc[:6, num], b.loc[:6, num])


def test_moyenne_glissante():
    f = build_features(_jouet())
    # jour 10 : moyenne des jours 4..10 (valeurs 3..9) = 6
    assert f["metric2_mean7"].iloc[-1] == pytest.approx(6.0)
    assert f["metric2_diff"].iloc[0] == 0


@pytest.mark.skipif(not RAW_PATH.exists(), reason="données brutes absentes")
def test_decoupage_par_machine_sans_chevauchement():
    df = build_features(add_target(load_raw()))
    train, test = split_by_device(df)
    assert set(train["device"]).isdisjoint(test["device"])
    assert len(train) + len(test) == len(df)
    assert 0.15 < test["device"].nunique() / df["device"].nunique() < 0.25
    # stratification : taux de positifs comparable
    assert abs(train["target"].mean() - test["target"].mean()) < 0.002
    assert "metric8" not in df.columns
