"""Promotion gate decisions."""

from fraud import gate


def test_blocks_below_floor():
    ok, why = gate.decide(0.80, champion_auc=None)
    assert not ok and "floor" in why


def test_blocks_regression_against_champion():
    ok, why = gate.decide(0.87, champion_auc=0.8848)
    assert not ok and "regression" in why


def test_promotes_improvement():
    assert gate.decide(0.89, champion_auc=0.8848)[0]


def test_tolerates_training_noise():
    assert gate.decide(0.8848 - gate.ALLOWED_REGRESSION / 2, champion_auc=0.8848)[0]


def test_first_deploy_has_no_champion():
    ok, why = gate.decide(0.88, champion_auc=None)
    assert ok and "no champion" in why
