"""The tournament experiments run at reduced size and satisfy exact properties."""

import numpy as np

from pokerlab.experiments import e6_tournament

CONFIG = e6_tournament.E6Config.quick()


def test_methods() -> None:
    table = e6_tournament.methods(CONFIG).tables["E6.1_methods"]
    assert (table[table["method"] == "enumeration"]["max_abs_error"] < 1e-9).all()
    sampled = table[table["method"].str.startswith("Monte") & table["rmse_pct_pool"].notna()]
    ratio = sampled["rmse_pct_pool"] / sampled["reported_se_pct_pool"]
    assert np.all((ratio > 0.3) & (ratio < 3))


def test_harville_bias() -> None:
    output = e6_tournament.harville_bias(CONFIG)
    places = output.tables["E6.2_places"]
    first = places[places["place"] == 1]
    assert np.all(np.abs(first["simulated"] - first["harville"]) < 5 * first["half_width"] + 0.02)
    totals = output.tables["E6.2_equity"].groupby("stacks")["simulated"].sum()
    np.testing.assert_allclose(totals, 100)


def test_risk_premiums() -> None:
    output = e6_tournament.risk_premiums(CONFIG)
    premiums = output.tables["E6.3_risk_premium"]
    flat = premiums[premiums["payouts"] == "winner takes all"]
    np.testing.assert_allclose(flat["risk_premium"], 0, atol=1e-12)
    assert (premiums["risk_premium"] > -1e-12).all()
    assert output.tables["E6.3_push_fold"]["converged"].all()
