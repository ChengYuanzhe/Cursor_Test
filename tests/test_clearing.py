from power_mas.market.clearing import MarketClearing


def test_merit_order_basic():
    c = MarketClearing(price_cap=500, price_floor=0)
    supply = [
        {"agent_id": "a", "bid_price_per_mwh": 10, "max_mw": 100, "min_mw": 0},
        {"agent_id": "b", "bid_price_per_mwh": 20, "max_mw": 100, "min_mw": 0},
    ]
    out = c.clear_merit_order(supply, [], total_demand_mw=150)
    assert out.clearing_price == 20
    assert abs(sum(mw for _, mw in out.accepted) - 150) < 1e-6
    assert out.unserved_mw == 0


def test_rationing_triggers_cap():
    c = MarketClearing(price_cap=999, price_floor=0)
    supply = [
        {"agent_id": "a", "bid_price_per_mwh": 10, "max_mw": 50, "min_mw": 0},
    ]
    out = c.clear_merit_order(supply, [], total_demand_mw=200)
    assert out.unserved_mw > 0
    assert out.clearing_price == 999
