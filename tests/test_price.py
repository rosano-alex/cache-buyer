import math

from shopper.price import PriceController


def test_failures_push_price_up_and_origin_down():
    pc = PriceController(capacity=25, initial=1.0)
    for _ in range(10):
        pc.tick(calls=10, successes=0)
    assert pc.price > 100 and not pc.origin_up


def test_silence_decays():
    pc = PriceController(capacity=25, initial=100.0)
    pc.tick(0, 0)
    assert math.isclose(pc.price, 100.0 * math.exp(-0.05))


def test_price_is_clamped():
    pc = PriceController(capacity=25, initial=1.0, lo=1e-3, hi=1e4)
    for _ in range(200):
        pc.tick(100, 0)
    assert pc.price == 1e4


def test_origin_comes_back_after_successes():
    pc = PriceController(capacity=25)
    for _ in range(5):
        pc.tick(5, 0)
    for _ in range(3):
        pc.tick(5, 5)
    assert pc.origin_up
