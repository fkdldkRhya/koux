import pytest

from koux.server.auth import AuthError, KeyChecker, RateLimiter


def test_valid_key_id_shows_prefix_only():
    cid = KeyChecker(["abcd1234"]).check("Bearer abcd1234")
    assert cid.startswith("abcd") and "1234" not in cid


def test_second_key_works():
    assert KeyChecker(["abcd1234", "wxyz9999"]).check("Bearer wxyz9999").startswith("wxyz")


def test_same_prefix_keys_get_distinct_ids():
    c = KeyChecker(["abcd1111", "abcd2222"])
    assert c.check("Bearer abcd1111") != c.check("Bearer abcd2222")


@pytest.mark.parametrize("h", [None, "", "Bearer nope", "abcd1234", "Basic abcd1234", "Bearer "])
def test_invalid(h):
    with pytest.raises(AuthError):
        KeyChecker(["abcd1234"]).check(h)


def test_disabled_is_anon():
    c = KeyChecker([])
    assert not c.enabled and c.check(None) == "anon"


def test_rate_limit():
    t = [0.0]
    rl = RateLimiter(2, clock=lambda: t[0])
    assert rl.hit("a") is None and rl.hit("a") is None
    assert rl.hit("a") == pytest.approx(30.0)
    assert rl.hit("b") is None
    t[0] = 30.0
    assert rl.hit("a") is None
