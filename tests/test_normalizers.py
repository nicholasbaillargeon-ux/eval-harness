import pytest

from evalh.scorers import field_match, norm_date, norm_number, parse_json


@pytest.mark.parametrize("s,want", [
    ("$1,274.40", 1274.40), ("2.975,00 €", 2975.0), ("CHF 12'400.00", 12400.0), ("NOK 22 500,00", 22500.0),
    ("¥1,240,000", 1240000.0), ("-$640.00", -640.0), ("(50.00)", -50.0), (322, 322.0), ("1,5", 1.5),
    ("abc", None), (None, None), (True, None),
])
def test_norm_number(s, want):
    assert norm_number(s) == want


@pytest.mark.parametrize("s,want", [
    ("2026-03-04", "2026-03-04"), ("March 4, 2026", "2026-03-04"), ("12.02.2026", "2026-02-12"),
    ("7 January 2026", "2026-01-07"), ("December 1st, 2026", "2026-12-01"), ("2026/05/01", "2026-05-01"),
    ("Sept 9, 2026", "2026-09-09"), ("not a date", None),
])
def test_norm_date(s, want):
    assert norm_date(s) == want


def test_field_match_kinds():
    assert field_match("fuzzy", "ACME Office Supply Co", "ACME Office Supply Co.")
    assert field_match("fuzzy", "Muller Burotechnik GmbH", "Müller Bürotechnik GmbH")
    assert not field_match("fuzzy", "Northwind Traders", "ACME Office Supply Co.")
    assert field_match("code", "inv-20931", "INV-20931")
    assert field_match("number", "1274.4", 1274.40)
    assert not field_match("number", 1274.5, 1274.40)
    assert field_match("date", "04/03/2026".replace("04/03", "03/04"), "2026-03-04")
    assert field_match("exact", None, None) and field_match("date", "null", None)
    assert not field_match("exact", "USD", None) and not field_match("exact", None, "USD")
    assert field_match("set", ["a", "b"], "b, a")


def test_parse_json_lenient():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here you go: {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    assert parse_json("no json here") is None
    assert parse_json("") is None
