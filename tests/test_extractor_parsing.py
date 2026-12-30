import json

from researcher.roles import _parse_triples

_A = {"subject": "A", "predicate": "uses_method", "object": "B"}
_B = {"subject": "C", "predicate": "outperforms", "object": "D", "confidence": 0.9}


def test_wrapped_object_and_bare_list():
    assert _parse_triples(json.dumps({"triples": [_A, _B]})) == [_A, _B]
    assert _parse_triples(json.dumps([_A, _B])) == [_A, _B]


def test_single_bare_triple_from_json_mode():
    assert _parse_triples(json.dumps(_A)) == [_A]


def test_reply_cut_off_at_max_tokens_keeps_complete_triples():
    cut = json.dumps({"triples": [_A, _B, _A]})[:-30]
    assert _parse_triples(cut) == [_A, _B]


def test_prose_around_json_and_no_json():
    assert _parse_triples(f"Here are the triples:\n```json\n{json.dumps([_A])}\n```") == [_A]
    assert _parse_triples("no json here") == []
