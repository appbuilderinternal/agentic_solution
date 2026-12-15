"""Unit tests for the profiling models and rules (no Spark, no LLM). Run: pytest tests/"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from profiling.models import (  # noqa: E402
    ATTRIBUTES, FALLBACK_QUESTIONS, NextQuestion, PetProfile, ProfileTurn)


def test_full_profile_scores_100_with_nothing_missing():
    p = PetProfile(name="Max", species="Dog", breed="Lab", birth_date="2023-01-01", gender="male",
                   weight=70, spayed_neutered=True, color="yellow", size="LG", photo=True)
    assert (p.completion, p.missing) == (100, [])


def test_unknown_tokens_count_as_missing():
    p = PetProfile(species="Dog", breed=" UNKNOWN ", gender="N/A")
    assert "species" not in p.missing
    assert "breed" in p.missing and "gender" in p.missing


def test_not_neutered_is_a_real_answer_and_zero_weight_is_missing():
    p = PetProfile(spayed_neutered=False, weight=0)
    assert "spayed_neutered" not in p.missing
    assert "weight" in p.missing


def test_empty_profile_scores_zero():
    p = PetProfile()
    assert p.completion == 0
    assert p.missing == [a.name for a in ATTRIBUTES]


def test_attribute_weights_sum_to_100():
    assert sum(a.weight for a in ATTRIBUTES) == 100


def test_every_missing_attribute_has_a_fallback_question():
    askable = {a.name for a in ATTRIBUTES} - {"name"}
    assert askable <= set(FALLBACK_QUESTIONS)


# ---- pydantic IO contracts ----

def test_next_question_contract_accepts_and_validates():
    q = NextQuestion.model_validate({"question": "What breed is Max?", "channel": "chat"})
    assert q.channel == "chat"
    with pytest.raises(ValidationError):  # bad channel is rejected, not silently used
        NextQuestion.model_validate({"question": "hi", "channel": "email"})


def test_profile_turn_defaults_to_no_updates():
    t = ProfileTurn.model_validate({"next_question": "What breed is Max?"})
    assert t.updates.breed is None and t.next_question
    p = PetProfile(name="Max", species="Dog")
    updated = p.model_copy(update={k: v for k, v in t.updates.model_dump().items() if v is not None})
    assert updated.breed is None  # nothing the customer did not state
