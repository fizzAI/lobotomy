"""The three prefix relations that `build_config` asks about a dotted override set.

These are separated from `Config` because getting them confused is how a derived
value silently stops being validated, so each one is pinned here on its own.
"""

import pytest

from lobotomy.config.command_line import Overrides, assignments


@pytest.fixture
def overrides() -> Overrides:
    return Overrides.parse(
        [
            "--model.vocab_size=5",
            "--model.block.sequence_mixer.n_heads=2",
            "--recipe.data.mix=dclm_edu_1b",
        ]
    )


def test_at_is_the_exact_field(overrides: Overrides):
    assert overrides.at("model.vocab_size")
    assert not overrides.at("model")
    assert not overrides.at("model.vocab")


def test_under_includes_the_prefix_itself(overrides: Overrides):
    assert overrides.under("model")
    assert overrides.under("model.block")
    assert overrides.under("model.vocab_size")
    assert not overrides.under("model.vocab")
    assert not overrides.under("dataset")


def test_related_also_matches_ancestors(overrides: Overrides):
    # A value derived for a field is in conflict when the caller set the field, anything
    # beneath it, or a parent that would have produced it.
    assert overrides.related("model.vocab_size")
    assert overrides.related("model.vocab_size.anything")
    assert overrides.related("model")
    assert not overrides.related("model.vocab")


def test_trailing_dot_is_ignored(overrides: Overrides):
    assert overrides.under("model.") == overrides.under("model")
    assert dict(overrides.select("recipe.")) == {"data.mix": "dclm_edu_1b"}
    assert "recipe.data.mix" not in overrides.drop("recipe.")


def test_select_strips_the_prefix_and_drop_keeps_only_the_rest(overrides: Overrides):
    assert dict(overrides.select("model")) == {
        "vocab_size": "5",
        "block.sequence_mixer.n_heads": "2",
    }
    assert dict(overrides.drop("model")) == {"recipe.data.mix": "dclm_edu_1b"}


def test_outside_names_the_offending_keys(overrides: Overrides):
    assert overrides.outside("recipe") == [
        "model.block.sequence_mixer.n_heads",
        "model.vocab_size",
    ]
    assert overrides.outside("model") == ["recipe.data.mix"]


def test_pop_removes_one_assignment(overrides: Overrides):
    assert overrides.pop("model.vocab_size") == "5"
    assert not overrides.at("model.vocab_size")
    assert overrides.pop("model.vocab_size", "missing") == "missing"


def test_parse_rejects_duplicates_and_parent_child_conflicts():
    with pytest.raises(ValueError, match="Duplicate configuration field"):
        Overrides.parse(["--a.b=1", "--a.b=2"])
    with pytest.raises(ValueError, match="Conflicting parent and child"):
        Overrides.parse(["--a.b=1", "--a.b.c=2"])
    with pytest.raises(ValueError, match=r"Expected --section\.field=value"):
        Overrides.parse(["--nope"])


def test_assignments_matches_parse():
    raw = ["--a.b=1", "--c.d=2"]
    assert assignments(raw) == dict(Overrides.parse(raw))


def test_only_and_matching_select_without_stripping(overrides: Overrides):
    assert dict(overrides.only("model.vocab_size", "absent")) == {"model.vocab_size": "5"}
    assert dict(overrides.matching("model")) == {
        "model.vocab_size": "5",
        "model.block.sequence_mixer.n_heads": "2",
    }
