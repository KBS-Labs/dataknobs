"""A wizard takes the lowest-priority-number transition whose condition holds.

``priority`` on a wizard transition is documented as "lower = first", and a
transition without one counts as its position in the list. An FSM arc's
priority runs the other way. The number used to be copied onto the arc as it
stood and then ignored, so transitions were taken in the order they were
written whatever their priority said.
"""

from typing import Any

import pytest

from dataknobs_bots.reasoning.wizard_loader import (
    WizardConfigLoader,
    transitions_in_priority_order,
)
from dataknobs_bots.testing import BotTestHarness, WizardConfigBuilder


def _wizard(priorities: list[int | None]) -> dict[str, Any]:
    """``start`` offers ``t0``, ``t1``, ... whose conditions all hold."""
    builder = WizardConfigBuilder("w").stage("start", is_start=True, prompt="Go.")
    for idx, priority in enumerate(priorities):
        builder = builder.transition(f"t{idx}", "data.get('go')", priority=priority)
    for idx in range(len(priorities)):
        builder = builder.stage(f"t{idx}", is_end=True, prompt="Done.")
    return builder.build()


@pytest.mark.parametrize(
    ("priorities", "taken"),
    [
        ([None, None, None], "t0"),
        ([0, 1, 2], "t0"),
        ([5, 5, 5], "t0"),
        ([2, 1, 0], "t2"),
        ([10, None, None], "t1"),
        ([None, None, -1], "t2"),
        # An unset priority is the transition's position: t1 counts as 1.
        ([1, None], "t0"),
        ([2, None], "t1"),
    ],
)
async def test_the_lowest_priority_number_is_taken(
    priorities: list[int | None], taken: str
) -> None:
    fsm = WizardConfigLoader().load_from_dict(_wizard(priorities))

    result = await fsm.step_async({"go": True})

    assert result.to_state == taken


async def test_a_condition_that_does_not_hold_is_passed_over() -> None:
    config = _wizard([1, 0])
    config["stages"][0]["transitions"][1]["condition"] = "False"
    fsm = WizardConfigLoader().load_from_dict(config)

    assert (await fsm.step_async({"go": True})).to_state == "t0"


async def test_a_null_priority_counts_as_unset() -> None:
    config = _wizard([None, None])
    for transition in config["stages"][0]["transitions"]:
        transition["priority"] = None
    fsm = WizardConfigLoader().load_from_dict(config)

    assert (await fsm.step_async({"go": True})).to_state == "t0"


def test_a_priority_written_as_text_is_ordered_as_a_number() -> None:
    """The compiled arc accepts ``"10"``, so the subflow scan has to as well."""
    transitions = [{"target": "a", "priority": "10"}, {"target": "b", "priority": "9"}]

    assert [t["target"] for t in transitions_in_priority_order(transitions)] == ["b", "a"]


def _subflow(stage: str) -> dict[str, Any]:
    return (
        WizardConfigBuilder(stage)
        .stage(stage, is_start=True, prompt="Inside.")
        .transition("end", "False")
        .stage("end", is_end=True, prompt="Back.")
        .build()
    )


@pytest.mark.parametrize(
    ("first", "second", "pushed"),
    [(None, None, "in_first"), (5, 1, "in_second")],
)
async def test_subflows_are_pushed_by_the_same_rule(
    first: int | None, second: int | None, pushed: str
) -> None:
    """The push is decided before the step, by a scan of its own."""
    config = (
        WizardConfigBuilder("w")
        .stage("start", is_start=True, prompt="Your name?")
        .field("name", field_type="string", required=True)
        .transition("done", "data.get('name')", first, subflow_network="first")
        .transition("done", "data.get('name')", second, subflow_network="second")
        .stage("done", is_end=True, prompt="Done.")
        .subflow("first", _subflow("in_first"))
        .subflow("second", _subflow("in_second"))
        .build()
    )
    async with await BotTestHarness.create(
        wizard_config=config,
        main_responses=["ok", "ok"],
        extraction_results=[[{"name": "Alice"}]],
    ) as harness:
        await harness.chat("I am Alice")

        assert harness.wizard_stage == pushed


async def test_a_subflow_is_pushed_before_other_transitions_are_considered() -> None:
    config = (
        WizardConfigBuilder("w")
        .stage("start", is_start=True, prompt="Your name?")
        .field("name", field_type="string", required=True)
        .transition("done", "data.get('name')", 0)
        .transition("done", "data.get('name')", 9, subflow_network="sub")
        .stage("done", is_end=True, prompt="Done.")
        .subflow("sub", _subflow("inside"))
        .build()
    )
    async with await BotTestHarness.create(
        wizard_config=config,
        main_responses=["ok", "ok"],
        extraction_results=[[{"name": "Alice"}]],
    ) as harness:
        await harness.chat("I am Alice")

        assert harness.wizard_stage == "inside"
