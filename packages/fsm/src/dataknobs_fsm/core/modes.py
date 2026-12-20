# SPDX-FileCopyrightText: Copyright 2022-2026 KBS Labs
# SPDX-License-Identifier: Apache-2.0

"""Processing and transaction modes, and traversal strategies, for FSM execution."""

from enum import Enum


class ProcessingMode(Enum):
    """Processing mode for FSM execution - defines how many records to process."""

    SINGLE = "single"
    """Process a single record at a time."""

    BATCH = "batch"
    """Process multiple records in a batch."""

    STREAM = "stream"
    """Process continuous stream of data."""


class TraversalStrategy(str, Enum):
    """How an engine chooses between the arcs whose conditions hold.

    Every strategy is offered the arcs in priority order, highest first, and in
    definition order within a priority, so that order settles whatever the
    strategy itself does not. Set one for an FSM with ``execution_strategy`` in
    its configuration.
    """

    DEPTH_FIRST = "depth_first"
    """Take the first arc: the highest priority one."""

    BREADTH_FIRST = "breadth_first"
    """Take the first arc to a state this run has not left yet, else the first."""

    RESOURCE_OPTIMIZED = "resource_optimized"
    """Take the arc that declares the fewest resources of its own.

    Priority only settles a tie: a low-priority arc that needs nothing is taken
    over a high-priority one that needs a resource.

    This counts ``ArcDefinition.required_resources``. The resources declared by
    the state an arc leads to are not counted.
    """


class TransactionMode(Enum):
    """Transaction handling mode for FSM execution."""

    NONE = "none"
    """No transaction support."""

    PER_RECORD = "per_record"
    """One transaction per record."""

    PER_BATCH = "per_batch"
    """One transaction per batch."""

    PER_SESSION = "per_session"
    """One transaction for entire session."""

    DISTRIBUTED = "distributed"
    """Distributed transaction support."""
