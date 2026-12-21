"""Tests for stream execution module."""

from dataknobs_fsm.execution.async_stream import AsyncStreamExecutor
from dataknobs_fsm.execution.stream import StreamExecutor, StreamPipeline, StreamProgress
from dataknobs_fsm.core.fsm import FSM
from dataknobs_fsm.core.network import StateNetwork
from dataknobs_fsm.streaming.core import (
    MemoryStreamSink,
    MemoryStreamSource,
    StreamChunk,
    StreamConfig,
)
import pytest


class SteppedClock:
    """A clock that reads what it was last set to, for ``StreamProgress(clock=...)``."""

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class TestStreamProgress:
    """Test suite for StreamProgress class."""

    def test_stream_progress_initialization(self):
        """Test StreamProgress initialization."""
        progress = StreamProgress()
        assert progress.chunks_processed == 0
        assert progress.records_processed == 0
        assert progress.bytes_processed == 0
        assert len(progress.errors) == 0
        assert progress.start_time > 0
        assert progress.last_chunk_time == progress.start_time

    def test_times_default_from_the_clock(self):
        """Both times not given are the clock's reading at construction."""
        progress = StreamProgress(clock=SteppedClock(1000.0))

        assert progress.start_time == 1000.0
        assert progress.last_chunk_time == 1000.0

    def test_elapsed_time(self):
        """Elapsed time is the clock's reading less the start."""
        clock = SteppedClock(1000.0)
        progress = StreamProgress(clock=clock)
        clock.now = 1005.0

        assert progress.elapsed_time == 5.0

    def test_chunks_per_second_zero_elapsed(self):
        """With no time elapsed the rate is zero, not a division by zero."""
        progress = StreamProgress(chunks_processed=10, clock=SteppedClock())

        assert progress.chunks_per_second == 0.0

    def test_chunks_per_second_normal(self):
        """Test chunks per second calculation."""
        clock = SteppedClock(1000.0)
        progress = StreamProgress(chunks_processed=100, clock=clock)
        clock.now = 1010.0

        assert progress.chunks_per_second == 10.0

    def test_records_per_second_zero_elapsed(self):
        """With no time elapsed the rate is zero, not a division by zero."""
        progress = StreamProgress(records_processed=50, clock=SteppedClock())

        assert progress.records_per_second == 0.0

    def test_records_per_second_normal(self):
        """Test records per second calculation."""
        clock = SteppedClock(1000.0)
        progress = StreamProgress(records_processed=250, clock=clock)
        clock.now = 1005.0

        assert progress.records_per_second == 50.0

    def test_error_tracking(self):
        """Test error tracking in progress."""
        progress = StreamProgress()

        # Add some errors
        error1 = ValueError("Test error 1")
        error2 = RuntimeError("Test error 2")

        progress.errors.append((1, error1))
        progress.errors.append((5, error2))

        assert len(progress.errors) == 2
        assert progress.errors[0] == (1, error1)
        assert progress.errors[1] == (5, error2)


class TestStreamPipeline:
    """Test suite for StreamPipeline class."""

    def test_pipeline_initialization(self):
        """Test StreamPipeline initialization."""
        source = MemoryStreamSource([])
        sink = MemoryStreamSink()

        pipeline = StreamPipeline(source=source, sink=sink)

        assert pipeline.source is source
        assert pipeline.sink is sink
        assert len(pipeline.transformations) == 0
        assert len(pipeline.chunk_processors) == 0

    def test_pipeline_with_transformations(self):
        """Test pipeline with transformations."""

        def transform1(x):
            return x * 2

        def transform2(x):
            return x + 1

        pipeline = StreamPipeline(
            source=MemoryStreamSource([]), transformations=[transform1, transform2]
        )

        assert len(pipeline.transformations) == 2
        assert pipeline.transformations[0] == transform1
        assert pipeline.transformations[1] == transform2


def _records(*values: int) -> list[dict[str, int]]:
    """Records the FSM can run: a record is a mapping, not a bare value."""
    return [{"value": value} for value in values]


class TestStreamExecutor:
    """Test suite for StreamExecutor class."""

    @pytest.fixture
    def simple_fsm(self):
        """Create a simple FSM for testing."""
        from dataknobs_fsm.core.state import StateDefinition, StateType

        # Create network
        network = StateNetwork(name="main")

        # Create and add states
        start_state = StateDefinition(name="start", type=StateType.START)
        end_state = StateDefinition(name="end", type=StateType.END)

        network.add_state(start_state, initial=True)
        network.add_state(end_state, final=True)

        # Add arc from start to end
        network.add_arc("start", "end")

        # Create FSM
        fsm = FSM(name="test_fsm")
        fsm.add_network(network)

        return fsm

    @pytest.fixture
    def stream_config(self):
        """Create a stream configuration."""
        return StreamConfig(
            chunk_size=100, parallelism=2, memory_limit_mb=128, backpressure_threshold=0.8
        )

    def test_executor_initialization(self, simple_fsm, stream_config):
        """Test StreamExecutor initialization."""
        executor = StreamExecutor(
            fsm=simple_fsm, stream_config=stream_config, enable_backpressure=True
        )

        assert executor.fsm == simple_fsm
        assert executor.stream_config == stream_config
        assert executor.enable_backpressure is True
        assert executor._memory_limit == 128 * 1024 * 1024
        assert executor._backpressure_threshold == 0.8

    def test_executor_default_config(self, simple_fsm):
        """Test executor with default configuration."""
        executor = StreamExecutor(fsm=simple_fsm)

        assert executor.stream_config is not None
        assert isinstance(executor.stream_config, StreamConfig)
        assert executor.enable_backpressure is True

    def test_executor_with_progress_callback(self, simple_fsm):
        """Test executor with progress callback."""

        def callback(progress):
            pass

        executor = StreamExecutor(fsm=simple_fsm, progress_callback=callback)

        assert executor.progress_callback is callback

    def test_execute_stream_basic(self, simple_fsm, stream_config):
        """Every record runs through the FSM and reaches the sink."""
        executor = StreamExecutor(fsm=simple_fsm, stream_config=stream_config)
        sink = MemoryStreamSink()
        records = _records(1, 2, 3, 4, 5, 6)

        result = executor.execute_stream(
            StreamPipeline(source=MemoryStreamSource(records, chunk_size=3), sink=sink)
        )

        assert result["chunks_processed"] == 2
        assert result["total_processed"] == 6
        assert result["successful"] == 6
        assert result["failed"] == 0
        assert sink.records == records

    def test_execute_stream_with_transformations(self, simple_fsm):
        """Each transformation runs on each record, in order, before the FSM."""
        executor = StreamExecutor(fsm=simple_fsm)
        sink = MemoryStreamSink()
        transform_calls = []

        def transform1(record):
            transform_calls.append(("transform1", record["value"]))
            return {"value": record["value"] * 2}

        def transform2(record):
            transform_calls.append(("transform2", record["value"]))
            return {"value": record["value"] + 1}

        result = executor.execute_stream(
            StreamPipeline(
                source=MemoryStreamSource(_records(1, 2)),
                sink=sink,
                transformations=[transform1, transform2],
            )
        )

        assert transform_calls == [
            ("transform1", 1),
            ("transform2", 2),
            ("transform1", 2),
            ("transform2", 4),
        ]
        assert result["successful"] == 2
        assert sink.records == _records(3, 5)

    def test_execute_stream_with_chunk_processors(self, simple_fsm):
        """Each chunk passes through the chunk processors before its records run."""
        executor = StreamExecutor(fsm=simple_fsm)
        processor_calls = []

        def chunk_processor(chunk: StreamChunk) -> StreamChunk:
            processor_calls.append(chunk.chunk_id)
            return chunk

        executor.execute_stream(
            StreamPipeline(
                source=MemoryStreamSource(_records(1, 2, 3, 4), chunk_size=2),
                chunk_processors=[chunk_processor],
            )
        )

        assert processor_calls == ["chunk_0", "chunk_1"]

    def test_execute_stream_with_progress_callback(self, simple_fsm):
        """The callback hears the running totals once per chunk."""
        progress_updates = []

        def progress_callback(progress):
            progress_updates.append(
                {"chunks": progress.chunks_processed, "records": progress.records_processed}
            )

        executor = StreamExecutor(fsm=simple_fsm, progress_callback=progress_callback)

        executor.execute_stream(
            StreamPipeline(source=MemoryStreamSource(_records(1, 2, 3, 4), chunk_size=2))
        )

        assert progress_updates == [
            {"chunks": 1, "records": 2},
            {"chunks": 2, "records": 4},
        ]

    def test_times_come_from_the_executors_clock(self, simple_fsm):
        """Each chunk is stamped from the given clock, and the duration measured on it."""
        clock = SteppedClock(1000.0)
        stamps = []

        def progress_callback(progress):
            stamps.append(progress.last_chunk_time)
            clock.now += 10.0

        executor = StreamExecutor(fsm=simple_fsm, progress_callback=progress_callback, clock=clock)

        result = executor.execute_stream(
            StreamPipeline(source=MemoryStreamSource(_records(1, 2, 3, 4), chunk_size=2))
        )

        assert stamps == [1000.0, 1010.0]
        assert result["duration"] == 20.0

    @pytest.mark.asyncio
    async def test_async_duration_comes_from_the_executors_clock(self, simple_fsm):
        """The async executor measures its duration on the given clock too."""
        clock = SteppedClock(1000.0)

        def progress_callback(progress):
            clock.now += 10.0

        executor = AsyncStreamExecutor(
            fsm=simple_fsm, progress_callback=progress_callback, clock=clock
        )

        result = await executor.execute_stream(source=_records(1, 2, 3, 4), chunk_size=2)

        assert result.total_processed == 4
        assert result.duration == 20.0
        assert result.throughput == 0.2

    def test_should_apply_backpressure_disabled(self, simple_fsm):
        """Test backpressure check when disabled."""
        executor = StreamExecutor(fsm=simple_fsm, enable_backpressure=False)

        # Even with high memory usage, should not apply backpressure
        executor._memory_usage = 999999999
        assert executor._should_apply_backpressure() is False

    def test_should_apply_backpressure_under_threshold(self, simple_fsm):
        """Test backpressure check under threshold."""
        stream_config = StreamConfig(memory_limit_mb=100, backpressure_threshold=0.8)

        executor = StreamExecutor(
            fsm=simple_fsm, stream_config=stream_config, enable_backpressure=True
        )

        # Under threshold
        executor._memory_usage = 50 * 1024 * 1024  # 50 MB
        assert executor._should_apply_backpressure() is False

    def test_should_apply_backpressure_over_threshold(self, simple_fsm):
        """Test backpressure check over threshold."""
        stream_config = StreamConfig(memory_limit_mb=100, backpressure_threshold=0.8)

        executor = StreamExecutor(
            fsm=simple_fsm, stream_config=stream_config, enable_backpressure=True
        )

        # Over memory limit
        executor._memory_usage = 101 * 1024 * 1024  # 101 MB (over 100MB limit)
        assert executor._should_apply_backpressure() is True
