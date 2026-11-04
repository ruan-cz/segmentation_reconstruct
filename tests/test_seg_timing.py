import pytest

from utils import seg_timing


def test_stage_totals_exclude_user_input_and_distinguish_self_time(monkeypatch, capsys):
    clock = [0.]
    monkeypatch.setattr(seg_timing, 'perf_counter', lambda: clock[0])
    stats = {}
    def answer(prompt):
        clock[0] += 5.
        return 'y'
    with seg_timing.SegTimings(verbose=False, stats=stats):
        with seg_timing.stage('outer'):
            clock[0] += 1.
            with seg_timing.stage('inner'):
                assert seg_timing.read_answer(answer, 'continue') == 'y'
                clock[0] += 2.
            clock[0] += 1.
    assert stats['wall_seconds'] == 9. and stats['input_seconds'] == 5.
    assert stats['compute_seconds'] == 4.
    assert stats['stages']['outer'] == dict(calls=1, seconds=4., self_seconds=2.)
    assert stats['stages']['inner'] == dict(calls=1, seconds=2., self_seconds=2.)
    assert not capsys.readouterr().out


def test_timing_records_failure_and_restores_context():
    stats = {}
    with pytest.raises(ValueError, match='expected'):
        with seg_timing.SegTimings(verbose=False, stats=stats):
            with seg_timing.stage('failed'):
                raise ValueError('expected')
    assert stats['status'] == 'error' and stats['stages']['failed']['calls'] == 1
    assert seg_timing._active.get() is None


@pytest.mark.parametrize("nested", [False, True])
def test_pipeline_timing_covers_unstaged_work_and_uses_only_seg_time(nested, monkeypatch, capsys):
    clock = [0.]
    monkeypatch.setattr(seg_timing, 'perf_counter', lambda: clock[0])
    stats = {}

    @seg_timing.timed('prepare')
    def prepare():
        clock[0] += 2.

    @seg_timing.timed_pipeline
    def pipeline(*, verbose=True, timing_stats=None):
        clock[0] += 1.
        prepare()
        def answer(prompt):
            clock[0] += 5.
            return '1'
        assert seg_timing.read_answer(answer, 'select reference') == '1'
        clock[0] += 1.

    if nested:
        with seg_timing.SegTimings(stats=stats):
            pipeline()
    else:
        pipeline(timing_stats=stats)
    assert stats['compute_seconds'] == 4. and stats['input_seconds'] == 5.
    assert stats['stages']['pipeline'] == dict(calls=1, seconds=4., self_seconds=2.)
    assert stats['stages']['prepare'] == dict(calls=1, seconds=2., self_seconds=2.)
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(line.startswith('[SEG-TIME]') for line in lines)
