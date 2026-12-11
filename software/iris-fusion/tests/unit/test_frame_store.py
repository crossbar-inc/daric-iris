import numpy as np
import pytest

from iris_core.frame_store import FrameStore, FrameStoreError
from iris_core.hashing import raster_sha256


def test_slots_follow_ascending_ordinal_and_frames_are_read_only(tmp_path):
    rng = np.random.default_rng(0)
    frames = {o: rng.integers(0, 256, (12, 16), dtype=np.uint8) for o in (14, 2, 9)}
    store = FrameStore.build(tmp_path / "store", [(o, f, o * 100.0) for o, f in frames.items()])
    assert [r.ordinal for r in store.records] == [2, 9, 14] and [r.slot for r in store.records] == [0, 1, 2]
    for r in store.records:
        arr = store.frame(r.slot)
        assert np.array_equal(arr, frames[r.ordinal]) and r.raster_sha256 == raster_sha256(frames[r.ordinal])
        with pytest.raises(ValueError):
            arr[0, 0] = 1  # memory map opened read-only: canonical samples cannot be modified in place
    assert store.verify_hashes() == []
    assert store.slot_for_ordinal(9) == 1


def test_rejects_bad_inputs(tmp_path):
    with pytest.raises(FrameStoreError):
        FrameStore.build(tmp_path / "a", [])
    with pytest.raises(FrameStoreError):
        FrameStore.build(tmp_path / "b", [(1, np.zeros((4, 4), np.uint8), None), (1, np.zeros((4, 4), np.uint8), None)])
    with pytest.raises(FrameStoreError):
        FrameStore.build(tmp_path / "c", [(1, np.zeros((4, 4), np.uint8), None), (2, np.zeros((4, 5), np.uint8), None)])
    with pytest.raises(FrameStoreError):
        FrameStore.build(tmp_path / "d", [(1, np.zeros((4, 4), np.float32), None)])


def test_streaming_build_equals_build_and_requires_decode_order(tmp_path):
    rng = np.random.default_rng(1)
    items = [(o, rng.integers(0, 256, (12, 16), dtype=np.uint8), o * 33.3) for o in (2, 9, 14)]
    a = FrameStore.build(tmp_path / "a", items)
    b = FrameStore.build_streaming(tmp_path / "b", iter(items))
    assert [(r.slot, r.ordinal, r.time_ms, r.raster_sha256) for r in a.records] == \
           [(r.slot, r.ordinal, r.time_ms, r.raster_sha256) for r in b.records]
    assert all(np.array_equal(a.frame(s), b.frame(s)) for s in range(3)) and b.verify_hashes() == []
    with pytest.raises(FrameStoreError):
        b._add(20, items[0][1], None)  # sealed
    with pytest.raises(FrameStoreError):
        FrameStore.build_streaming(tmp_path / "c", iter([items[1], items[0]]))
    with pytest.raises(FrameStoreError):
        FrameStore.build_streaming(tmp_path / "d", iter([]))
