"""Pass 2 of ingest (r3 §7.2): the candidates' canonical frames are cached with their noise proxies. Since IRIS-037
P1.7 the proxies are computed on a small pool while decoding continues; values and order must be those of computing
them in line."""

import numpy as np
import pytest

from iris_core import ingest
from iris_core.analysis import noise_proxy, to_float
from iris_core.config import resolve_config

from ..conftest import textured_frames


def _noisy_frames(n: int = 9) -> list[np.ndarray]:
    rng = np.random.default_rng(4)
    return [np.clip(f.astype(np.int16) + rng.normal(0, 1.5 + 0.5 * i, f.shape).round().astype(np.int16), 0, 255).astype(np.uint8)
            for i, f in enumerate(textured_frames(n=n, h=192, w=256, seed=11))]


@pytest.mark.parametrize("threads,in_flight", [(ingest.NOISE_THREADS, ingest.NOISE_IN_FLIGHT), (1, 1)])
def test_noise_proxies_off_the_decode_thread_equal_the_inline_ones(clip_factory, tmp_path, monkeypatch, threads, in_flight):
    monkeypatch.setattr(ingest, "NOISE_THREADS", threads)
    monkeypatch.setattr(ingest, "NOISE_IN_FLIGHT", in_flight)
    cfg = resolve_config()
    clip = clip_factory(frames=_noisy_frames())
    idx = ingest.index_video(clip, cfg)
    wanted = [e.ordinal for e in idx.entries][1::2] + [idx.entries[0].ordinal]  # not in decode order on purpose
    seen: list[tuple[int, int]] = []
    store, noise = ingest.store_candidates(idx, wanted, tmp_path / "cache", cfg,
                                           progress=lambda stage, done, total: seen.append((done, total)))
    inline = {r.ordinal: noise_proxy(to_float(np.asarray(store.frame(r.slot)))) for r in store.records}  # decode order
    assert list(noise) == list(inline) == sorted(wanted)  # same keys, in decode order
    assert noise == inline and all(v is not None for v in noise.values())
    assert seen == [(i, len(wanted)) for i in range(1, len(wanted) + 1)]
