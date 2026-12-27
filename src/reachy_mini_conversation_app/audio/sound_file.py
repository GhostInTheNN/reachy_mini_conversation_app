"""Decode a sound file into samples the app pushes to the speaker itself, at a volume of its own.

The SDK plays a file only at the speaker's volume (``play_sound``), and ``/api/volume`` sets it for everything.
"""

import numpy as np
from numpy.typing import NDArray


DECODE_TIMEOUT_S = 10.0


def decode_sound_file(path: str, sample_rate: int) -> NDArray[np.float32]:
    """Return the sound at ``path`` as mono float32 samples at ``sample_rate``, decoded with GStreamer.

    Raises if GStreamer is unavailable or the file cannot be decoded.
    """
    # GStreamer's Python bindings come with the system's GStreamer, not from pip: imported only when needed, so
    # the app runs without them (the SDK's own GStreamer media backend needs them too).
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    pipeline = Gst.parse_launch(
        "filesrc name=source ! decodebin ! audioconvert ! audioresample ! "
        f"audio/x-raw,format=F32LE,channels=1,rate={int(sample_rate)},layout=interleaved ! "
        "appsink name=sink sync=false"
    )
    pipeline.get_by_name("source").set_property("location", path)
    sink = pipeline.get_by_name("sink")
    chunks: list[NDArray[np.float32]] = []
    try:
        # A missing or unreadable file fails here: read its error now rather than wait out the pull timeout.
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            error = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
            raise RuntimeError(error.parse_error()[0].message if error is not None else f"cannot play {path}")
        while True:
            sample = sink.emit("try-pull-sample", int(DECODE_TIMEOUT_S * Gst.SECOND))
            if sample is None:
                break
            buffer = sample.get_buffer()
            mapped, info = buffer.map(Gst.MapFlags.READ)
            if mapped:
                try:
                    chunks.append(np.frombuffer(info.data, dtype=np.float32).copy())
                finally:
                    buffer.unmap(info)
        error = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
        if error is not None:
            raise RuntimeError(error.parse_error()[0].message)
        if not sink.get_property("eos"):
            raise TimeoutError(f"decoding took longer than {DECODE_TIMEOUT_S:.0f} s")
    finally:
        pipeline.set_state(Gst.State.NULL)
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
