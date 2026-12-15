import json
from pathlib import Path

import numpy as np

RATE, CHANNELS = 30000, 8
STREAM = "RHD_Rec_Controller-100.Rhythm Data"
SETTINGS = '<?xml version="1.0"?><SETTINGS><INFO><VERSION>0.6.7</VERSION><DATE>2 Nov 2026 14:45:34</DATE></INFO></SETTINGS>'


def oebin() -> dict:
    channels = [{"channel_name": f"CH{i + 1}", "description": "", "identifier": "", "history": "", "bit_volts": 0.195, "units": "uV"}
                for i in range(CHANNELS)]
    return {"GUI version": "0.6.7", "continuous": [{"folder_name": STREAM + "/", "sample_rate": RATE, "source_processor_name": "RHD Rec Controller",
            "source_processor_id": 100, "stream_name": "Rhythm Data", "recorded_processor": "Record Node", "recorded_processor_id": 108,
            "num_channels": CHANNELS, "channels": channels}], "events": [], "spikes": []}


def make(root, seconds=(20, 15), gaps=(60,), artifact=(1, 5.0, 5.5), seed=0) -> Path:
    """`<date>/Record Node 108/experiment1/recording<i>/continuous/<stream>/` with noise, and one big artifact (recording, start s, stop s)."""
    rng = np.random.default_rng(seed)
    node = Path(root) / "2026-11-02_14-45-34" / "Record Node 108"
    (node / "experiment1").mkdir(parents=True, exist_ok=True)
    (node / "settings.xml").write_text(SETTINGS)
    wall_ms, first = 1_793_659_534_000, 1000
    for i, sec in enumerate(seconds):
        rec = node / "experiment1" / f"recording{i + 1}"
        data = rec / "continuous" / STREAM
        data.mkdir(parents=True, exist_ok=True)
        x = rng.normal(0, 50, (sec * RATE, CHANNELS))
        if artifact[0] == i:
            x[int(artifact[1] * RATE): int(artifact[2] * RATE)] += 8000
        x.astype(np.int16).tofile(data / "continuous.dat")
        samples = np.arange(first, first + sec * RATE, dtype=np.int64)
        np.save(data / "sample_numbers.npy", samples)
        np.save(data / "timestamps.npy", samples / RATE)
        (rec / "structure.oebin").write_text(json.dumps(oebin(), indent=2))
        (rec / "sync_messages.txt").write_text(f"Software Time (milliseconds since midnight Jan 1st 1970 UTC): {wall_ms}\n"
                                               f"Start Time for RHD Rec Controller (100) - Rhythm Data @ {RATE} Hz: {first}\n")
        ttl = rec / "events" / "RHD_Rec_Controller-100.Rhythm Data" / "TTL"
        ttl.mkdir(parents=True, exist_ok=True)
        for f, v in [("sample_numbers", samples[[0, -1]]), ("timestamps", samples[[0, -1]] / RATE), ("states", np.array([1, -1])), ("full_words", np.array([1, 0]))]:
            np.save(ttl / f"{f}.npy", v)
        wall_ms += (sec + (gaps[i] if i < len(gaps) else 0)) * 1000
        first += (sec + (gaps[i] if i < len(gaps) else 0)) * RATE
    return node
