"""Exploratory probe 16: real lossless coders on the ECG probe records.

Unreviewed.  Writes the first 100000 samples of signal 0 as signed 16-bit
mono PCM (ADC value minus 1024), compresses with FLAC and WavPack, checks
the round trip, and prints real file bits per sample including container.

Usage: probe16_external_coders.py RECORD [RECORD ...]
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from probe8_ecg import ROOT, read_212  # noqa: E402

N = 100_000
for rec in sys.argv[1:]:
    adc = read_212(ROOT / f"data/physionet_mitdb/{rec}.dat")[:N]
    pcm = (adc - 1024).astype("<i2").tobytes()
    with tempfile.TemporaryDirectory() as tmp:
        wav = f"{tmp}/x.wav"
        with wave.open(wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(pcm)
        run = lambda *a: subprocess.run(a, check=True)  # noqa: E731
        run("flac", "--silent", "--force", "-8", "-e", "-p", "-o", f"{tmp}/x.flac", wav)
        run("flac", "--silent", "--force", "-d", "-o", f"{tmp}/x.flac.wav", f"{tmp}/x.flac")
        run("wavpack", "-q", "-y", "-hh", "-x6", wav, "-o", f"{tmp}/x.wv")
        run("wvunpack", "-q", "-y", f"{tmp}/x.wv", "-o", f"{tmp}/x.wv.wav")
        bits = {}
        for ext in ("flac", "wv"):
            with wave.open(f"{tmp}/x.{ext}.wav", "rb") as w:
                assert w.readframes(N) == pcm, ext
            bits[ext] = 8 * os.path.getsize(f"{tmp}/x.{ext}") / N
    print(f"record {rec}: FLAC {bits['flac']:.3f}  WavPack {bits['wv']:.3f} bits/sample "
          "(real bytes, round trip verified)", flush=True)
