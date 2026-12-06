"""Native ADC streams and actual lossless file sizes for CT-2."""

from __future__ import annotations

import hashlib
import random
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from .quantization import UniformQuantizer

GRID = UniformQuantizer(-1024 / 50, 1023 / 50, 11)
CAL_RECORDS = (100, 112, 208)
RECORDS = (
    *range(100, 110),
    *range(111, 120),
    *range(121, 125),
    200,
    201,
    202,
    203,
    205,
    207,
    208,
    209,
    210,
    212,
    213,
    214,
    215,
    217,
    219,
    220,
    221,
    222,
    223,
    228,
    230,
    231,
    232,
    233,
    234,
)
_POOL = sorted(set(RECORDS) - {*CAL_RECORDS, 202})
RECORD_DRAW = tuple(random.Random(20261205).sample(_POOL, 44))
# MIT-BIH introductory documentation lists these four records as paced.
_PACED = {102, 104, 107, 217}


@dataclass(frozen=True)
class Record:
    adc: Tensor
    sample_rate: int
    lead: str
    paced: bool
    raw_sha256: str
    header_sha256: str


def read_record(directory: Path, number: int) -> Record:
    """Read signal zero from a two-channel MIT-BIH format-212 record."""
    header = (directory / f"{number}.hea").read_bytes()
    lines = header.decode("ascii").splitlines()
    name, channels, frequency, count = lines[0].split()[:4]
    specs = [line.split() for line in lines[1:3]]
    filename = f"{number}.dat"
    if (
        name != str(number)
        or int(channels) != 2
        or len(specs) != 2
        or any(len(spec) < 9 or spec[:2] != [filename, "212"] for spec in specs)
    ):
        raise ValueError(f"ECG {number}: expected two interleaved format-212 signals")
    frames = int(count)
    rate = int(frequency)
    raw = (directory / filename).read_bytes()
    if frames < 1 or rate < 1 or len(raw) != frames * 3:
        raise ValueError(f"ECG {number}: invalid recording length or sample rate")
    low, middle, high = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, 3).T
    adc = low.int() | ((middle.int() & 15) << 8)
    other = high.int() | ((middle.int() & 240) << 4)
    for values, spec in zip((adc, other), specs, strict=True):
        values.sub_((values >= 2048).int() * 4096)
        checksum = (int(values.sum()) + 32768) % 65536 - 32768
        if int(values[0]) != int(spec[5]) or checksum != int(spec[6]):
            raise ValueError(f"ECG {number}, {spec[-1]}: initial sample or checksum mismatch")
    return Record(
        adc.long(),
        rate,
        specs[0][-1],
        number in _PACED,
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(header).hexdigest(),
    )


def _run(*args: str | Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(args, check=True, capture_output=True)


def _version(program: str) -> str:
    result = _run(program, "--version")
    for line in (result.stdout + result.stderr).decode().splitlines():
        line = line.strip()
        if line.startswith((f"{program} ", f"{program},")):
            return line
    raise ValueError(f"{program}: version not found in --version output")


def _flac_optional_metadata_bytes(path: Path) -> int:
    """Account for FLAC padding and seektable without changing the encoded file."""
    optional = 0
    size = path.stat().st_size
    with path.open("rb") as stream:
        if stream.read(4) != b"fLaC":
            raise ValueError("invalid FLAC signature")
        while True:
            header = stream.read(4)
            if len(header) != 4:
                raise ValueError("truncated FLAC metadata header")
            kind = header[0] & 127
            length = int.from_bytes(header[1:], "big")
            if stream.tell() + length > size:
                raise ValueError("truncated FLAC metadata block")
            stream.seek(length, 1)
            if kind in (1, 3):
                optional += 4 + length
            if header[0] & 128:
                return optional


def external_versions() -> dict[str, dict[str, str]]:
    versions = {}
    for encoder, decoder in (
        ("flac", "flac"),
        ("wavpack", "wvunpack"),
        ("xz", "xz"),
        ("bzip2", "bzip2"),
    ):
        if not shutil.which(encoder) or not shutil.which(decoder):
            versions[encoder] = {"status": "unavailable"}
        else:
            versions[encoder] = {"status": "available", "version": _version(encoder)}
            if decoder != encoder:
                versions[encoder]["decoder_version"] = _version(decoder)
    return versions


def external_scores(
    adc: Tensor, sample_rate: int, versions: dict[str, dict[str, str]]
) -> dict[str, dict]:
    """Measure file sizes, including headers; verify every decoded PCM sample."""
    pcm = (adc - 1024).numpy().astype("<i2").tobytes()
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="ct2-codecs-") as temp:
        root = Path(temp)
        wav = root / "input.wav"
        decoded = root / "decoded.wav"
        with wave.open(str(wav), "wb") as stream:
            stream.setparams((1, 2, sample_rate, len(adc), "NONE", "not compressed"))
            stream.writeframes(pcm)
        for coder, provenance in versions.items():
            results[coder] = dict(provenance)
            if provenance["status"] == "unavailable":
                continue
            extension = "wv" if coder == "wavpack" else coder
            output = root / f"encoded.{extension}"
            start = perf_counter()
            if coder == "flac":
                _run(coder, "--silent", "-8", "-e", "-p", "-o", output, wav)
            elif coder == "wavpack":
                _run(coder, "-q", "-hh", "-x6", wav, "-o", output)
            elif coder in ("xz", "bzip2"):
                option = "-9ec" if coder == "xz" else "-9c"
                output.write_bytes(
                    subprocess.run(
                        [coder, option], input=pcm, check=True, capture_output=True
                    ).stdout
                )
            else:
                raise ValueError(f"Unknown external coder: {coder}")
            seconds = perf_counter() - start
            if coder in ("flac", "wavpack"):
                if coder == "flac":
                    _run(coder, "--silent", "-d", "-f", "-o", decoded, output)
                else:
                    _run("wvunpack", "-q", "-y", output, "-o", decoded)
                with wave.open(str(decoded), "rb") as stream:
                    metadata = (
                        stream.getnchannels(),
                        stream.getsampwidth(),
                        stream.getframerate(),
                    )
                    if metadata != (1, 2, sample_rate):
                        raise ValueError(f"{coder}: PCM metadata changed on round trip")
                    actual = stream.readframes(stream.getnframes())
            else:
                actual = _run(coder, "-dc", output).stdout
            if actual != pcm:
                raise ValueError(f"{coder}: PCM samples changed on round trip")
            size = output.stat().st_size
            results[coder].update(bytes=size, bps=8 * size / len(adc), seconds=seconds)
            if coder == "flac":
                optional = _flac_optional_metadata_bytes(output)
                results[coder].update(
                    padding_and_seektable_bytes=optional,
                    bytes_without_padding_and_seektable=size - optional,
                    bps_without_padding_and_seektable=8 * (size - optional) / len(adc),
                )
    return results
