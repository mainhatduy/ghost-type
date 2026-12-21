"""Prepare a local research cache of Feit, Weir & Oulasvirta (CHI 2016), CC BY-NC 4.0.

Accept either Motion Capture.zip or byte ranges from Zenodo record 4047775.
Coordinates are dorsal skin markers, not measured bone centers.
"""

import argparse
import csv
import io
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from research.sim_v1.keyboard import VOCAB_TOKENS, VirtualKeyboard

CREDIT = (
    "How We Type: Movement Strategies and Performance in Everyday Typing. "
    "Anna Maria Feit, Daryl Weir, Antti Oulasvirta, CHI 2016. "
    "https://doi.org/10.5281/zenodo.4047775 · CC BY-NC 4.0 · "
    "https://creativecommons.org/licenses/by-nc/4.0/ · "
    "Filtered, remapped and retimed by GhostType. Noncommercial PoC research only."
)
CODES = {
    "period": ".",
    "comma": ",",
    "apostrophe": "'",
    "question": "?",
    "exclam": "!",
    "minus": "-",
    "backspace": "backspace",
}
LABELS = [
    f"Hands_{hand}_{finger}4"
    for hand, fingers in (("L", "LRMIT"), ("R", "TIMRL"))
    for finger in fingers
]


def member(root, uid):
    path = root / "Motion Capture.zip"
    if path.exists():
        with zipfile.ZipFile(path) as z:
            return z.read(next(n for n in z.namelist() if "/" + uid + "_" in n))
    # A range contains one or more local ZIP entries. Validate size and CRC before parsing.
    for fragment in sorted(root.glob("*-*.bin")):
        with fragment.open("rb") as f:
            while (raw := f.read(30)) and len(raw) == 30:
                sig, _, _, method, _, _, crc, n, total, nname, nextra = struct.unpack(
                    "<4s5H3I2H", raw
                )
                if sig != b"PK\x03\x04":
                    break
                name = f.read(nname).decode()
                f.seek(nextra, 1)
                if "/" + uid + "_" in name and method == 8:
                    content = zlib.decompress(f.read(n), -15)
                    if len(content) != total or zlib.crc32(content) != crc:
                        raise ValueError(f"CRC mismatch: {name}")
                    return content
                f.seek(n, 1)
    raise FileNotFoundError(f"No matching recording for {uid}")


def read_capture(raw):
    src = io.TextIOWrapper(io.BytesIO(raw), encoding="latin1")
    if "240.000000" not in next(src):
        raise ValueError("Expected a 240 Hz capture")
    next(src)
    rows = csv.reader(src, delimiter="\t", quoting=csv.QUOTE_NONE)
    header = next(rows)
    ids = [
        header.index(f"Hands_{h}_{m}_{axis}")
        for h in "LR"
        for m in ["Win", "Wout"] + [d + str(k) for d in "TIMRL" for k in range(1, 5)]
        for axis in "xzy"
    ]
    keys = []
    positions = []
    for t, row in enumerate(rows):
        if len(row) != len(header):
            raise ValueError(f"Malformed row {t}")
        positions.append([row[i] for i in ids])
        symbol = row[7].lower()
        token = CODES.get(symbol, symbol)
        if token in VOCAB_TOKENS and row[10] in LABELS:
            keys.append((t, token, LABELS.index(row[10]), int(row[3])))
    xyz = np.array(positions, dtype=np.float64).reshape(-1, 2, 22, 3)
    xyz[(xyz == 0).all(-1)] = np.nan
    world = np.concatenate((np.mean(xyz[:, :, :2], axis=2, keepdims=True), xyz[:, :, 2:]), axis=2)
    return world, keys


def clean(world, keys):
    # Reject missing markers, isolated spikes and swaps that change bone lengths sharply.
    parent = np.array([0 if i % 4 == 1 else i - 1 for i in range(1, 21)])
    length = np.linalg.norm(world[:, :, 1:] - world[:, :, parent], axis=-1)
    median = np.nanmedian(length, axis=0)
    valid = np.isfinite(world).all(-1)
    valid[:, :, 1:] &= abs(length - median) < np.maximum(0.009, median * 0.28)
    valid &= np.max(abs(world), axis=-1) < 1.0
    times = np.arange(len(world))
    repaired = np.zeros_like(world)
    for h in range(2):
        for j in range(21):
            good = valid[:, h, j]
            if good.mean() < 0.65:
                raise ValueError(f"Too many missing markers at hand {h} marker {j}")
            for axis in range(3):
                repaired[:, h, j, axis] = np.interp(times, times[good], world[good, h, j, axis])
    # Filter before decimation. Preserve short movements near strokes.
    smooth = gaussian_filter1d(repaired, 2.2, axis=0, mode="nearest")
    offsets = []
    for t, token, f, _ in keys:
        if token.isalpha() and len(token) == 1:
            tip = smooth[t, int(f >= 5), 4 + 4 * (4 - f if f < 5 else f - 5)]
            offsets.append(tip - VirtualKeyboard().key_world_pos(token))
    smooth -= np.median(offsets, axis=0)
    return smooth, valid


def prepare(root, uid):
    world, keys = read_capture(member(root, uid))
    smooth, valid = clean(world, keys)
    t, k, f, phrase = zip(*keys, strict=True)
    path = root / f"{uid}.npz"
    np.savez_compressed(
        path,
        world=smooth.astype(np.float32),
        valid=valid,
        frame=t,
        token=k,
        finger=f,
        phrase=phrase,
        credit=CREDIT,
    )
    print(uid, len(world), "frames", len(keys), "events", round(100 * valid.mean(), 2), "% valid")
    print("Hand centers (mm)", np.round(np.median(smooth[:, :, 0], axis=0) * 1000))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uid", nargs="+")
    parser.add_argument("--root", type=Path, default=Path("outputs/reference"))
    args = parser.parse_args()
    for uid in args.uid:
        prepare(args.root, uid)
