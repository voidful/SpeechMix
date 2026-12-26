"""Check SpeechMix path,text CSVs and preview the training split without a model."""
import argparse
import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


RATE = 16000


def load_audio(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(f"{path}: expected nonempty finite audio")
    mono = samples.mean(axis=1)
    if rate == RATE:
        return mono
    factor = math.gcd(rate, RATE)
    return resample_poly(mono, RATE // factor, rate // factor)


def read_pairs(csv_path, max_seconds=20, decode=False):
    """Validate local pairs and apply the trainer's duration filter before splitting."""
    source = Path(csv_path).resolve()
    rows = []
    excluded = 0
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames or []
        if not {"path", "text"} <= set(fields) or len(fields) != len(set(fields)):
            raise ValueError(f"{source}: expected a path,text header with unique names")
        for row in reader:
            where = f"{source}:{reader.line_num}"
            if None in row or not (row["path"] or "").strip() or not (row["text"] or "").strip():
                raise ValueError(f"{where}: expected a path and nonblank text (quote embedded commas)")
            path = source.parent / row["path"]
            if not path.is_file() and Path(row["path"]).is_file():
                # Older manifests used paths relative to the command's working directory.
                path = Path(row["path"])
            if not path.is_file():
                raise ValueError(f"{where}: file not found: {path}")
            try:
                info = sf.info(path)
                if info.frames <= 0:
                    raise ValueError("empty audio")
                if decode:
                    audio = load_audio(path)
                    if not np.any(audio):
                        print(f"{where}: {path.name}: silent recording after mono mixdown "
                              "(all samples are zero)", file=sys.stderr)
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"{where}: cannot decode {path}: {exc}") from exc
            if max_seconds and not RATE < math.ceil(info.frames * RATE / info.samplerate) < max_seconds * RATE:
                if decode:
                    print(f"{where}: {path.name}: excluded {info.frames / info.samplerate:.4f}s "
                          f"(expected 1s < duration < {max_seconds}s after resampling)", file=sys.stderr)
                excluded += 1
                continue
            rows.append({"path": str(path.resolve()), "text": row["text"]})
    if not rows:
        raise ValueError(f"{source}: no usable pairs ({excluded} outside duration bounds)")
    return rows, excluded


def split_pairs(rows, seed=42):
    """Hold out 10% of distinct recording paths, keeping repeat annotations together."""
    paths = sorted({row["path"] for row in rows})
    if len(paths) < 2:
        raise ValueError("Training requires at least two distinct usable audio paths")
    random.Random(seed).shuffle(paths)
    held_out = set(paths[:math.ceil(len(paths) / 10)])
    train = [row for row in rows if row["path"] not in held_out]
    valid = [row for row in rows if row["path"] in held_out]
    return train, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_input_length_in_sec", type=int, default=20)
    args = parser.parse_args()
    try:
        rows, excluded = read_pairs(args.csv, args.max_input_length_in_sec, decode=True)
        distinct = len({r["path"] for r in rows})
        print(f"{len(rows)} usable pairs, {distinct} distinct paths, {excluded} excluded. Mono {RATE} Hz.")
        if distinct == 1:
            print("Preview only. Training needs a second distinct recording.")
            return
        train, valid = split_pairs(rows, args.seed)
        overlap = {r["path"] for r in train} & {r["path"] for r in valid}
        print(f"train={len(train)} validation={len(valid)} path overlap={len(overlap)}")
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
