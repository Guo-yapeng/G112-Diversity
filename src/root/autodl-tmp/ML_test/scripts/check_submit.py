"""Validate or package one prediction TXT for every test image."""
import argparse
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def rows(text, name, prediction=True):
    lines = text.splitlines()
    if prediction and len(lines) > 100:
        raise ValueError(f"{name}: exceeds 100 predictions")
    boxes = []
    for number, line in enumerate(lines, 1):
        try:
            fields = line.split()
            if len(fields) != (6 if prediction else 5):
                raise ValueError("wrong field count")
            cls = int(fields[0])
            values = [float(s) for s in fields[1:]]
            if not 0 <= cls < 12 or not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                raise ValueError("invalid class, coordinate or confidence")
            if values[2] == 0 or values[3] == 0:
                raise ValueError("zero-area box")
        except ValueError as exc:
            raise ValueError(f"{name}, line {number}: {exc}") from exc
        boxes.append((cls, *values))
    return boxes


def check_names(names, expected):
    actual = set(names)
    if actual != expected or len(names) != len(expected):
        raise ValueError(f"File mismatch: missing={sorted(expected-actual)[:5]}, "
                         f"extra={sorted(actual-expected)[:5]}, entries={len(names)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Prediction directory or existing results.zip")
    parser.add_argument("--output", type=Path, help="Create results.zip from a prediction directory")
    args = parser.parse_args()
    expected = {p.stem + ".txt" for p in (ROOT / "datasets/test/visible").iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    if len(expected) != 1000:
        raise ValueError(f"Expected 1000 test IDs, got {len(expected)}")
    if args.source.is_dir():
        check_names([p.name for p in args.source.iterdir()], expected)
        contents = {}
        for name in sorted(expected):
            data = (args.source / name).read_bytes()
            rows(data.decode("utf-8-sig"), name)
            contents[name] = data
        if args.output:
            if args.output.name != "results.zip":
                raise ValueError("Output must be named results.zip")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
                    for name, data in contents.items():
                        archive.writestr(name, data)
                temp.replace(args.output)
            finally:
                temp.unlink(missing_ok=True)
    else:
        if args.source.name != "results.zip" or args.output:
            raise ValueError("Supply results.zip alone for archive validation")
        with ZipFile(args.source) as archive:
            check_names(archive.namelist(), expected)
            for name in sorted(expected):
                rows(archive.read(name).decode("utf-8-sig"), name)
    print("PASS: 1000 prediction files")


if __name__ == "__main__":
    main()
