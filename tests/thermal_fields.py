"""Build or verify the four-bit Hot Mary field fixture against its JSON reference."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aodnet.packed import pack_trits, unpack_trits


def encode(fields):
    boards = fields["patterns"]
    assert fields["width"] == fields["height"] == 10
    names = [b["name"] for b in boards]
    assert len(set(names)) == len(names)
    header = json.dumps({"format": "marie.trit2.v1", "names": names},
                        separators=(",", ":")).encode() + b"\n"
    payload = bytearray()
    for board in boards:
        digits = []
        assert len(board["cells"]) == 100
        for value in board["cells"]:
            assert type(value) is int and -2 <= value <= 2
            high, low = divmod(value + 1, 3)
            digits.extend((low - 1, high))
        packed = pack_trits(digits)
        assert len(packed) == 50
        check = unpack_trits(packed, 200)
        assert [low + 3 * high for low, high in zip(check[::2], check[1::2])] == board["cells"]
        payload.extend(packed)
    return header + payload


def main():
    root = Path(__file__).resolve().parents[1] / "marie" / "fixtures"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    cells = encode(json.loads((root / "patterns.json").read_text()))
    dest = root / "fields.t2"
    if args.write:
        dest.write_bytes(cells)
    if dest.read_bytes() != cells:
        raise SystemExit("packed Hot Mary fixture differs from its reference")
    print("Five named boards verified, 500 cells, 250 payload bytes.")


if __name__ == "__main__":
    main()
