"""Two-bit balanced trits in least-significant-lane-first order."""

from fractions import Fraction


def pack_trits(digits):
    data = bytearray()
    for i, digit in enumerate(digits):
        if type(digit) is not int or digit not in (-1, 0, 1):
            raise ValueError("expected a balanced trit")
        if i % 4 == 0:
            data.append(0)
        lane = 2 if digit == -1 else digit
        data[-1] |= lane << (2 * (i % 4))
    return bytes(data)


def unpack_trits(data, count):
    if type(count) is not int or count < 0 or len(data) != (count + 3) // 4:
        raise ValueError("incorrect packed trit length")
    if count % 4 and data[-1] >> (2 * (count % 4)):
        raise ValueError("nonzero trit padding")
    digits = []
    for i in range(count):
        lane = (data[i // 4] >> (2 * (i % 4))) & 3
        if lane == 3:
            raise ValueError("reserved trit lane")
        digits.append(-1 if lane == 2 else lane)
    return digits


def _balanced_digits(number):
    if number == 0:
        yield 0
    while number:
        number, remainder = divmod(number + 1, 3)
        yield remainder - 1


def _read_integer(data):
    if not data or (len(data) > 1 and data[-1] == 0):
        raise ValueError("noncanonical packed integer")
    value = 0
    for digit in reversed(unpack_trits(data, len(data) * 4)):
        value = 3 * value + digit
    return value


def _compact(num, den):
    """The D.E.C. one-word [numerator][11][denominator] frame, little-endian."""
    numerator = int.from_bytes(num, "little")
    denominator = int.from_bytes(den, "little")
    n_lanes = (numerator.bit_length() + 1) // 2
    d_lanes = max(1, (denominator.bit_length() + 1) // 2)
    if d_lanes > 30 or n_lanes + 1 + d_lanes > 32:
        return None
    word = (numerator << (2 * (d_lanes + 1))) | (3 << (2 * d_lanes)) | denominator
    return word.to_bytes(8, "little")


def _compact_components(data):
    word = int.from_bytes(data, "little")
    separators = (word & (word >> 1)) & 0x5555555555555555
    if separators.bit_count() != 1:
        raise ValueError("compact ratio must contain one separator")
    pos = separators.bit_length() - 1
    if pos < 2 or pos > 60:
        raise ValueError("invalid compact ratio separator position")
    denominator = word & ((1 << pos) - 1)
    if denominator.bit_length() <= pos - 2:
        raise ValueError("noncanonical compact denominator width")
    numerator = word >> (pos + 2)
    num = numerator.to_bytes(max(1, (numerator.bit_length() + 7) // 8), "little")
    den = denominator.to_bytes((denominator.bit_length() + 7) // 8, "little")
    return num, den


def pack_ratio(weight):
    """Encode a numeric weight or an explicit (integer numerator, denominator)."""
    if isinstance(weight, tuple):
        if len(weight) != 2 or any(type(x) is not int for x in weight):
            raise ValueError("expected an integer numerator and denominator")
        n, d = weight
    else:
        try:
            n, d = weight.as_integer_ratio()
        except AttributeError as exc:
            raise TypeError("expected a numeric weight or integer numerator/denominator") from exc
        except (ValueError, OverflowError) as exc:
            raise ValueError("an exact weight must be finite") from exc
    value = Fraction(n, d)
    n, d = value.as_integer_ratio()
    if d == 1 and -1 <= n <= 1:
        return pack_trits([d, n])
    num = pack_trits(_balanced_digits(n))
    den = pack_trits(_balanced_digits(d))
    compact = _compact(num, den)
    if compact is not None:
        return compact
    return len(num).to_bytes(4, "little") + num + den


def unpack_ratio(data):
    """Return an exact Fraction. Reject aliases, noncanonical signs and zero denominators."""
    if len(data) == 1:
        d, n = unpack_trits(data, 2)
        if d != 1:
            raise ValueError("invalid two-trit denominator")
        return Fraction(n, d)
    if len(data) == 8:
        num, den = _compact_components(data)
    else:
        if len(data) < 12:
            raise ValueError("truncated spilled ratio")
        nbytes = int.from_bytes(data[:4], "little")
        if not 1 <= nbytes < len(data) - 4:
            raise ValueError("invalid packed numerator length")
        num, den = data[4:4 + nbytes], data[4 + nbytes:]
        if _compact(num, den) is not None:
            raise ValueError("noncanonical spill of a compact ratio")
    n = _read_integer(num)
    d = _read_integer(den)
    if d <= 0:
        raise ValueError("packed denominator must be positive")
    value = Fraction(n, d)
    if value.as_integer_ratio() != (n, d) or (d == 1 and -1 <= n <= 1):
        raise ValueError("noncanonical packed ratio")
    return value
