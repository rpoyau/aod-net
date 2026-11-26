"""Two-bit balanced trits, compact Trit-Boxed ratios, and DN02 boundary/motor frames."""

from fractions import Fraction
import math
import struct

T32_LIMIT = (3**32 - 1) // 2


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


def pack_trit_word64(value):
    """Encode a signed integer into an 8-byte 32-lane Trit-Boxed little-endian word."""
    if type(value) is not int:
        raise TypeError("expected an exact int")
    if value < -T32_LIMIT or value > T32_LIMIT:
        raise ValueError("integer exceeds 32-trit register range")
    raw = pack_trits(list(_balanced_digits(value)))
    return raw.ljust(8, b"\x00")


def unpack_trit_word64(data):
    """Decode an 8-byte 32-lane Trit-Boxed little-endian word, rejecting any 0b11 lane."""
    if len(data) != 8:
        raise ValueError("expected an 8-byte Trit-Boxed word")
    value = 0
    for digit in reversed(unpack_trits(data, 32)):
        value = 3 * value + digit
    return value


def _trit_to_lane(trit):
    if type(trit) is not int or trit not in (-1, 0, 1):
        raise ValueError("expected balanced trit -1, 0, or +1")
    return 2 if trit == -1 else trit


def _lane_to_trit(lane):
    if lane == 0:
        return 0
    if lane == 1:
        return 1
    if lane == 2:
        return -1
    raise ValueError("reserved trit lane")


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
    """Encode an exact Fraction/Decimal/int or (integer numerator, denominator) tuple."""
    if isinstance(weight, tuple):
        if len(weight) != 2 or any(type(x) is not int for x in weight):
            raise ValueError("expected an integer numerator and denominator")
        n, d = weight
    else:
        if isinstance(weight, float):
            raise TypeError("IEEE-754 floats are forbidden; supply int, Fraction, Decimal, or (num, den)")
        try:
            n, d = weight.as_integer_ratio()
        except AttributeError as exc:
            raise TypeError("expected an exact rational or integer numerator/denominator") from exc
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


def pack_dn02_init(motor_count, c3_cap=3, win_len=5, max_relations=64, mindful_reflex=True):
    """Encode a 16-byte DN02 kind=0 DuonicInitSpec frame."""
    for v in (motor_count, c3_cap, win_len, max_relations):
        if type(v) is not int or not (1 <= v <= 65535):
            raise ValueError("init spec parameters must be ints in 1..=65535")
    if type(mindful_reflex) is not bool:
        raise TypeError("mindful_reflex must be bool")
    return struct.pack(
        "<4sBBHHHHH",
        b"DN02",
        0,
        1 if mindful_reflex else 0,
        motor_count,
        c3_cap,
        win_len,
        max_relations,
        0,
    )


def pack_dn02_boundary(pulses, admissible, action_echo_id=0, return_traversals=0, outer_close=0):
    """Encode a DN02 kind=1 DuonicBoundaryFrame.

    Each item in `pulses` is `(channel, sigma, c3_cap, rd_unclipped, win_len, lag)`,
    where `lag` is an int, `Fraction`, or `(num, den)` integer tuple with `|lag| <= 1`.
    """
    if len(pulses) > 4096 or len(admissible) > 4096:
        raise ValueError("boundary frame exceeds 4096 channel/motor cap")
    if any(type(b) is not bool for b in admissible):
        raise TypeError("admissible entries must be bool")
    if type(action_echo_id) is not int or action_echo_id < 0:
        raise ValueError("action_echo_id must be a non-negative int")
    if type(return_traversals) is not int or return_traversals < 0:
        raise ValueError("return_traversals must be a non-negative int")

    out = bytearray()
    out += struct.pack(
        "<4sBBHH",
        b"DN02",
        1,
        _trit_to_lane(outer_close),
        len(pulses),
        len(admissible),
    )
    out += pack_trit_word64(action_echo_id)
    out += pack_trit_word64(return_traversals)
    out += pack_trits([1 if b else 0 for b in admissible])

    for p in pulses:
        channel, sigma, c3_cap, rd_unclipped, win_len, lag = p
        if isinstance(lag, tuple):
            lag_frac = Fraction(lag[0], lag[1])
        elif isinstance(lag, (int, Fraction)):
            lag_frac = Fraction(lag)
        else:
            raise TypeError("lag must be int, Fraction, or (num, den)")
        if abs(lag_frac) > 1:
            raise ValueError("abs(lag) must be <= 1")
        ln, ld = lag_frac.as_integer_ratio()
        out += bytes([_trit_to_lane(sigma)]) + (b"\x00" * 7)
        out += pack_trit_word64(channel)
        out += pack_trit_word64(c3_cap)
        out += pack_trit_word64(rd_unclipped)
        out += pack_trit_word64(win_len)
        out += pack_trit_word64(ln)
        out += pack_trit_word64(ld)

    return bytes(out)


def unpack_dn02_motor(data):
    """Decode a DN02 kind=2 DuonicMotorFrame."""
    if len(data) < 90 or data[:4] != b"DN02" or data[4] != 2:
        raise ValueError("invalid DN02 motor frame header")
    actuated_sigma = _lane_to_trit(data[5])
    if data[6] not in (0, 1) or data[7] not in (0, 1):
        raise ValueError("invalid DN02 motor frame flags")
    changed_by_carriage = bool(data[6])
    status_ok = bool(data[7])
    (op_count,) = struct.unpack_from("<H", data, 8)
    expected_len = 90 + op_count * 8
    if len(data) != expected_len:
        raise ValueError("incorrect DN02 motor frame length")

    words = [unpack_trit_word64(data[10 + 8 * i:18 + 8 * i]) for i in range(10)]
    c_num, c_den, s_num, s_den = words[6], words[7], words[8], words[9]
    if c_den <= 0 or math.gcd(abs(c_num), c_den) != 1:
        raise ValueError("noncanonical actuated_current ratio")
    if s_den <= 0 or math.gcd(abs(s_num), s_den) != 1:
        raise ValueError("noncanonical shed_excess ratio")
    op_sources = [unpack_trit_word64(data[90 + 8 * i:98 + 8 * i]) for i in range(op_count)]

    return {
        "status_ok": status_ok,
        "cut": words[0],
        "action_id": words[1],
        "command_u": words[2],
        "selected_motor": words[3],
        "removed_motor": words[4],
        "restored_motor": words[5],
        "changed_by_carriage": changed_by_carriage,
        "operative_sources": op_sources,
        "actuated_sigma": actuated_sigma,
        "actuated_current": Fraction(c_num, c_den),
        "shed_excess": Fraction(s_num, s_den),
    }


def pack_dn02_shutdown():
    """Encode the 5-byte DN02 kind=255 server shutdown frame."""
    return b"DN02\xff"
