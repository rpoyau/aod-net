import io
import itertools
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from fractions import Fraction

from aodnet.packed import pack_trits, unpack_trits, pack_ratio, unpack_ratio
from aodnet.storage_layer import PageCache
from aodnet.tic_tac_toe import TicTacToe, TickError


class PackingTests(unittest.TestCase):
    def test_all_nine_cell_boards(self):
        for board in itertools.product((-1, 0, 1), repeat=9):
            code = pack_trits(board)
            self.assertEqual(len(code), 3)
            self.assertEqual(code[2] & 0xfc, 0)
            self.assertSequenceEqual(unpack_trits(code, 9), board)
        self.assertEqual(pack_trits([0, 1, -1, 1]), bytes([0x64]))

    def test_data_lane_validation(self):
        for i in range(9):
            with self.subTest(lane=i), self.assertRaises(ValueError):
                unpack_trits((3 << (2*i)).to_bytes(3, "little"), 9)
        for invalid, width in [(b'\x04', 1), (b'\x00\x00', 1), (b'', 1), (b'\x01', 0)]:
            with self.assertRaises(ValueError):
                unpack_trits(invalid, width)
        for bad in (2, -2, True, "1", 1.0):
            with self.assertRaises(ValueError):
                pack_trits([bad])

    def test_ratio_exactness_and_width(self):
        for n in range(-31, 32):
            for d in range(-20, 21):
                if d:
                    value = Fraction(n, d)
                    self.assertEqual(unpack_ratio(pack_ratio((n, d))), value)
                    self.assertEqual(pack_ratio((n, d)), pack_ratio(value))
        for w, expected_byte in [(-1, 9), (0, 1), (1, 5), (-0.0, 1)]:
            self.assertEqual(pack_ratio(w), bytes([expected_byte]))
        for w in (Decimal('0.1'), 0.1, Fraction(3**149+1, 3**97+2), 3**257, -(3**128)):
            self.assertEqual(unpack_ratio(pack_ratio(w)), Fraction(w))
        for w in (float("nan"), float("inf"), float("-inf"), Decimal("NaN")):
            with self.assertRaises(ValueError):
                pack_ratio(w)
        with self.assertRaises(ZeroDivisionError):
            pack_ratio((1, 0))
        with self.assertRaises(TypeError):
            pack_ratio("1/3")

    def test_native_pr11_compact_words_and_spill_boundary(self):
        # Word values emitted by PR #11's pack_compact_ratio_u64.
        fixtures = [(1, 2, 0x76), (2, 3, 0x1b4), (-3, 4, 0x235),
                    (13, 37, 0x5751), (-12345, 67891, 0x911a4d14115),
                    (3**29, 1, 0x400000000000000d),
                    (-3**29, 1, 0x800000000000000d),
                    (1, 3**29, 0x7400000000000000)]
        for n, d, word in fixtures:
            expected = word.to_bytes(8, "little")
            self.assertEqual(pack_ratio((n, d)), expected)
            self.assertEqual(unpack_ratio(expected), Fraction(n, d))
        for n, d in [(3**30, 1), (1, 3**30)]:
            spilled = pack_ratio((n, d))
            self.assertGreater(len(spilled), 8)
            self.assertEqual(unpack_ratio(spilled), Fraction(n, d))

    def test_reject_malformed_ratios(self):
        for word in [0, 0x0f, 0x11, 0x71, 0x1f, 0x1d, 0x1e, 0xc000000000000001]:
            with self.subTest(word=word), self.assertRaises(ValueError):
                unpack_ratio(word.to_bytes(8, "little"))
        for frame in (
            b'\0', b'\3', b'\x0d', b'\x11', b'\2', b'\4', b'\x05\0',
            b'\1\0\0\0\1\0',          # zero denominator
            b'\1\0\0\0\1\2',          # negative denominator
            b'\1\0\0\0\3\1',          # reserved numerator lane
            b'\1\0\0\0\6\6',          # nonreduced 2/2
            b'\1\0\0\0\1\1',          # wide alias for 1/1
            b'\2\0\0\0\1\0\6',        # zero high numerator byte
            b'\2\0\0\0\1\1',          # length overruns data
        ):
            with self.subTest(encoded=frame.hex()), self.assertRaises(ValueError):
                unpack_ratio(frame)

    def test_store_edges_and_read_after_reopen(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            # Fixed-size old rows may encode any IEEE half. Keep their reader.
            old = [(700, -0.0), (701, 0.625), (702, float("inf")), (703, float("nan"))]
            new = [(710, (0, -5)), (711, (2, 6)), (712, Decimal("-0.1")),
                   (713, Fraction(3**133+1, 3**87+5)), (714, 0.1)]
            with PageCache(tmp + "/db") as cache:
                for key, value in old:
                    cache.put(key, struct.pack("<IIe", 1, key, value))
                for key, value in new:
                    cache.put(key, cache.pack(1, key, value))
            with PageCache(tmp + "/db") as cache:
                for key, value in old:
                    a, b, decoded = cache.unpack(cache.fetch(key))
                    self.assertEqual((a, b), (1, key))
                    self.assertIs(type(decoded), float)
                    self.assertEqual(struct.pack("<e", decoded), struct.pack("<e", value))
                for key, value in new:
                    a, b, decoded = cache.unpack(cache.fetch(key))
                    self.assertEqual((a, b), (1, key))
                    self.assertIs(type(decoded), Fraction)
                    expected = Fraction(*value) if isinstance(value, tuple) else Fraction(value)
                    self.assertEqual(decoded, expected)
                with self.assertRaises(ValueError):
                    cache.unpack(bytes(11))

    def test_live_host_status_uses_packed_board(self):
        class Stub:
            stdin = io.StringIO()
        session = TicTacToe()
        session.process = Stub()
        values = [0] * 74
        values[2:6] = [1, 2, -1, 0]
        for bad, expected in [(False, b'\x61\x04\x02'), (True, None)]:
            values[8:17] = [1, 0, -1, 1, 0, 1, 0, 0, 2 if bad else -1]
            session.process.stdout = io.StringIO("OK " + " ".join(map(str, values)) + "\n")
            if bad:
                with self.assertRaises(TickError):
                    session.command("status")
            else:
                self.assertEqual(session.command("status").board, expected)

if __name__ == "__main__":
    unittest.main()
