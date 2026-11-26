import io
import itertools
import unittest
from decimal import Decimal
from fractions import Fraction

from aodnet.games import ballistic, blackjack, bounce, maze_nav, rotation, rotation_id
from aodnet.packed import (
    T32_LIMIT,
    pack_dn02_boundary,
    pack_dn02_init,
    pack_ratio,
    pack_trit_word64,
    pack_trits,
    unpack_dn02_motor,
    unpack_ratio,
    unpack_trit_word64,
    unpack_trits,
)
from aodnet.tic_tac_toe import TicTacToe, TickError


class PackingAndBusTests(unittest.TestCase):
    def test_all_nine_cell_boards(self):
        for board in itertools.product((-1, 0, 1), repeat=9):
            code = pack_trits(board)
            self.assertEqual(len(code), 3)
            self.assertEqual(code[2] & 0xFC, 0)
            self.assertSequenceEqual(unpack_trits(code, 9), board)
        self.assertEqual(pack_trits([0, 1, -1, 1]), bytes([0x64]))

    def test_data_lane_validation(self):
        for i in range(9):
            with self.subTest(lane=i), self.assertRaises(ValueError):
                unpack_trits((3 << (2 * i)).to_bytes(3, "little"), 9)
        for invalid, width in [(b"\x04", 1), (b"\x00\x00", 1), (b"", 1), (b"\x01", 0)]:
            with self.assertRaises(ValueError):
                unpack_trits(invalid, width)
        for bad in (2, -2, True, "1", 1.0):
            with self.assertRaises(ValueError):
                pack_trits([bad])

    def test_trit_word64_boundaries_and_reserved_lanes(self):
        for v in (0, 1, -1, 42, -987654321, T32_LIMIT, -T32_LIMIT):
            w = pack_trit_word64(v)
            self.assertEqual(len(w), 8)
            self.assertEqual(unpack_trit_word64(w), v)
        for over in (T32_LIMIT + 1, -T32_LIMIT - 1):
            with self.assertRaises(ValueError):
                pack_trit_word64(over)
        with self.assertRaises(TypeError):
            pack_trit_word64(1.5)
        with self.assertRaises(ValueError):
            unpack_trit_word64(b"\x03" + b"\x00" * 7)

    def test_ratio_exactness_width_and_float_rejection(self):
        for n in range(-31, 32):
            for d in range(-20, 21):
                if d:
                    value = Fraction(n, d)
                    self.assertEqual(unpack_ratio(pack_ratio((n, d))), value)
                    self.assertEqual(pack_ratio((n, d)), pack_ratio(value))
        for w, expected_byte in [(-1, 9), (0, 1), (1, 5)]:
            self.assertEqual(pack_ratio(w), bytes([expected_byte]))
        for w in (Decimal("0.1"), Fraction(3**149 + 1, 3**97 + 2), 3**257, -(3**128)):
            self.assertEqual(unpack_ratio(pack_ratio(w)), Fraction(w))
        for bad_float in (0.1, -0.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(TypeError):
                pack_ratio(bad_float)
        with self.assertRaises(ValueError):
            pack_ratio(Decimal("NaN"))
        with self.assertRaises(ZeroDivisionError):
            pack_ratio((1, 0))
        with self.assertRaises(TypeError):
            pack_ratio("1/3")

    def test_native_compact_words_and_spill_boundary(self):
        fixtures = [
            (1, 2, 0x76),
            (2, 3, 0x1B4),
            (-3, 4, 0x235),
            (13, 37, 0x5751),
            (-12345, 67891, 0x911A4D14115),
            (3**29, 1, 0x400000000000000D),
            (-(3**29), 1, 0x800000000000000D),
            (1, 3**29, 0x7400000000000000),
        ]
        for n, d, word in fixtures:
            expected = word.to_bytes(8, "little")
            self.assertEqual(pack_ratio((n, d)), expected)
            self.assertEqual(unpack_ratio(expected), Fraction(n, d))
        for n, d in [(3**30, 1), (1, 3**30)]:
            spilled = pack_ratio((n, d))
            self.assertGreater(len(spilled), 8)
            self.assertEqual(unpack_ratio(spilled), Fraction(n, d))

    def test_reject_malformed_ratios(self):
        for word in [0, 0x0F, 0x11, 0x71, 0x1F, 0x1D, 0x1E, 0xC000000000000001]:
            with self.subTest(word=word), self.assertRaises(ValueError):
                unpack_ratio(word.to_bytes(8, "little"))
        for frame in (
            b"\0",
            b"\3",
            b"\x0d",
            b"\x11",
            b"\2",
            b"\4",
            b"\x05\0",
            b"\1\0\0\0\1\0",
            b"\1\0\0\0\1\2",
            b"\1\0\0\0\3\1",
            b"\1\0\0\0\6\6",
            b"\1\0\0\0\1\1",
            b"\2\0\0\0\1\0\6",
            b"\2\0\0\0\1\1",
        ):
            with self.subTest(encoded=frame.hex()), self.assertRaises(ValueError):
                unpack_ratio(frame)

    def test_dn02_frame_validation(self):
        init_raw = pack_dn02_init(4, c3_cap=3, win_len=5, max_relations=64, mindful_reflex=True)
        self.assertEqual(len(init_raw), 16)
        self.assertEqual(init_raw[:5], b"DN02\x00")
        b_raw = pack_dn02_boundary(
            [(2, -1, 3, 7, 5, Fraction(1, 2))],
            [True, False, True],
            action_echo_id=3,
            return_traversals=2,
            outer_close=1,
        )
        self.assertEqual(b_raw[:5], b"DN02\x01")
        with self.assertRaises(TypeError):
            pack_dn02_boundary([(0, 1, 3, 1, 2, 0.5)], [True])
        with self.assertRaises(ValueError):
            unpack_dn02_motor(b"DN02\x02" + b"\x00" * 10)

    def test_live_host_status_uses_packed_board(self):
        class Stub:
            stdin = io.StringIO()

        session = TicTacToe()
        session.process = Stub()
        values = [0] * 74
        values[2:6] = [1, 2, -1, 0]
        for bad, expected in [(False, b"\x61\x04\x02"), (True, None)]:
            values[8:17] = [1, 0, -1, 1, 0, 1, 0, 0, 2 if bad else -1]
            session.process.stdout = io.StringIO("OK " + " ".join(map(str, values)) + "\n")
            if bad:
                with self.assertRaises(TickError):
                    session.command("status")
            else:
                self.assertEqual(session.command("status").board, expected)

    def test_universal_kernel_drives_all_six_python_not_self_plants(self):
        b = bounce.run(episodes=16)
        self.assertGreaterEqual(b["intercepts"], 14)
        self.assertGreater(b["changed_cuts"], 0)

        bal = ballistic.run(shots=18)
        self.assertEqual(bal["late_hits"], 9)

        bj = blackjack.run(rounds=14)
        self.assertLessEqual(bj["busts"], 2)
        self.assertGreaterEqual(bj["safe_closures"], 12)

        mz = maze_nav.run(episodes=10)
        self.assertEqual(mz["hazards"], 2)
        self.assertEqual(mz["exits"], 7)

        rot = rotation.run()
        self.assertGreaterEqual(rot["zero_locks"], 20)

        rid = rotation_id.run()
        self.assertGreaterEqual(rid["pos_zero_locks"], 20)
        self.assertGreaterEqual(rid["neg_zero_locks"], 20)


if __name__ == "__main__":
    unittest.main()
