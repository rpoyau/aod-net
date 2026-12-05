"""Compact grounded starter curriculum: kindergarten reading books & plain game instructions.

Designed to test AΩD-Net's non-brute-force language acquisition: small, concrete,
cause-and-effect passages paired with explicit game rules and live gameplay narration,
each tracked under its own provenance `source_id`.
"""

from __future__ import annotations

# Provenance source tags (orthogonal across CPU, GPU, and .t3b/.sqlite SSD tiers)
SOURCE_GPT1_TEACHER = 1
SOURCE_LIVE_USER = 2
SOURCE_KINDERGARTEN_BOOKS = 3
SOURCE_LIVE_GAMEPLAY = 4
SOURCE_SEARCH_PROXY = 5
SOURCE_GAME_RULES = 6

# Short concrete kindergarten reading passages (everyday objects, actions, safety, cause & effect)
KINDERGARTEN_READERS: tuple[str, ...] = (
    "the red ball rolls down the green hill.",
    "the big dog runs after the red ball.",
    "the small cat sits on the warm rug.",
    "rain falls from dark clouds and makes the grass wet.",
    "the yellow sun dries the wet grass in the morning.",
    "water in the cold freezer turns into hard ice.",
    "hard ice in a warm cup melts back into water.",
    "the red light means stop and the green light means go.",
    "a hot stove can burn your hand so do not touch it.",
    "a cool door is safe to open and a hot door is not safe.",
    "birds use wings to fly high in the blue sky.",
    "fish swim under the clear water with their fins.",
    "seeds in dark soil need water and sun to grow into green plants.",
    "when you drop a heavy stone it falls straight down.",
    "a wooden boat floats on top of the water.",
)

# Plain-English instructions for the live games inside `session.dec`
GAME_INSTRUCTIONS: tuple[str, ...] = (
    "in hot mary each floor tile feels either cold warm or hot.",
    "in hot mary choose the cool safe door and avoid the hot burning door.",
    "in tic tac toe two players place marks on a three by three board.",
    "in tic tac toe three marks in a row across down or diagonal wins the game.",
    "in tic tac toe take the center square four or block two enemy marks in a row.",
    "in chess the knight jumps in an l shape over other pieces.",
    "in chess the rook moves straight along ranks and files.",
    "in chess the bishop moves diagonally across squares of one color.",
    "in chess the queen moves straight or diagonally any open distance.",
    "in chess protect the king and capture undefended enemy pieces.",
    "in checkers pieces move forward diagonally on dark squares.",
    "in checkers jump over an enemy piece to capture it and crown a king at the back rank.",
)

# Example offline search-proxy knowledge fixtures (for deterministic offline tests & demos)
DEFAULT_OFFLINE_SEARCH_FIXTURES: dict[str, list[str]] = {
    "icy rings": [
        "what planet has bright icy rings saturn is the planet with bright icy rings.",
        "what planet has bright icy rings saturn orbits the sun with bright icy rings.",
    ],
    "en passant": [
        "explain en passant en passant is a special chess pawn capture after a two square move.",
        "explain en passant en passant lets a chess pawn capture an adjacent enemy pawn.",
    ],
    "castling": [
        "castling in chess moves the king two squares toward a rook and moves the rook over the king.",
    ],
    "photosynthesis": [
        "plants use sunlight water and air during photosynthesis to make food.",
    ],
}
