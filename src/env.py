"""Generalized M×N Chess environment for AlphaZero and Alpha-Beta baselines.

Supports:
  - gardner-5x5     : 5×5 Gardner Mini-Chess (R N B Q K + pawns)
  - mini-6x6        : 6×6 Los Alamos Chess (R N Q K N R + pawns, no bishops)
  - classic-8x8     : 8×8 Standard Chess
  - capablanca-10x8 : 8×10 Capablanca Chess (with Archbishop A=B+N, Chancellor C=R+N)
  - grand-10x10     : 10×10 Grand Chess (with Archbishop & Chancellor)

Piece codes (matching sjforce/chess):
  0 = empty
  +1..+8 = White P, N, B, R, A, C, Q, K
  -1..-8 = Black P, N, B, R, A, C, Q, K
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

EMPTY = 0
PAWN = 1
KNIGHT = 2
BISHOP = 3
ROOK = 4
ARCHBISHOP = 5  # Bishop + Knight
CHANCELLOR = 6  # Rook + Knight
QUEEN = 7
KING = 8

NUM_INPUT_PLANES = 19

PIECE_CHARS = {
    0: ".",
    1: "P", 2: "N", 3: "B", 4: "R", 5: "A", 6: "C", 7: "Q", 8: "K",
    -1: "p", -2: "n", -3: "b", -4: "r", -5: "a", -6: "c", -7: "q", -8: "k",
}

CHAR_TO_PIECE = {
    "P": PAWN, "N": KNIGHT, "B": BISHOP, "R": ROOK,
    "A": ARCHBISHOP, "C": CHANCELLOR, "Q": QUEEN, "K": KING,
}

PIECE_VALUES = {
    0: 0,
    PAWN: 100,
    KNIGHT: 320,
    BISHOP: 335,
    ROOK: 500,
    ARCHBISHOP: 740,
    CHANCELLOR: 860,
    QUEEN: 920,
    KING: 20000,
}


@dataclass(frozen=True)
class GeometryTables:
    rows: int
    cols: int
    size: int
    knight_targets: Tuple[Tuple[int, ...], ...]
    king_targets: Tuple[Tuple[int, ...], ...]
    diag_rays: Tuple[Tuple[Tuple[int, ...], ...], ...]
    ortho_rays: Tuple[Tuple[Tuple[int, ...], ...], ...]
    flip_sq: Tuple[int, ...]


@lru_cache(maxsize=32)
def get_geometry(rows: int, cols: int) -> GeometryTables:
    size = rows * cols
    knight_deltas = [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
    king_deltas = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    diag_dirs = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    ortho_dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    knight_targets = []
    king_targets = []
    diag_rays = []
    ortho_rays = []
    flip_sq = []

    for sq in range(size):
        r, c = divmod(sq, cols)
        flip_sq.append((rows - 1 - r) * cols + c)

        kn = []
        for dr, dc in knight_deltas:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                kn.append(nr * cols + nc)
        knight_targets.append(tuple(kn))

        kg = []
        for dr, dc in king_deltas:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                kg.append(nr * cols + nc)
        king_targets.append(tuple(kg))

        d_rays = []
        for dr, dc in diag_dirs:
            ray = []
            nr, nc = r + dr, c + dc
            while 0 <= nr < rows and 0 <= nc < cols:
                ray.append(nr * cols + nc)
                nr += dr
                nc += dc
            if ray:
                d_rays.append(tuple(ray))
        diag_rays.append(tuple(d_rays))

        o_rays = []
        for dr, dc in ortho_dirs:
            ray = []
            nr, nc = r + dr, c + dc
            while 0 <= nr < rows and 0 <= nc < cols:
                ray.append(nr * cols + nc)
                nr += dr
                nc += dc
            if ray:
                o_rays.append(tuple(ray))
        ortho_rays.append(tuple(o_rays))

    return GeometryTables(
        rows=rows,
        cols=cols,
        size=size,
        knight_targets=tuple(knight_targets),
        king_targets=tuple(king_targets),
        diag_rays=tuple(diag_rays),
        ortho_rays=tuple(ortho_rays),
        flip_sq=tuple(flip_sq),
    )


@dataclass(frozen=True)
class PresetSpec:
    name: str
    rows: int
    cols: int
    white_back_rank: Tuple[str, ...]
    allow_double_push: bool
    allow_castling: bool
    max_plies: int


PRESETS: Dict[str, PresetSpec] = {
    "gardner-5x5": PresetSpec(
        name="gardner-5x5",
        rows=5,
        cols=5,
        white_back_rank=("R", "N", "B", "Q", "K"),
        allow_double_push=False,
        allow_castling=False,
        max_plies=100,
    ),
    "mini-6x6": PresetSpec(
        name="mini-6x6",
        rows=6,
        cols=6,
        white_back_rank=("R", "N", "Q", "K", "N", "R"),
        allow_double_push=False,
        allow_castling=False,
        max_plies=120,
    ),
    "classic-8x8": PresetSpec(
        name="classic-8x8",
        rows=8,
        cols=8,
        white_back_rank=("R", "N", "B", "Q", "K", "B", "N", "R"),
        allow_double_push=True,
        allow_castling=True,
        max_plies=200,
    ),
    "capablanca-10x8": PresetSpec(
        name="capablanca-10x8",
        rows=8,
        cols=10,
        white_back_rank=("R", "N", "A", "B", "Q", "K", "B", "C", "N", "R"),
        allow_double_push=True,
        allow_castling=True,
        max_plies=220,
    ),
    "grand-10x10": PresetSpec(
        name="grand-10x10",
        rows=10,
        cols=10,
        white_back_rank=("R", "N", "B", "A", "Q", "K", "C", "B", "N", "R"),
        allow_double_push=True,
        allow_castling=True,
        max_plies=260,
    ),
}


class ChessEnv:
    """Fast, self-contained M×N chess state for AlphaZero MCTS and Alpha-Beta."""

    __slots__ = (
        "rows",
        "cols",
        "size",
        "geom",
        "board",
        "turn",
        "w_king_sq",
        "b_king_sq",
        "allow_double_push",
        "allow_castling",
        "w_ks_rook_col",
        "w_qs_rook_col",
        "b_ks_rook_col",
        "b_qs_rook_col",
        "ep_sq",
        "halfmove_clock",
        "ply",
        "max_plies",
        "pos_counts",
        "_legal_moves_cache",
    )

    def __init__(
        self,
        rows: int,
        cols: int,
        board: List[int],
        turn: int = 1,
        allow_double_push: bool = False,
        allow_castling: bool = False,
        castling_cols: Tuple[int, int, int, int] = (-1, -1, -1, -1),
        ep_sq: int = -1,
        halfmove_clock: int = 0,
        ply: int = 0,
        max_plies: int = 120,
        pos_counts: Optional[Dict[bytes, int]] = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.size = rows * cols
        self.geom = get_geometry(rows, cols)
        self.board = board
        self.turn = turn
        self.allow_double_push = allow_double_push
        self.allow_castling = allow_castling
        self.w_ks_rook_col, self.w_qs_rook_col, self.b_ks_rook_col, self.b_qs_rook_col = castling_cols
        self.ep_sq = ep_sq
        self.halfmove_clock = halfmove_clock
        self.ply = ply
        self.max_plies = max_plies
        self._legal_moves_cache: Optional[List[Tuple[int, int]]] = None

        self.w_king_sq = -1
        self.b_king_sq = -1
        for sq, p in enumerate(board):
            if p == KING:
                self.w_king_sq = sq
            elif p == -KING:
                self.b_king_sq = sq

        if pos_counts is None:
            self.pos_counts = {self._position_key(): 1}
        else:
            self.pos_counts = pos_counts

    @classmethod
    def from_preset(cls, preset_name: str = "mini-6x6") -> "ChessEnv":
        if preset_name not in PRESETS:
            raise ValueError(f"Unknown preset '{preset_name}'. Choose from: {list(PRESETS)}")
        spec = PRESETS[preset_name]
        rows, cols = spec.rows, spec.cols
        board = [EMPTY] * (rows * cols)
        w_back = rows - 1
        b_back = 0
        w_pawn = rows - 2
        b_pawn = 1

        w_king_col = -1
        for c, ch in enumerate(spec.white_back_rank):
            code = CHAR_TO_PIECE[ch]
            board[w_back * cols + c] = code
            board[b_back * cols + c] = -code
            board[w_pawn * cols + c] = PAWN
            board[b_pawn * cols + c] = -PAWN
            if code == KING:
                w_king_col = c

        castling_cols = (-1, -1, -1, -1)
        if spec.allow_castling and w_king_col >= 0:
            ks = cols - 1 if board[w_back * cols + (cols - 1)] == ROOK else -1
            qs = 0 if board[w_back * cols] == ROOK else -1
            castling_cols = (ks, qs, ks, qs)

        return cls(
            rows=rows,
            cols=cols,
            board=board,
            turn=1,
            allow_double_push=spec.allow_double_push,
            allow_castling=spec.allow_castling,
            castling_cols=castling_cols,
            ep_sq=-1,
            halfmove_clock=0,
            ply=0,
            max_plies=spec.max_plies,
        )

    @property
    def action_size(self) -> int:
        return self.size * self.size

    def clone(self) -> "ChessEnv":
        c = ChessEnv.__new__(ChessEnv)
        c.rows = self.rows
        c.cols = self.cols
        c.size = self.size
        c.geom = self.geom
        c.board = self.board.copy()
        c.turn = self.turn
        c.w_king_sq = self.w_king_sq
        c.b_king_sq = self.b_king_sq
        c.allow_double_push = self.allow_double_push
        c.allow_castling = self.allow_castling
        c.w_ks_rook_col = self.w_ks_rook_col
        c.w_qs_rook_col = self.w_qs_rook_col
        c.b_ks_rook_col = self.b_ks_rook_col
        c.b_qs_rook_col = self.b_qs_rook_col
        c.ep_sq = self.ep_sq
        c.halfmove_clock = self.halfmove_clock
        c.ply = self.ply
        c.max_plies = self.max_plies
        c.pos_counts = self.pos_counts.copy()
        c._legal_moves_cache = None
        return c

    def _position_key(self) -> bytes:
        # Offset piece codes by +8 into 0..16 so they fit in unsigned bytes
        raw = bytearray(self.size + 6)
        b = self.board
        for i in range(self.size):
            raw[i] = b[i] + 8
        raw[self.size] = 1 if self.turn == 1 else 0
        raw[self.size + 1] = (self.w_ks_rook_col + 1) & 0xFF
        raw[self.size + 2] = (self.w_qs_rook_col + 1) & 0xFF
        raw[self.size + 3] = (self.b_ks_rook_col + 1) & 0xFF
        raw[self.size + 4] = (self.b_qs_rook_col + 1) & 0xFF
        raw[self.size + 5] = (self.ep_sq + 1) & 0xFF
        return bytes(raw)

    # ------------------------------------------------------------------
    # Attack & Check Detection
    # ------------------------------------------------------------------
    def is_square_attacked(self, sq: int, by_color: int) -> bool:
        b = self.board
        geom = self.geom
        rows, cols = self.rows, self.cols
        r, c = divmod(sq, cols)

        # 1. Pawn attacks
        pawn_code = PAWN * by_color
        src_r = r + 1 if by_color == 1 else r - 1
        if 0 <= src_r < rows:
            row_off = src_r * cols
            if c > 0 and b[row_off + c - 1] == pawn_code:
                return True
            if c + 1 < cols and b[row_off + c + 1] == pawn_code:
                return True

        # 2. Knight / Archbishop / Chancellor leaper attacks
        n_c = KNIGHT * by_color
        a_c = ARCHBISHOP * by_color
        ch_c = CHANCELLOR * by_color
        for nsq in geom.knight_targets[sq]:
            p = b[nsq]
            if p == n_c or p == a_c or p == ch_c:
                return True

        # 3. King attacks
        k_c = KING * by_color
        for ksq in geom.king_targets[sq]:
            if b[ksq] == k_c:
                return True

        # 4. Diagonal sliders (Bishop, Archbishop, Queen)
        b_c = BISHOP * by_color
        q_c = QUEEN * by_color
        for ray in geom.diag_rays[sq]:
            for tsq in ray:
                p = b[tsq]
                if p != EMPTY:
                    if p == b_c or p == a_c or p == q_c:
                        return True
                    break

        # 5. Orthogonal sliders (Rook, Chancellor, Queen)
        r_c = ROOK * by_color
        for ray in geom.ortho_rays[sq]:
            for tsq in ray:
                p = b[tsq]
                if p != EMPTY:
                    if p == r_c or p == ch_c or p == q_c:
                        return True
                    break

        return False

    def is_in_check(self, color: int) -> bool:
        ksq = self.w_king_sq if color == 1 else self.b_king_sq
        if ksq < 0:
            return False
        return self.is_square_attacked(ksq, -color)

    # ------------------------------------------------------------------
    # Move Generation
    # ------------------------------------------------------------------
    def _generate_pseudo_moves(self) -> List[Tuple[int, int]]:
        moves: List[Tuple[int, int]] = []
        b = self.board
        geom = self.geom
        rows, cols = self.rows, self.cols
        turn = self.turn
        forward = -cols if turn == 1 else cols
        pawn_start_row = rows - 2 if turn == 1 else 1
        ep_sq = self.ep_sq

        for sq in range(self.size):
            p = b[sq]
            if p == EMPTY or (p > 0) != (turn > 0):
                continue

            abs_p = p if p > 0 else -p
            if abs_p == PAWN:
                r, c = divmod(sq, cols)
                one = sq + forward
                if 0 <= one < self.size and b[one] == EMPTY:
                    moves.append((sq, one))
                    if self.allow_double_push and r == pawn_start_row:
                        two = one + forward
                        if 0 <= two < self.size and b[two] == EMPTY:
                            moves.append((sq, two))
                # Diagonal captures + en passant
                nr = r - 1 if turn == 1 else r + 1
                if 0 <= nr < rows:
                    row_off = nr * cols
                    if c > 0:
                        tsq = row_off + c - 1
                        tp = b[tsq]
                        if (tp != EMPTY and (tp > 0) != (turn > 0)) or tsq == ep_sq:
                            moves.append((sq, tsq))
                    if c + 1 < cols:
                        tsq = row_off + c + 1
                        tp = b[tsq]
                        if (tp != EMPTY and (tp > 0) != (turn > 0)) or tsq == ep_sq:
                            moves.append((sq, tsq))

            elif abs_p == KNIGHT:
                for tsq in geom.knight_targets[sq]:
                    tp = b[tsq]
                    if tp == EMPTY or (tp > 0) != (turn > 0):
                        moves.append((sq, tsq))

            elif abs_p == BISHOP:
                for ray in geom.diag_rays[sq]:
                    for tsq in ray:
                        tp = b[tsq]
                        if tp == EMPTY:
                            moves.append((sq, tsq))
                        else:
                            if (tp > 0) != (turn > 0):
                                moves.append((sq, tsq))
                            break

            elif abs_p == ROOK:
                for ray in geom.ortho_rays[sq]:
                    for tsq in ray:
                        tp = b[tsq]
                        if tp == EMPTY:
                            moves.append((sq, tsq))
                        else:
                            if (tp > 0) != (turn > 0):
                                moves.append((sq, tsq))
                            break

            elif abs_p == ARCHBISHOP:
                for tsq in geom.knight_targets[sq]:
                    tp = b[tsq]
                    if tp == EMPTY or (tp > 0) != (turn > 0):
                        moves.append((sq, tsq))
                for ray in geom.diag_rays[sq]:
                    for tsq in ray:
                        tp = b[tsq]
                        if tp == EMPTY:
                            moves.append((sq, tsq))
                        else:
                            if (tp > 0) != (turn > 0):
                                moves.append((sq, tsq))
                            break

            elif abs_p == CHANCELLOR:
                for tsq in geom.knight_targets[sq]:
                    tp = b[tsq]
                    if tp == EMPTY or (tp > 0) != (turn > 0):
                        moves.append((sq, tsq))
                for ray in geom.ortho_rays[sq]:
                    for tsq in ray:
                        tp = b[tsq]
                        if tp == EMPTY:
                            moves.append((sq, tsq))
                        else:
                            if (tp > 0) != (turn > 0):
                                moves.append((sq, tsq))
                            break

            elif abs_p == QUEEN:
                for ray in geom.diag_rays[sq]:
                    for tsq in ray:
                        tp = b[tsq]
                        if tp == EMPTY:
                            moves.append((sq, tsq))
                        else:
                            if (tp > 0) != (turn > 0):
                                moves.append((sq, tsq))
                            break
                for ray in geom.ortho_rays[sq]:
                    for tsq in ray:
                        tp = b[tsq]
                        if tp == EMPTY:
                            moves.append((sq, tsq))
                        else:
                            if (tp > 0) != (turn > 0):
                                moves.append((sq, tsq))
                            break

            elif abs_p == KING:
                for tsq in geom.king_targets[sq]:
                    tp = b[tsq]
                    if tp == EMPTY or (tp > 0) != (turn > 0):
                        moves.append((sq, tsq))
                # Castling
                if self.allow_castling:
                    back_row = rows - 1 if turn == 1 else 0
                    r, c = divmod(sq, cols)
                    if r == back_row and not self.is_square_attacked(sq, -turn):
                        ks_col = self.w_ks_rook_col if turn == 1 else self.b_ks_rook_col
                        qs_col = self.w_qs_rook_col if turn == 1 else self.b_qs_rook_col
                        row_off = back_row * cols
                        if ks_col > c + 1 and b[row_off + ks_col] == ROOK * turn:
                            if all(b[row_off + cc] == EMPTY for cc in range(c + 1, ks_col)):
                                if (
                                    not self.is_square_attacked(row_off + c + 1, -turn)
                                    and not self.is_square_attacked(row_off + c + 2, -turn)
                                ):
                                    moves.append((sq, row_off + c + 2))
                        if qs_col >= 0 and qs_col < c - 1 and b[row_off + qs_col] == ROOK * turn:
                            if all(b[row_off + cc] == EMPTY for cc in range(qs_col + 1, c)):
                                if (
                                    not self.is_square_attacked(row_off + c - 1, -turn)
                                    and not self.is_square_attacked(row_off + c - 2, -turn)
                                ):
                                    moves.append((sq, row_off + c - 2))

        return moves

    def legal_moves(self) -> List[Tuple[int, int]]:
        if self._legal_moves_cache is not None:
            return self._legal_moves_cache

        pseudo = self._generate_pseudo_moves()
        legal: List[Tuple[int, int]] = []
        b = self.board
        turn = self.turn
        cols = self.cols
        rows = self.rows
        ep_sq = self.ep_sq

        for fsq, tsq in pseudo:
            piece = b[fsq]
            captured = b[tsq]
            abs_p = piece if piece > 0 else -piece

            # Handle en passant capture temporarily
            ep_cap_sq = -1
            ep_cap_piece = EMPTY
            if abs_p == PAWN and tsq == ep_sq:
                ep_cap_sq = tsq + cols if turn == 1 else tsq - cols
                ep_cap_piece = b[ep_cap_sq]
                b[ep_cap_sq] = EMPTY

            # Apply temporarily
            b[fsq] = EMPTY
            b[tsq] = piece
            old_wk, old_bk = self.w_king_sq, self.b_king_sq
            if abs_p == KING:
                if turn == 1:
                    self.w_king_sq = tsq
                else:
                    self.b_king_sq = tsq

            if not self.is_in_check(turn):
                legal.append((fsq, tsq))

            # Undo
            b[fsq] = piece
            b[tsq] = captured
            if ep_cap_sq >= 0:
                b[ep_cap_sq] = ep_cap_piece
            self.w_king_sq, self.b_king_sq = old_wk, old_bk

        self._legal_moves_cache = legal
        return legal

    def step_move(self, fsq: int, tsq: int) -> None:
        """Mutate state in-place by playing a legal move (fsq, tsq)."""
        b = self.board
        turn = self.turn
        rows, cols = self.rows, self.cols
        piece = b[fsq]
        captured = b[tsq]
        abs_p = piece if piece > 0 else -piece
        fr, fc = divmod(fsq, cols)
        tr, tc = divmod(tsq, cols)

        is_ep = abs_p == PAWN and tsq == self.ep_sq
        is_castle = abs_p == KING and abs(tc - fc) == 2

        b[fsq] = EMPTY
        if is_ep:
            cap_sq = tsq + cols if turn == 1 else tsq - cols
            b[cap_sq] = EMPTY
            captured = -PAWN * turn

        # Auto-promote to Queen on back rank
        if abs_p == PAWN and (tr == 0 or tr == rows - 1):
            b[tsq] = QUEEN * turn
        else:
            b[tsq] = piece

        # Move rook on castling
        if is_castle:
            row_off = fr * cols
            if tc > fc:
                rcol = self.w_ks_rook_col if turn == 1 else self.b_ks_rook_col
                b[row_off + rcol] = EMPTY
                b[row_off + tc - 1] = ROOK * turn
            else:
                rcol = self.w_qs_rook_col if turn == 1 else self.b_qs_rook_col
                b[row_off + rcol] = EMPTY
                b[row_off + tc + 1] = ROOK * turn

        # Update king square & castling rights
        if abs_p == KING:
            if turn == 1:
                self.w_king_sq = tsq
                self.w_ks_rook_col = -1
                self.w_qs_rook_col = -1
            else:
                self.b_king_sq = tsq
                self.b_ks_rook_col = -1
                self.b_qs_rook_col = -1
        if fr == rows - 1:
            if fc == self.w_ks_rook_col:
                self.w_ks_rook_col = -1
            if fc == self.w_qs_rook_col:
                self.w_qs_rook_col = -1
        if fr == 0:
            if fc == self.b_ks_rook_col:
                self.b_ks_rook_col = -1
            if fc == self.b_qs_rook_col:
                self.b_qs_rook_col = -1
        if tr == rows - 1:
            if tc == self.w_ks_rook_col:
                self.w_ks_rook_col = -1
            if tc == self.w_qs_rook_col:
                self.w_qs_rook_col = -1
        if tr == 0:
            if tc == self.b_ks_rook_col:
                self.b_ks_rook_col = -1
            if tc == self.b_qs_rook_col:
                self.b_qs_rook_col = -1

        # En passant target
        if abs_p == PAWN and abs(tr - fr) == 2:
            self.ep_sq = ((fr + tr) // 2) * cols + fc
        else:
            self.ep_sq = -1

        # Clocks & turn
        if abs_p == PAWN or captured != EMPTY:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1

        self.ply += 1
        self.turn = -turn
        self._legal_moves_cache = None

        key = self._position_key()
        self.pos_counts[key] = self.pos_counts.get(key, 0) + 1

    # ------------------------------------------------------------------
    # Canonical Action Mapping & Neural Encoding
    # ------------------------------------------------------------------
    def move_to_canonical_action(self, fsq: int, tsq: int) -> int:
        if self.turn == -1:
            flip = self.geom.flip_sq
            fsq = flip[fsq]
            tsq = flip[tsq]
        return fsq * self.size + tsq

    def canonical_action_to_move(self, action: int) -> Tuple[int, int]:
        fsq, tsq = divmod(action, self.size)
        if self.turn == -1:
            flip = self.geom.flip_sq
            fsq = flip[fsq]
            tsq = flip[tsq]
        return fsq, tsq

    def legal_canonical_actions(self) -> List[int]:
        moves = self.legal_moves()
        if self.turn == 1:
            sz = self.size
            return [f * sz + t for f, t in moves]
        flip = self.geom.flip_sq
        sz = self.size
        return [flip[f] * sz + flip[t] for f, t in moves]

    def step_canonical_action(self, action: int) -> None:
        fsq, tsq = self.canonical_action_to_move(action)
        self.step_move(fsq, tsq)

    def encode_canonical(self) -> np.ndarray:
        """Return (19, rows, cols) float32 tensor from side-to-move's perspective."""
        rows, cols = self.rows, self.cols
        planes = np.zeros((NUM_INPUT_PLANES, rows, cols), dtype=np.float32)
        b = self.board
        turn = self.turn

        if turn == 1:
            for sq, p in enumerate(b):
                if p == EMPTY:
                    continue
                r, c = divmod(sq, cols)
                if p > 0:
                    planes[p - 1, r, c] = 1.0
                else:
                    planes[(-p) - 1 + 8, r, c] = 1.0
        else:
            for sq, p in enumerate(b):
                if p == EMPTY:
                    continue
                r, c = divmod(sq, cols)
                mr = rows - 1 - r
                if p < 0:
                    planes[(-p) - 1, mr, c] = 1.0
                else:
                    planes[p - 1 + 8, mr, c] = 1.0

        planes[16, :, :] = 1.0  # Board mask (helps edge detection across variable M×N)
        planes[17, :, :] = min(1.0, self.halfmove_clock / 100.0)
        if self.pos_counts.get(self._position_key(), 1) >= 2:
            planes[18, :, :] = 1.0
        return planes

    # ------------------------------------------------------------------
    # Terminal / Draw Status
    # ------------------------------------------------------------------
    def is_insufficient_material(self) -> bool:
        minor_count = 0
        for p in self.board:
            if p == EMPTY:
                continue
            ap = p if p > 0 else -p
            if ap == KING:
                continue
            if ap in (PAWN, ROOK, QUEEN, ARCHBISHOP, CHANCELLOR):
                return False
            minor_count += 1
            if minor_count > 1:
                return False
        return True

    def terminal_outcome(self) -> Optional[float]:
        """Returns None if game is ongoing, else outcome from CURRENT player's perspective:
        +1.0 (current player wins), -1.0 (current player loses), 0.0 (draw).
        """
        if self.halfmove_clock >= 100 or self.ply >= self.max_plies:
            return 0.0
        if self.pos_counts.get(self._position_key(), 1) >= 3:
            return 0.0
        if self.is_insufficient_material():
            return 0.0

        moves = self.legal_moves()
        if not moves:
            return -1.0 if self.is_in_check(self.turn) else 0.0
        return None

    def move_to_uci(self, fsq: int, tsq: int) -> str:
        fr, fc = divmod(fsq, self.cols)
        tr, tc = divmod(tsq, self.cols)
        return f"{chr(97 + fc)}{self.rows - fr}{chr(97 + tc)}{self.rows - tr}"

    def render(self) -> str:
        lines = []
        for r in range(self.rows):
            rank = f"{self.rows - r:2d} "
            row_str = " ".join(PIECE_CHARS[self.board[r * self.cols + c]] for c in range(self.cols))
            lines.append(rank + row_str)
        files = "   " + " ".join(chr(97 + c) for c in range(self.cols))
        lines.append(files)
        lines.append(f"Turn: {'White' if self.turn == 1 else 'Black'} | Ply: {self.ply}")
        return "\n".join(lines)
