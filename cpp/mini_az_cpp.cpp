// Fast C++17 pybind11 backend for Mini-AlphaZero (M×N chess variants).
// Compiles cleanly with MSVC (Windows), Clang (macOS), and GCC (Linux).
//
// Features:
//  - Generalized M×N chess (5×5, 6×6, 8×8, 10×8, 10×10 with Archbishop & Chancellor)
//  - Fast batched MCTS self-play with Tree Reuse + KataGo Playout Cap Randomization
//  - Fast C++ Negamax Alpha-Beta baseline (50-100x faster than Python)
//  - Fast batched C++ Arena matches (10-30x faster Elo evaluation)

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace mini_az {

constexpr int8_t EMPTY = 0;
constexpr int8_t PAWN = 1;
constexpr int8_t KNIGHT = 2;
constexpr int8_t BISHOP = 3;
constexpr int8_t ROOK = 4;
constexpr int8_t ARCHBISHOP = 5;
constexpr int8_t CHANCELLOR = 6;
constexpr int8_t QUEEN = 7;
constexpr int8_t KING = 8;

constexpr int NUM_INPUT_PLANES = 19;
constexpr int MATE_SCORE = 100000;

constexpr int PIECE_VALUES[9] = {0, 100, 320, 335, 500, 740, 860, 920, 20000};

inline int abs_i(int x) { return x >= 0 ? x : -x; }

// ---------------------------------------------------------------------------
// Precomputed Geometry & Dynamic PSTs per (rows, cols)
// ---------------------------------------------------------------------------
struct Geometry {
    int rows = 0;
    int cols = 0;
    int size = 0;
    std::vector<std::vector<int>> knight_targets;
    std::vector<std::vector<int>> king_targets;
    std::vector<std::vector<std::vector<int>>> diag_rays;
    std::vector<std::vector<std::vector<int>>> ortho_rays;
    std::vector<int> flip_sq;
    std::array<std::vector<int>, 9> pst;
    std::vector<uint64_t> zobrist_piece; // size * 17
    uint64_t zobrist_turn = 0;
};

static const Geometry& get_geometry(int rows, int cols) {
    static std::map<std::pair<int, int>, Geometry> cache;
    auto key = std::make_pair(rows, cols);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    Geometry g;
    g.rows = rows;
    g.cols = cols;
    g.size = rows * cols;
    g.knight_targets.resize(g.size);
    g.king_targets.resize(g.size);
    g.diag_rays.resize(g.size);
    g.ortho_rays.resize(g.size);
    g.flip_sq.resize(g.size);

    const int kn_dr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    const int kn_dc[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    const int kg_dr[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    const int kg_dc[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const int d_dr[4] = {-1, -1, 1, 1};
    const int d_dc[4] = {-1, 1, -1, 1};
    const int o_dr[4] = {-1, 1, 0, 0};
    const int o_dc[4] = {0, 0, -1, 1};

    for (int sq = 0; sq < g.size; ++sq) {
        int r = sq / cols;
        int c = sq % cols;
        g.flip_sq[sq] = (rows - 1 - r) * cols + c;

        for (int i = 0; i < 8; ++i) {
            int nr = r + kn_dr[i], nc = c + kn_dc[i];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols)
                g.knight_targets[sq].push_back(nr * cols + nc);
            nr = r + kg_dr[i];
            nc = c + kg_dc[i];
            if (nr >= 0 && nr < rows && nc >= 0 && nc < cols)
                g.king_targets[sq].push_back(nr * cols + nc);
        }
        for (int i = 0; i < 4; ++i) {
            std::vector<int> ray;
            int nr = r + d_dr[i], nc = c + d_dc[i];
            while (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                ray.push_back(nr * cols + nc);
                nr += d_dr[i];
                nc += d_dc[i];
            }
            if (!ray.empty()) g.diag_rays[sq].push_back(std::move(ray));

            ray.clear();
            nr = r + o_dr[i];
            nc = c + o_dc[i];
            while (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                ray.push_back(nr * cols + nc);
                nr += o_dr[i];
                nc += o_dc[i];
            }
            if (!ray.empty()) g.ortho_rays[sq].push_back(std::move(ray));
        }
    }

    // Dynamic M×N PSTs (matching src/baselines.py)
    for (int p = 0; p < 9; ++p) g.pst[p].assign(g.size, 0);
    double mid_r = (rows - 1) / 2.0;
    double mid_c = (cols - 1) / 2.0;
    double max_r = std::max(1.0, mid_r);
    double max_c = std::max(1.0, mid_c);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            double file_c = 1.0 - std::abs(c - mid_c) / max_c;
            double rank_c = 1.0 - std::abs(r - mid_r) / max_r;
            double center = 0.5 * (file_c + rank_c);
            int rim = (r == 0 || r == rows - 1 || c == 0 || c == cols - 1) ? 1 : 0;
            double prog = double(rows - 1 - r) / std::max(1, rows - 1);

            int p_val = int(std::llround(prog * prog * 60.0 + file_c * 15.0 - 6.0));
            if (r == 1) p_val += 30;
            g.pst[PAWN][idx] = p_val;
            g.pst[KNIGHT][idx] = int(std::llround(center * 48.0 - 20.0 - rim * 12.0));
            g.pst[BISHOP][idx] = int(std::llround(center * 32.0 - 10.0 - rim * 8.0));
            g.pst[ROOK][idx] = int(std::llround(file_c * 12.0 - 4.0 + (r == 1 ? 20.0 : 0.0)));
            g.pst[ARCHBISHOP][idx] = int(std::llround(center * 44.0 - 14.0 - rim * 8.0));
            g.pst[CHANCELLOR][idx] = int(std::llround(center * 32.0 - 10.0 + (r == 1 ? 18.0 : 0.0)));
            g.pst[QUEEN][idx] = int(std::llround(center * 22.0 - 8.0 - rim * 6.0));
            g.pst[KING][idx] = int(std::llround(-prog * 30.0 - center * 12.0));
        }
    }

    // Deterministic Zobrist keys for fast repetition detection
    std::mt19937_64 zrng(0x9E3779B97F4A7C15ULL ^ (uint64_t(rows) << 8) ^ uint64_t(cols));
    g.zobrist_piece.resize(g.size * 17);
    for (auto& v : g.zobrist_piece) v = zrng();
    g.zobrist_turn = zrng();

    auto res = cache.emplace(key, std::move(g));
    return res.first->second;
}

struct PresetSpec {
    int rows;
    int cols;
    std::vector<int8_t> back_rank;
    bool allow_double_push;
    bool allow_castling;
    int max_plies;
};

static const PresetSpec& get_preset(const std::string& name) {
    static const std::unordered_map<std::string, PresetSpec> presets = {
        {"gardner-5x5", {5, 5, {ROOK, KNIGHT, BISHOP, QUEEN, KING}, false, false, 100}},
        {"mini-6x6", {6, 6, {ROOK, KNIGHT, QUEEN, KING, KNIGHT, ROOK}, false, false, 120}},
        {"classic-8x8", {8, 8, {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK}, true, true, 200}},
        {"capablanca-10x8", {8, 10, {ROOK, KNIGHT, ARCHBISHOP, BISHOP, QUEEN, KING, BISHOP, CHANCELLOR, KNIGHT, ROOK}, true, true, 220}},
        {"grand-10x10", {10, 10, {ROOK, KNIGHT, BISHOP, ARCHBISHOP, QUEEN, KING, CHANCELLOR, BISHOP, KNIGHT, ROOK}, true, true, 260}},
    };
    auto it = presets.find(name);
    if (it == presets.end()) {
        throw std::invalid_argument("Unknown preset: " + name);
    }
    return it->second;
}

// ---------------------------------------------------------------------------
// FastEnv: C++17 M×N Chess State
// ---------------------------------------------------------------------------
struct Move {
    int fsq;
    int tsq;
};

struct FastEnv {
    int rows = 6;
    int cols = 6;
    int size = 36;
    const Geometry* geom = nullptr;
    std::vector<int8_t> board;
    int turn = 1;
    int w_king_sq = -1;
    int b_king_sq = -1;
    bool allow_double_push = false;
    bool allow_castling = false;
    int w_ks_rook_col = -1;
    int w_qs_rook_col = -1;
    int b_ks_rook_col = -1;
    int b_qs_rook_col = -1;
    int ep_sq = -1;
    int halfmove_clock = 0;
    int ply = 0;
    int max_plies = 120;
    std::vector<uint64_t> hash_history;

    FastEnv() = default;

    static FastEnv from_preset(const std::string& preset_name) {
        const PresetSpec& spec = get_preset(preset_name);
        FastEnv env;
        env.rows = spec.rows;
        env.cols = spec.cols;
        env.size = spec.rows * spec.cols;
        env.geom = &get_geometry(env.rows, env.cols);
        env.board.assign(env.size, EMPTY);
        env.turn = 1;
        env.allow_double_push = spec.allow_double_push;
        env.allow_castling = spec.allow_castling;
        env.max_plies = spec.max_plies;

        int w_back = env.rows - 1;
        int b_back = 0;
        int w_pawn = env.rows - 2;
        int b_pawn = 1;
        int w_king_col = -1;

        for (int c = 0; c < env.cols; ++c) {
            int8_t code = spec.back_rank[c];
            env.board[w_back * env.cols + c] = code;
            env.board[b_back * env.cols + c] = -code;
            env.board[w_pawn * env.cols + c] = PAWN;
            env.board[b_pawn * env.cols + c] = -PAWN;
            if (code == KING) {
                w_king_col = c;
                env.w_king_sq = w_back * env.cols + c;
                env.b_king_sq = b_back * env.cols + c;
            }
        }
        if (spec.allow_castling && w_king_col >= 0) {
            int ks = (env.board[w_back * env.cols + (env.cols - 1)] == ROOK) ? (env.cols - 1) : -1;
            int qs = (env.board[w_back * env.cols] == ROOK) ? 0 : -1;
            env.w_ks_rook_col = ks;
            env.w_qs_rook_col = qs;
            env.b_ks_rook_col = ks;
            env.b_qs_rook_col = qs;
        }
        env.hash_history.reserve(spec.max_plies + 4);
        env.hash_history.push_back(env.compute_hash());
        return env;
    }

    static FastEnv from_board_list(
        int rows_,
        int cols_,
        const std::vector<int>& board_,
        int turn_,
        bool allow_double_push_,
        bool allow_castling_,
        int w_ks, int w_qs, int b_ks, int b_qs,
        int ep_sq_,
        int halfmove_,
        int ply_,
        int max_plies_
    ) {
        FastEnv env;
        env.rows = rows_;
        env.cols = cols_;
        env.size = rows_ * cols_;
        env.geom = &get_geometry(rows_, cols_);
        env.board.resize(env.size);
        for (int i = 0; i < env.size; ++i) {
            int8_t p = static_cast<int8_t>(board_[i]);
            env.board[i] = p;
            if (p == KING) env.w_king_sq = i;
            else if (p == -KING) env.b_king_sq = i;
        }
        env.turn = turn_;
        env.allow_double_push = allow_double_push_;
        env.allow_castling = allow_castling_;
        env.w_ks_rook_col = w_ks;
        env.w_qs_rook_col = w_qs;
        env.b_ks_rook_col = b_ks;
        env.b_qs_rook_col = b_qs;
        env.ep_sq = ep_sq_;
        env.halfmove_clock = halfmove_;
        env.ply = ply_;
        env.max_plies = max_plies_;
        env.hash_history.push_back(env.compute_hash());
        return env;
    }

    inline int action_size() const { return size * size; }

    uint64_t compute_hash() const {
        uint64_t h = (turn == 1) ? 0ULL : geom->zobrist_turn;
        const auto& zp = geom->zobrist_piece;
        for (int sq = 0; sq < size; ++sq) {
            int8_t p = board[sq];
            if (p != EMPTY) {
                h ^= zp[sq * 17 + (p + 8)];
            }
        }
        h ^= uint64_t(w_ks_rook_col + 2) * 0xBF58476D1CE4E5B9ULL;
        h ^= uint64_t(w_qs_rook_col + 2) * 0x94D049BB133111EBULL;
        h ^= uint64_t(b_ks_rook_col + 2) * 0x2545F4914F6CDD1DULL;
        h ^= uint64_t(b_qs_rook_col + 2) * 0x369DEA0F31A53F85ULL;
        if (ep_sq >= 0) h ^= uint64_t(ep_sq + 1) * 0xD6E8FEB86659FD93ULL;
        return h;
    }

    int repetition_count() const {
        if (hash_history.empty()) return 1;
        uint64_t cur = hash_history.back();
        int cnt = 1;
        int n = static_cast<int>(hash_history.size());
        int min_idx = std::max(0, n - 1 - halfmove_clock);
        for (int i = n - 3; i >= min_idx; i -= 2) {
            if (hash_history[i] == cur) ++cnt;
        }
        return cnt;
    }

    bool is_square_attacked(int sq, int by_color) const {
        int r = sq / cols;
        int c = sq % cols;

        // 1. Pawn attacks
        int8_t pawn_code = static_cast<int8_t>(PAWN * by_color);
        int src_r = (by_color == 1) ? (r + 1) : (r - 1);
        if (src_r >= 0 && src_r < rows) {
            int row_off = src_r * cols;
            if (c > 0 && board[row_off + c - 1] == pawn_code) return true;
            if (c + 1 < cols && board[row_off + c + 1] == pawn_code) return true;
        }

        // 2. Knight / Archbishop / Chancellor
        int8_t n_c = static_cast<int8_t>(KNIGHT * by_color);
        int8_t a_c = static_cast<int8_t>(ARCHBISHOP * by_color);
        int8_t ch_c = static_cast<int8_t>(CHANCELLOR * by_color);
        for (int nsq : geom->knight_targets[sq]) {
            int8_t p = board[nsq];
            if (p == n_c || p == a_c || p == ch_c) return true;
        }

        // 3. King
        int8_t k_c = static_cast<int8_t>(KING * by_color);
        for (int ksq : geom->king_targets[sq]) {
            if (board[ksq] == k_c) return true;
        }

        // 4. Diagonal sliders
        int8_t b_c = static_cast<int8_t>(BISHOP * by_color);
        int8_t q_c = static_cast<int8_t>(QUEEN * by_color);
        for (const auto& ray : geom->diag_rays[sq]) {
            for (int tsq : ray) {
                int8_t p = board[tsq];
                if (p != EMPTY) {
                    if (p == b_c || p == a_c || p == q_c) return true;
                    break;
                }
            }
        }

        // 5. Orthogonal sliders
        int8_t r_c = static_cast<int8_t>(ROOK * by_color);
        for (const auto& ray : geom->ortho_rays[sq]) {
            for (int tsq : ray) {
                int8_t p = board[tsq];
                if (p != EMPTY) {
                    if (p == r_c || p == ch_c || p == q_c) return true;
                    break;
                }
            }
        }
        return false;
    }

    inline bool is_in_check(int color) const {
        int ksq = (color == 1) ? w_king_sq : b_king_sq;
        return ksq >= 0 && is_square_attacked(ksq, -color);
    }

    void generate_legal_moves(std::vector<Move>& out) {
        out.clear();
        std::vector<Move> pseudo;
        pseudo.reserve(64);

        int forward = (turn == 1) ? -cols : cols;
        int pawn_start_row = (turn == 1) ? (rows - 2) : 1;

        for (int sq = 0; sq < size; ++sq) {
            int8_t p = board[sq];
            if (p == EMPTY || ((p > 0) != (turn > 0))) continue;
            int abs_p = p > 0 ? p : -p;

            if (abs_p == PAWN) {
                int r = sq / cols, c = sq % cols;
                int one = sq + forward;
                if (one >= 0 && one < size && board[one] == EMPTY) {
                    pseudo.push_back({sq, one});
                    if (allow_double_push && r == pawn_start_row) {
                        int two = one + forward;
                        if (two >= 0 && two < size && board[two] == EMPTY)
                            pseudo.push_back({sq, two});
                    }
                }
                int nr = (turn == 1) ? (r - 1) : (r + 1);
                if (nr >= 0 && nr < rows) {
                    int row_off = nr * cols;
                    if (c > 0) {
                        int tsq = row_off + c - 1;
                        int8_t tp = board[tsq];
                        if ((tp != EMPTY && ((tp > 0) != (turn > 0))) || tsq == ep_sq)
                            pseudo.push_back({sq, tsq});
                    }
                    if (c + 1 < cols) {
                        int tsq = row_off + c + 1;
                        int8_t tp = board[tsq];
                        if ((tp != EMPTY && ((tp > 0) != (turn > 0))) || tsq == ep_sq)
                            pseudo.push_back({sq, tsq});
                    }
                }
            } else if (abs_p == KNIGHT) {
                for (int tsq : geom->knight_targets[sq]) {
                    int8_t tp = board[tsq];
                    if (tp == EMPTY || ((tp > 0) != (turn > 0))) pseudo.push_back({sq, tsq});
                }
            } else if (abs_p == BISHOP) {
                for (const auto& ray : geom->diag_rays[sq]) {
                    for (int tsq : ray) {
                        int8_t tp = board[tsq];
                        if (tp == EMPTY) pseudo.push_back({sq, tsq});
                        else {
                            if ((tp > 0) != (turn > 0)) pseudo.push_back({sq, tsq});
                            break;
                        }
                    }
                }
            } else if (abs_p == ROOK) {
                for (const auto& ray : geom->ortho_rays[sq]) {
                    for (int tsq : ray) {
                        int8_t tp = board[tsq];
                        if (tp == EMPTY) pseudo.push_back({sq, tsq});
                        else {
                            if ((tp > 0) != (turn > 0)) pseudo.push_back({sq, tsq});
                            break;
                        }
                    }
                }
            } else if (abs_p == ARCHBISHOP) {
                for (int tsq : geom->knight_targets[sq]) {
                    int8_t tp = board[tsq];
                    if (tp == EMPTY || ((tp > 0) != (turn > 0))) pseudo.push_back({sq, tsq});
                }
                for (const auto& ray : geom->diag_rays[sq]) {
                    for (int tsq : ray) {
                        int8_t tp = board[tsq];
                        if (tp == EMPTY) pseudo.push_back({sq, tsq});
                        else {
                            if ((tp > 0) != (turn > 0)) pseudo.push_back({sq, tsq});
                            break;
                        }
                    }
                }
            } else if (abs_p == CHANCELLOR) {
                for (int tsq : geom->knight_targets[sq]) {
                    int8_t tp = board[tsq];
                    if (tp == EMPTY || ((tp > 0) != (turn > 0))) pseudo.push_back({sq, tsq});
                }
                for (const auto& ray : geom->ortho_rays[sq]) {
                    for (int tsq : ray) {
                        int8_t tp = board[tsq];
                        if (tp == EMPTY) pseudo.push_back({sq, tsq});
                        else {
                            if ((tp > 0) != (turn > 0)) pseudo.push_back({sq, tsq});
                            break;
                        }
                    }
                }
            } else if (abs_p == QUEEN) {
                for (const auto& ray : geom->diag_rays[sq]) {
                    for (int tsq : ray) {
                        int8_t tp = board[tsq];
                        if (tp == EMPTY) pseudo.push_back({sq, tsq});
                        else {
                            if ((tp > 0) != (turn > 0)) pseudo.push_back({sq, tsq});
                            break;
                        }
                    }
                }
                for (const auto& ray : geom->ortho_rays[sq]) {
                    for (int tsq : ray) {
                        int8_t tp = board[tsq];
                        if (tp == EMPTY) pseudo.push_back({sq, tsq});
                        else {
                            if ((tp > 0) != (turn > 0)) pseudo.push_back({sq, tsq});
                            break;
                        }
                    }
                }
            } else if (abs_p == KING) {
                for (int tsq : geom->king_targets[sq]) {
                    int8_t tp = board[tsq];
                    if (tp == EMPTY || ((tp > 0) != (turn > 0))) pseudo.push_back({sq, tsq});
                }
                if (allow_castling) {
                    int back_row = (turn == 1) ? (rows - 1) : 0;
                    int r = sq / cols, c = sq % cols;
                    if (r == back_row && !is_square_attacked(sq, -turn)) {
                        int ks_col = (turn == 1) ? w_ks_rook_col : b_ks_rook_col;
                        int qs_col = (turn == 1) ? w_qs_rook_col : b_qs_rook_col;
                        int row_off = back_row * cols;
                        if (ks_col > c + 1 && board[row_off + ks_col] == ROOK * turn) {
                            bool empty_path = true;
                            for (int cc = c + 1; cc < ks_col; ++cc)
                                if (board[row_off + cc] != EMPTY) { empty_path = false; break; }
                            if (empty_path &&
                                !is_square_attacked(row_off + c + 1, -turn) &&
                                !is_square_attacked(row_off + c + 2, -turn)) {
                                pseudo.push_back({sq, row_off + c + 2});
                            }
                        }
                        if (qs_col >= 0 && qs_col < c - 1 && board[row_off + qs_col] == ROOK * turn) {
                            bool empty_path = true;
                            for (int cc = qs_col + 1; cc < c; ++cc)
                                if (board[row_off + cc] != EMPTY) { empty_path = false; break; }
                            if (empty_path &&
                                !is_square_attacked(row_off + c - 1, -turn) &&
                                !is_square_attacked(row_off + c - 2, -turn)) {
                                pseudo.push_back({sq, row_off + c - 2});
                            }
                        }
                    }
                }
            }
        }

        // Filter illegal moves leaving king in check
        for (const Move& m : pseudo) {
            int8_t piece = board[m.fsq];
            int8_t captured = board[m.tsq];
            int abs_p = piece > 0 ? piece : -piece;
            int ep_cap_sq = -1;
            int8_t ep_cap_piece = EMPTY;
            if (abs_p == PAWN && m.tsq == ep_sq) {
                ep_cap_sq = (turn == 1) ? (m.tsq + cols) : (m.tsq - cols);
                ep_cap_piece = board[ep_cap_sq];
                board[ep_cap_sq] = EMPTY;
            }

            board[m.fsq] = EMPTY;
            board[m.tsq] = piece;
            int old_wk = w_king_sq, old_bk = b_king_sq;
            if (abs_p == KING) {
                if (turn == 1) w_king_sq = m.tsq;
                else b_king_sq = m.tsq;
            }

            if (!is_in_check(turn)) out.push_back(m);

            board[m.fsq] = piece;
            board[m.tsq] = captured;
            if (ep_cap_sq >= 0) board[ep_cap_sq] = ep_cap_piece;
            w_king_sq = old_wk;
            b_king_sq = old_bk;
        }
    }

    void step_move(int fsq, int tsq) {
        int8_t piece = board[fsq];
        int8_t captured = board[tsq];
        int abs_p = piece > 0 ? piece : -piece;
        int fr = fsq / cols, fc = fsq % cols;
        int tr = tsq / cols, tc = tsq % cols;

        bool is_ep = (abs_p == PAWN && tsq == ep_sq);
        bool is_castle = (abs_p == KING && abs_i(tc - fc) == 2);

        board[fsq] = EMPTY;
        if (is_ep) {
            int cap_sq = (turn == 1) ? (tsq + cols) : (tsq - cols);
            board[cap_sq] = EMPTY;
            captured = static_cast<int8_t>(-PAWN * turn);
        }

        if (abs_p == PAWN && (tr == 0 || tr == rows - 1)) {
            board[tsq] = static_cast<int8_t>(QUEEN * turn);
        } else {
            board[tsq] = piece;
        }

        if (is_castle) {
            int row_off = fr * cols;
            if (tc > fc) {
                int rcol = (turn == 1) ? w_ks_rook_col : b_ks_rook_col;
                board[row_off + rcol] = EMPTY;
                board[row_off + tc - 1] = static_cast<int8_t>(ROOK * turn);
            } else {
                int rcol = (turn == 1) ? w_qs_rook_col : b_qs_rook_col;
                board[row_off + rcol] = EMPTY;
                board[row_off + tc + 1] = static_cast<int8_t>(ROOK * turn);
            }
        }

        if (abs_p == KING) {
            if (turn == 1) { w_king_sq = tsq; w_ks_rook_col = -1; w_qs_rook_col = -1; }
            else { b_king_sq = tsq; b_ks_rook_col = -1; b_qs_rook_col = -1; }
        }
        if (fr == rows - 1) {
            if (fc == w_ks_rook_col) w_ks_rook_col = -1;
            if (fc == w_qs_rook_col) w_qs_rook_col = -1;
        }
        if (fr == 0) {
            if (fc == b_ks_rook_col) b_ks_rook_col = -1;
            if (fc == b_qs_rook_col) b_qs_rook_col = -1;
        }
        if (tr == rows - 1) {
            if (tc == w_ks_rook_col) w_ks_rook_col = -1;
            if (tc == w_qs_rook_col) w_qs_rook_col = -1;
        }
        if (tr == 0) {
            if (tc == b_ks_rook_col) b_ks_rook_col = -1;
            if (tc == b_qs_rook_col) b_qs_rook_col = -1;
        }

        if (abs_p == PAWN && abs_i(tr - fr) == 2) {
            ep_sq = ((fr + tr) / 2) * cols + fc;
        } else {
            ep_sq = -1;
        }

        if (abs_p == PAWN || captured != EMPTY) halfmove_clock = 0;
        else ++halfmove_clock;

        ++ply;
        turn = -turn;
        hash_history.push_back(compute_hash());
    }

    inline int move_to_canonical(int fsq, int tsq) const {
        if (turn == -1) {
            fsq = geom->flip_sq[fsq];
            tsq = geom->flip_sq[tsq];
        }
        return fsq * size + tsq;
    }

    inline Move canonical_to_move(int action) const {
        int fsq = action / size;
        int tsq = action % size;
        if (turn == -1) {
            fsq = geom->flip_sq[fsq];
            tsq = geom->flip_sq[tsq];
        }
        return {fsq, tsq};
    }

    inline void step_canonical(int action) {
        Move m = canonical_to_move(action);
        step_move(m.fsq, m.tsq);
    }

    std::vector<int> legal_canonical_actions() {
        std::vector<Move> moves;
        generate_legal_moves(moves);
        std::vector<int> acts;
        acts.reserve(moves.size());
        if (turn == 1) {
            for (const auto& m : moves) acts.push_back(m.fsq * size + m.tsq);
        } else {
            const auto& fl = geom->flip_sq;
            for (const auto& m : moves) acts.push_back(fl[m.fsq] * size + fl[m.tsq]);
        }
        return acts;
    }

    bool is_insufficient_material() const {
        int minor_count = 0;
        for (int8_t p : board) {
            if (p == EMPTY) continue;
            int ap = p > 0 ? p : -p;
            if (ap == KING) continue;
            if (ap == PAWN || ap == ROOK || ap == QUEEN || ap == ARCHBISHOP || ap == CHANCELLOR)
                return false;
            if (++minor_count > 1) return false;
        }
        return true;
    }

    // Returns: 2 = ongoing, 1 = current wins, -1 = current loses, 0 = draw
    int terminal_status() {
        if (halfmove_clock >= 100 || ply >= max_plies) return 0;
        if (repetition_count() >= 3) return 0;
        if (is_insufficient_material()) return 0;
        std::vector<Move> moves;
        generate_legal_moves(moves);
        if (moves.empty()) {
            return is_in_check(turn) ? -1 : 0;
        }
        return 2;
    }

    void encode_canonical_into(float* dst) const {
        const int plane_size = size;
        std::memset(dst, 0, sizeof(float) * NUM_INPUT_PLANES * plane_size);
        if (turn == 1) {
            for (int sq = 0; sq < size; ++sq) {
                int8_t p = board[sq];
                if (p == EMPTY) continue;
                int ch = (p > 0) ? (p - 1) : ((-p) - 1 + 8);
                dst[ch * plane_size + sq] = 1.0f;
            }
        } else {
            const auto& fl = geom->flip_sq;
            for (int sq = 0; sq < size; ++sq) {
                int8_t p = board[sq];
                if (p == EMPTY) continue;
                int ch = (p < 0) ? ((-p) - 1) : (p - 1 + 8);
                dst[ch * plane_size + fl[sq]] = 1.0f;
            }
        }
        float* p16 = dst + 16 * plane_size;
        for (int i = 0; i < plane_size; ++i) p16[i] = 1.0f;

        float hm = std::min(1.0f, float(halfmove_clock) / 100.0f);
        float* p17 = dst + 17 * plane_size;
        for (int i = 0; i < plane_size; ++i) p17[i] = hm;

        if (repetition_count() >= 2) {
            float* p18 = dst + 18 * plane_size;
            for (int i = 0; i < plane_size; ++i) p18[i] = 1.0f;
        }
    }

    int evaluate_static() const {
        int score = 0;
        const auto& fl = geom->flip_sq;
        for (int sq = 0; sq < size; ++sq) {
            int8_t p = board[sq];
            if (p == EMPTY) continue;
            if (p > 0) score += PIECE_VALUES[p] + geom->pst[p][sq];
            else {
                int ap = -p;
                score -= PIECE_VALUES[ap] + geom->pst[ap][fl[sq]];
            }
        }
        return (turn == 1) ? score : -score;
    }
};

// ---------------------------------------------------------------------------
// Fast C++ Alpha-Beta Baseline (50-100x faster than Python)
// ---------------------------------------------------------------------------
static int ab_negamax(FastEnv& env, int depth, int alpha, int beta, int ply) {
    int st = env.terminal_status();
    if (st != 2) {
        if (st == -1) return -MATE_SCORE + ply;
        if (st == 1) return MATE_SCORE - ply;
        return 0;
    }
    if (depth <= 0) return env.evaluate_static();

    std::vector<Move> moves;
    env.generate_legal_moves(moves);

    // MVV-LVA + promotion move ordering
    std::vector<std::pair<int, Move>> ordered;
    ordered.reserve(moves.size());
    for (const Move& m : moves) {
        int cap = abs_i(env.board[m.tsq]);
        int att = abs_i(env.board[m.fsq]);
        int s = 0;
        if (cap != EMPTY) s += 10000 + PIECE_VALUES[cap] * 10 - PIECE_VALUES[att];
        if (att == PAWN) {
            int tr = m.tsq / env.cols;
            if (tr == 0 || tr == env.rows - 1) s += 9000;
        }
        ordered.push_back({s, m});
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    int best = -MATE_SCORE - 1;
    for (const auto& item : ordered) {
        FastEnv child = env;
        child.step_move(item.second.fsq, item.second.tsq);
        int val = -ab_negamax(child, depth - 1, -beta, -alpha, ply + 1);
        if (val > best) best = val;
        if (best > alpha) alpha = best;
        if (alpha >= beta) break;
    }
    return best;
}

static int ab_select_canonical(FastEnv& env, int depth, int noise_cp, std::mt19937_64& rng) {
    std::vector<Move> moves;
    env.generate_legal_moves(moves);
    if (moves.size() == 1) return env.move_to_canonical(moves[0].fsq, moves[0].tsq);

    std::vector<std::pair<int, Move>> ordered;
    ordered.reserve(moves.size());
    for (const Move& m : moves) {
        int cap = abs_i(env.board[m.tsq]);
        int att = abs_i(env.board[m.fsq]);
        int s = 0;
        if (cap != EMPTY) s += 10000 + PIECE_VALUES[cap] * 10 - PIECE_VALUES[att];
        if (att == PAWN) {
            int tr = m.tsq / env.cols;
            if (tr == 0 || tr == env.rows - 1) s += 9000;
        }
        ordered.push_back({s, m});
    }
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    int best_val = -MATE_SCORE - 100;
    Move best_move = ordered[0].second;
    int alpha = -MATE_SCORE - 100;
    int beta = MATE_SCORE + 100;
    std::uniform_int_distribution<int> jitter(-noise_cp, noise_cp);

    for (const auto& item : ordered) {
        FastEnv child = env;
        child.step_move(item.second.fsq, item.second.tsq);
        int val = -ab_negamax(child, depth - 1, -beta, -alpha, 1);
        if (noise_cp > 0 && abs_i(val) < MATE_SCORE - 1000) val += jitter(rng);
        if (val > best_val) {
            best_val = val;
            best_move = item.second;
        }
        if (val > alpha) alpha = val;
    }
    return env.move_to_canonical(best_move.fsq, best_move.tsq);
}

static int greedy_select_canonical(FastEnv& env, std::mt19937_64& rng) {
    std::vector<Move> moves;
    env.generate_legal_moves(moves);
    int best_score = -1000000000;
    std::vector<Move> best;
    for (const Move& m : moves) {
        int cap = abs_i(env.board[m.tsq]);
        int piece = abs_i(env.board[m.fsq]);
        int tr = m.tsq / env.cols;
        int score = PIECE_VALUES[cap];
        if (piece == PAWN && (tr == 0 || tr == env.rows - 1))
            score += PIECE_VALUES[QUEEN] - PIECE_VALUES[PAWN];
        if (score > best_score) {
            best_score = score;
            best.clear();
            best.push_back(m);
        } else if (score == best_score) {
            best.push_back(m);
        }
    }
    std::uniform_int_distribution<size_t> dist(0, best.size() - 1);
    Move chosen = best[dist(rng)];
    return env.move_to_canonical(chosen.fsq, chosen.tsq);
}

// ---------------------------------------------------------------------------
// Fast C++ MCTS Node + Tree Reuse + Playout Cap Randomization
// ---------------------------------------------------------------------------
struct MCTSNode {
    float prior = 1.0f;
    int visit_count = 0;
    double value_sum = 0.0;
    bool is_expanded = false;
    std::vector<std::pair<int, std::unique_ptr<MCTSNode>>> children;

    inline double q_value() const {
        return visit_count > 0 ? (value_sum / visit_count) : 0.0;
    }
};

static void expand_node(
    MCTSNode* node,
    const std::vector<int>& legal_actions,
    const float* logits,
    bool add_noise,
    float dirichlet_alpha,
    float dirichlet_eps,
    std::mt19937_64& rng
) {
    const size_t k = legal_actions.size();
    std::vector<double> probs(k);
    double max_l = -1e30;
    for (size_t i = 0; i < k; ++i) {
        double v = logits[legal_actions[i]];
        if (v > max_l) max_l = v;
    }
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        probs[i] = std::exp(double(logits[legal_actions[i]]) - max_l);
        sum += probs[i];
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        for (size_t i = 0; i < k; ++i) probs[i] = 1.0 / double(k);
    } else {
        for (size_t i = 0; i < k; ++i) probs[i] /= sum;
    }

    if (add_noise && k > 1) {
        std::gamma_distribution<double> gamma(dirichlet_alpha, 1.0);
        std::vector<double> noise(k);
        double nsum = 0.0;
        for (size_t i = 0; i < k; ++i) {
            noise[i] = gamma(rng);
            nsum += noise[i];
        }
        if (nsum > 0.0) {
            for (size_t i = 0; i < k; ++i) {
                probs[i] = (1.0 - dirichlet_eps) * probs[i] + dirichlet_eps * (noise[i] / nsum);
            }
        }
    }

    node->children.clear();
    node->children.reserve(k);
    for (size_t i = 0; i < k; ++i) {
        auto child = std::make_unique<MCTSNode>();
        child->prior = static_cast<float>(probs[i]);
        node->children.emplace_back(legal_actions[i], std::move(child));
    }
    node->is_expanded = true;
}

static void add_dirichlet_to_expanded_root(
    MCTSNode* root,
    float dirichlet_alpha,
    float dirichlet_eps,
    std::mt19937_64& rng
) {
    size_t k = root->children.size();
    if (k <= 1) return;
    std::gamma_distribution<double> gamma(dirichlet_alpha, 1.0);
    std::vector<double> noise(k);
    double nsum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        noise[i] = gamma(rng);
        nsum += noise[i];
    }
    if (nsum <= 0.0) return;
    for (size_t i = 0; i < k; ++i) {
        root->children[i].second->prior = static_cast<float>(
            (1.0 - dirichlet_eps) * root->children[i].second->prior + dirichlet_eps * (noise[i] / nsum)
        );
    }
}

static std::pair<int, MCTSNode*> select_child(MCTSNode* node, float c_puct) {
    double sqrt_n = std::sqrt(double(std::max(1, node->visit_count)));
    double best_score = -1e30;
    int best_action = -1;
    MCTSNode* best_child = nullptr;
    for (auto& kv : node->children) {
        MCTSNode* ch = kv.second.get();
        double q = ch->visit_count > 0 ? -ch->q_value() : 0.0;
        double u = double(c_puct) * double(ch->prior) * sqrt_n / double(1 + ch->visit_count);
        double sc = q + u;
        if (sc > best_score) {
            best_score = sc;
            best_action = kv.first;
            best_child = ch;
        }
    }
    return {best_action, best_child};
}

static void backpropagate(const std::vector<MCTSNode*>& path, double leaf_val) {
    double val = leaf_val;
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        (*it)->visit_count += 1;
        (*it)->value_sum += val;
        val = -val;
    }
}

static std::unique_ptr<MCTSNode> reuse_subtree(MCTSNode* root, int chosen_action) {
    for (auto& kv : root->children) {
        if (kv.first == chosen_action) {
            return std::move(kv.second);
        }
    }
    return std::make_unique<MCTSNode>();
}

static int sample_from_visits(
    MCTSNode* root,
    float temperature,
    std::mt19937_64& rng,
    std::vector<int>& out_actions,
    std::vector<float>& out_target_probs
) {
    size_t k = root->children.size();
    out_actions.resize(k);
    out_target_probs.resize(k);
    double vsum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        out_actions[i] = root->children[i].first;
        vsum += double(root->children[i].second->visit_count);
    }
    if (vsum <= 0.0) {
        for (size_t i = 0; i < k; ++i) out_target_probs[i] = 1.0f / float(k);
    } else {
        for (size_t i = 0; i < k; ++i)
            out_target_probs[i] = float(double(root->children[i].second->visit_count) / vsum);
    }

    if (temperature <= 1e-3f) {
        size_t best_i = 0;
        for (size_t i = 1; i < k; ++i) {
            if (out_target_probs[i] > out_target_probs[best_i]) best_i = i;
        }
        return out_actions[best_i];
    }

    std::vector<double> w(k);
    double max_lw = -1e30;
    for (size_t i = 0; i < k; ++i) {
        double v = std::max(1e-12, double(root->children[i].second->visit_count));
        w[i] = std::log(v) / double(temperature);
        if (w[i] > max_lw) max_lw = w[i];
    }
    double wsum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        w[i] = std::exp(w[i] - max_lw);
        wsum += w[i];
    }
    std::uniform_real_distribution<double> u01(0.0, wsum);
    double r = u01(rng);
    double acc = 0.0;
    for (size_t i = 0; i < k; ++i) {
        acc += w[i];
        if (r <= acc) return out_actions[i];
    }
    return out_actions.back();
}

// ---------------------------------------------------------------------------
// FastSelfPlaySession: Zero-pickling batched C++ MCTS self-play
// ---------------------------------------------------------------------------
struct RecordedStep {
    std::vector<float> state;
    std::vector<int> actions;
    std::vector<float> probs;
    int turn;
};

struct FinishedSample {
    std::vector<float> state;
    std::vector<int> actions;
    std::vector<float> probs;
    float value;
};

class FastSelfPlaySession {
public:
    FastSelfPlaySession(
        std::string preset_name,
        int num_games,
        int num_parallel,
        int full_sims,
        int fast_sims,
        float full_prob,
        float c_puct,
        float dirichlet_alpha,
        float dirichlet_eps,
        int temp_plies,
        float eval_temp,
        bool tree_reuse,
        uint64_t seed
    )
        : preset_name_(std::move(preset_name)),
          num_games_(num_games),
          full_sims_(full_sims),
          fast_sims_(fast_sims),
          full_prob_(full_prob),
          c_puct_(c_puct),
          dirichlet_alpha_(dirichlet_alpha),
          dirichlet_eps_(dirichlet_eps),
          temp_plies_(temp_plies),
          eval_temp_(eval_temp),
          tree_reuse_(tree_reuse),
          rng_(seed) {
        const PresetSpec& spec = get_preset(preset_name_);
        rows_ = spec.rows;
        cols_ = spec.cols;
        size_ = rows_ * cols_;

        int init_n = std::min(num_parallel, num_games);
        slots_.reserve(init_n);
        for (int i = 0; i < init_n; ++i) {
            Slot s;
            s.env = FastEnv::from_preset(preset_name_);
            s.root = std::make_unique<MCTSNode>();
            setup_move_budget(s);
            slots_.push_back(std::move(s));
            ++games_started_;
        }
    }

    bool is_done() const { return slots_.empty(); }

    // Advance all active games until they need a batched neural-net evaluation.
    // Returns float32 numpy array of shape (B, 19, rows, cols). If B == 0, session is done.
    py::array_t<float> next_batch() {
        pending_.clear();

        while (!slots_.empty()) {
            // 1. Check any slot that needs root expansion or another simulation
            for (size_t si = 0; si < slots_.size(); ++si) {
                Slot& s = slots_[si];

                // If root isn't expanded yet, queue root for eval
                if (!s.root->is_expanded) {
                    PendingEval pe;
                    pe.slot_idx = si;
                    pe.is_root = true;
                    pe.leaf_env = s.env;
                    pe.path = {s.root.get()};
                    pending_.push_back(std::move(pe));
                    continue;
                }

                // If root was reused from prior move, add Dirichlet noise once on full-search plies
                if (!s.noise_applied) {
                    if (s.is_full_search) {
                        add_dirichlet_to_expanded_root(s.root.get(), dirichlet_alpha_, dirichlet_eps_, rng_);
                    }
                    s.noise_applied = true;
                }

                // Run simulations until we hit a non-terminal leaf or finish this move's sim budget
                while (s.sims_done < s.target_sims) {
                    FastEnv sim_env = s.env;
                    MCTSNode* node = s.root.get();
                    std::vector<MCTSNode*> path;
                    path.reserve(32);
                    path.push_back(node);

                    while (node->is_expanded && !node->children.empty()) {
                        auto [act, child] = select_child(node, c_puct_);
                        sim_env.step_canonical(act);
                        node = child;
                        path.push_back(node);
                    }

                    ++s.sims_done;
                    int st = sim_env.terminal_status();
                    if (st != 2) {
                        backpropagate(path, double(st));
                    } else {
                        PendingEval pe;
                        pe.slot_idx = si;
                        pe.is_root = false;
                        pe.leaf_env = std::move(sim_env);
                        pe.path = std::move(path);
                        pending_.push_back(std::move(pe));
                        break;
                    }
                }
            }

            if (!pending_.empty()) {
                break;
            }

            // No pending evals means all slots finished their sim budget -> step moves!
            step_finished_slots();
        }

        const size_t B = pending_.size();
        py::array_t<float> out({static_cast<py::ssize_t>(B),
                                static_cast<py::ssize_t>(NUM_INPUT_PLANES),
                                static_cast<py::ssize_t>(rows_),
                                static_cast<py::ssize_t>(cols_)});
        float* ptr = out.mutable_data();
        const size_t stride = size_t(NUM_INPUT_PLANES) * size_;
        for (size_t i = 0; i < B; ++i) {
            pending_[i].leaf_env.encode_canonical_into(ptr + i * stride);
        }
        return out;
    }

    void apply_batch(py::array_t<float, py::array::c_style | py::array::forcecast> logits_arr,
                     py::array_t<float, py::array::c_style | py::array::forcecast> vals_arr) {
        const float* logits = logits_arr.data();
        const float* vals = vals_arr.data();
        const size_t act_sz = size_t(size_) * size_;

        for (size_t i = 0; i < pending_.size(); ++i) {
            PendingEval& pe = pending_[i];
            Slot& s = slots_[pe.slot_idx];
            MCTSNode* leaf = pe.path.back();
            auto legal = pe.leaf_env.legal_canonical_actions();
            bool noise = pe.is_root && s.is_full_search;
            expand_node(leaf, legal, logits + i * act_sz, noise, dirichlet_alpha_, dirichlet_eps_, rng_);
            if (pe.is_root) {
                s.noise_applied = true;
                leaf->visit_count = 1;
                leaf->value_sum = double(vals[i]);
            } else {
                backpropagate(pe.path, double(vals[i]));
            }
        }
        pending_.clear();

        // Advance any slot that reached its simulation budget
        step_finished_slots();
    }

    py::tuple harvest_results() {
        const size_t N = samples_.size();
        py::array_t<float> states_arr({static_cast<py::ssize_t>(N),
                                       static_cast<py::ssize_t>(NUM_INPUT_PLANES),
                                       static_cast<py::ssize_t>(rows_),
                                       static_cast<py::ssize_t>(cols_)});
        py::array_t<float> vals_arr({static_cast<py::ssize_t>(N)});
        py::list actions_list;
        py::list probs_list;

        float* s_ptr = states_arr.mutable_data();
        float* v_ptr = vals_arr.mutable_data();
        const size_t stride = size_t(NUM_INPUT_PLANES) * size_;

        for (size_t i = 0; i < N; ++i) {
            const auto& smp = samples_[i];
            std::memcpy(s_ptr + i * stride, smp.state.data(), sizeof(float) * stride);
            v_ptr[i] = smp.value;

            py::array_t<int32_t> a_arr(smp.actions.size());
            py::array_t<float> p_arr(smp.probs.size());
            std::memcpy(a_arr.mutable_data(), smp.actions.data(), sizeof(int32_t) * smp.actions.size());
            std::memcpy(p_arr.mutable_data(), smp.probs.data(), sizeof(float) * smp.probs.size());
            actions_list.append(std::move(a_arr));
            probs_list.append(std::move(p_arr));
        }

        py::dict stats;
        stats["games"] = games_finished_;
        stats["white_wins"] = white_wins_;
        stats["black_wins"] = black_wins_;
        stats["draws"] = draws_;
        stats["total_plies"] = total_plies_;
        return py::make_tuple(states_arr, actions_list, probs_list, vals_arr, stats);
    }

private:
    struct Slot {
        FastEnv env;
        std::unique_ptr<MCTSNode> root;
        std::vector<RecordedStep> history;
        int sims_done = 0;
        int target_sims = 64;
        bool is_full_search = true;
        bool noise_applied = false;
    };

    struct PendingEval {
        size_t slot_idx = 0;
        bool is_root = false;
        FastEnv leaf_env;
        std::vector<MCTSNode*> path;
    };

    void setup_move_budget(Slot& s) {
        s.sims_done = 0;
        s.noise_applied = false;
        if (fast_sims_ > 0 && full_prob_ < 0.999f) {
            std::uniform_real_distribution<float> u(0.0f, 1.0f);
            s.is_full_search = (u(rng_) < full_prob_);
            s.target_sims = s.is_full_search ? full_sims_ : fast_sims_;
        } else {
            s.is_full_search = true;
            s.target_sims = full_sims_;
        }
    }

    void step_finished_slots() {
        std::vector<Slot> next_slots;
        next_slots.reserve(slots_.size());

        for (auto& s : slots_) {
            if (!s.root->is_expanded || s.sims_done < s.target_sims) {
                next_slots.push_back(std::move(s));
                continue;
            }

            std::vector<int> acts;
            std::vector<float> target_probs;
            float temp = (s.env.ply < temp_plies_) ? 1.0f : eval_temp_;
            int chosen = sample_from_visits(s.root.get(), temp, rng_, acts, target_probs);

            if (s.is_full_search) {
                RecordedStep rec;
                rec.state.resize(size_t(NUM_INPUT_PLANES) * size_);
                s.env.encode_canonical_into(rec.state.data());
                rec.actions = std::move(acts);
                rec.probs = std::move(target_probs);
                rec.turn = s.env.turn;
                s.history.push_back(std::move(rec));
            }

            s.env.step_canonical(chosen);
            int st = s.env.terminal_status();
            if (st != 2) {
                int white_outcome = (s.env.turn == 1) ? st : -st;
                if (white_outcome > 0) ++white_wins_;
                else if (white_outcome < 0) ++black_wins_;
                else ++draws_;
                total_plies_ += s.env.ply;
                ++games_finished_;

                for (auto& h : s.history) {
                    float z = (h.turn == 1) ? float(white_outcome) : float(-white_outcome);
                    samples_.push_back({std::move(h.state), std::move(h.actions), std::move(h.probs), z});
                }

                if (games_started_ < num_games_) {
                    Slot ns;
                    ns.env = FastEnv::from_preset(preset_name_);
                    ns.root = std::make_unique<MCTSNode>();
                    setup_move_budget(ns);
                    next_slots.push_back(std::move(ns));
                    ++games_started_;
                }
            } else {
                if (tree_reuse_) {
                    s.root = reuse_subtree(s.root.get(), chosen);
                } else {
                    s.root = std::make_unique<MCTSNode>();
                }
                setup_move_budget(s);
                next_slots.push_back(std::move(s));
            }
        }
        slots_ = std::move(next_slots);
    }

    std::string preset_name_;
    int rows_ = 6;
    int cols_ = 6;
    int size_ = 36;
    int num_games_ = 0;
    int full_sims_ = 64;
    int fast_sims_ = 0;
    float full_prob_ = 1.0f;
    float c_puct_ = 1.5f;
    float dirichlet_alpha_ = 0.3f;
    float dirichlet_eps_ = 0.25f;
    int temp_plies_ = 8;
    float eval_temp_ = 0.05f;
    bool tree_reuse_ = true;
    std::mt19937_64 rng_;

    int games_started_ = 0;
    int games_finished_ = 0;
    int white_wins_ = 0;
    int black_wins_ = 0;
    int draws_ = 0;
    int total_plies_ = 0;

    std::vector<Slot> slots_;
    std::vector<PendingEval> pending_;
    std::vector<FinishedSample> samples_;
};

// ---------------------------------------------------------------------------
// FastArenaSession: Batched C++ Arena matches (AZ vs Random/Greedy/AB-dK/AZ)
// ---------------------------------------------------------------------------
// Plays all `num_games` in parallel using color-swapped 2-ply random openings.
class FastArenaSession {
public:
    // opponent_type: "random", "greedy", "ab", "az_b"
    FastArenaSession(
        std::string preset_name,
        int num_games,
        int opening_plies,
        int num_sims,
        float c_puct,
        std::string opponent_type,
        int ab_depth,
        int ab_noise_cp,
        uint64_t seed
    )
        : num_sims_(num_sims),
          c_puct_(c_puct),
          opp_type_(std::move(opponent_type)),
          ab_depth_(ab_depth),
          ab_noise_cp_(ab_noise_cp),
          rng_(seed) {
        const PresetSpec& spec = get_preset(preset_name);
        rows_ = spec.rows;
        cols_ = spec.cols;
        size_ = rows_ * cols_;

        int pairs = std::max(1, num_games / 2);
        games_.reserve(pairs * 2);
        for (int p = 0; p < pairs; ++p) {
            FastEnv opening = FastEnv::from_preset(preset_name);
            for (int k = 0; k < opening_plies; ++k) {
                if (opening.terminal_status() != 2) break;
                auto acts = opening.legal_canonical_actions();
                std::uniform_int_distribution<size_t> d(0, acts.size() - 1);
                opening.step_canonical(acts[d(rng_)]);
            }
            // Game 1: A = White (+1), B = Black (-1)
            ArenaGame g1;
            g1.env = opening;
            g1.a_color = 1;
            g1.root = std::make_unique<MCTSNode>();
            games_.push_back(std::move(g1));

            // Game 2: A = Black (-1), B = White (+1)
            ArenaGame g2;
            g2.env = std::move(opening);
            g2.a_color = -1;
            g2.root = std::make_unique<MCTSNode>();
            games_.push_back(std::move(g2));
        }
    }

    // Returns (states_for_A, states_for_B). When both have B=0, match is complete.
    py::tuple next_batches() {
        pending_a_.clear();
        pending_b_.clear();

        while (true) {
            bool any_alive = false;
            for (size_t gi = 0; gi < games_.size(); ++gi) {
                ArenaGame& g = games_[gi];
                if (g.done) continue;

                // First advance any non-NN opponent moves immediately in C++
                while (!g.done) {
                    int st = g.env.terminal_status();
                    if (st != 2) {
                        record_finish(g, st);
                        break;
                    }
                    bool is_a_turn = (g.env.turn == g.a_color);
                    if (is_a_turn || opp_type_ == "az_b") {
                        break;
                    }
                    int opp_act = select_classical_opponent(g.env);
                    g.env.step_canonical(opp_act);
                }
                if (g.done) continue;
                any_alive = true;

                bool is_a_turn = (g.env.turn == g.a_color);
                auto& pend = is_a_turn ? pending_a_ : pending_b_;

                if (!g.root->is_expanded) {
                    PendingEval pe;
                    pe.game_idx = gi;
                    pe.is_root = true;
                    pe.leaf_env = g.env;
                    pe.path = {g.root.get()};
                    pend.push_back(std::move(pe));
                    continue;
                }

                while (g.sims_done < num_sims_) {
                    FastEnv sim_env = g.env;
                    MCTSNode* node = g.root.get();
                    std::vector<MCTSNode*> path;
                    path.reserve(32);
                    path.push_back(node);

                    while (node->is_expanded && !node->children.empty()) {
                        auto [act, child] = select_child(node, c_puct_);
                        sim_env.step_canonical(act);
                        node = child;
                        path.push_back(node);
                    }
                    ++g.sims_done;
                    int st = sim_env.terminal_status();
                    if (st != 2) {
                        backpropagate(path, double(st));
                    } else {
                        PendingEval pe;
                        pe.game_idx = gi;
                        pe.is_root = false;
                        pe.leaf_env = std::move(sim_env);
                        pe.path = std::move(path);
                        pend.push_back(std::move(pe));
                        break;
                    }
                }
            }

            if (!pending_a_.empty() || !pending_b_.empty() || !any_alive) {
                break;
            }
            step_finished_moves();
        }

        return py::make_tuple(encode_pending(pending_a_), encode_pending(pending_b_));
    }

    void apply_batches(
        py::array_t<float, py::array::c_style | py::array::forcecast> logits_a,
        py::array_t<float, py::array::c_style | py::array::forcecast> vals_a,
        py::array_t<float, py::array::c_style | py::array::forcecast> logits_b,
        py::array_t<float, py::array::c_style | py::array::forcecast> vals_b
    ) {
        apply_one(pending_a_, logits_a.data(), vals_a.data());
        apply_one(pending_b_, logits_b.data(), vals_b.data());
        pending_a_.clear();
        pending_b_.clear();
        step_finished_moves();
    }

    py::tuple get_score() const {
        return py::make_tuple(wins_a_, draws_, wins_b_);
    }

private:
    struct ArenaGame {
        FastEnv env;
        int a_color = 1;
        std::unique_ptr<MCTSNode> root;
        int sims_done = 0;
        bool done = false;
    };

    struct PendingEval {
        size_t game_idx = 0;
        bool is_root = false;
        FastEnv leaf_env;
        std::vector<MCTSNode*> path;
    };

    int select_classical_opponent(FastEnv& env) {
        if (opp_type_ == "random") {
            auto acts = env.legal_canonical_actions();
            std::uniform_int_distribution<size_t> d(0, acts.size() - 1);
            return acts[d(rng_)];
        }
        if (opp_type_ == "greedy") {
            return greedy_select_canonical(env, rng_);
        }
        return ab_select_canonical(env, ab_depth_, ab_noise_cp_, rng_);
    }

    void record_finish(ArenaGame& g, int st_for_turn) {
        g.done = true;
        int white_out = (g.env.turn == 1) ? st_for_turn : -st_for_turn;
        int a_out = white_out * g.a_color;
        if (a_out > 0) ++wins_a_;
        else if (a_out < 0) ++wins_b_;
        else ++draws_;
    }

    py::array_t<float> encode_pending(const std::vector<PendingEval>& pend) const {
        const size_t B = pend.size();
        py::array_t<float> out({static_cast<py::ssize_t>(B),
                                static_cast<py::ssize_t>(NUM_INPUT_PLANES),
                                static_cast<py::ssize_t>(rows_),
                                static_cast<py::ssize_t>(cols_)});
        float* ptr = out.mutable_data();
        const size_t stride = size_t(NUM_INPUT_PLANES) * size_;
        for (size_t i = 0; i < B; ++i) {
            pend[i].leaf_env.encode_canonical_into(ptr + i * stride);
        }
        return out;
    }

    void apply_one(const std::vector<PendingEval>& pend, const float* logits, const float* vals) {
        const size_t act_sz = size_t(size_) * size_;
        for (size_t i = 0; i < pend.size(); ++i) {
            const PendingEval& pe = pend[i];
            MCTSNode* leaf = pe.path.back();
            FastEnv tmp = pe.leaf_env;
            auto legal = tmp.legal_canonical_actions();
            expand_node(leaf, legal, logits + i * act_sz, false, 0.3f, 0.0f, rng_);
            if (pe.is_root) {
                leaf->visit_count = 1;
                leaf->value_sum = double(vals[i]);
            } else {
                backpropagate(pe.path, double(vals[i]));
            }
        }
    }

    void step_finished_moves() {
        for (auto& g : games_) {
            if (g.done) continue;
            if (!g.root->is_expanded || g.sims_done < num_sims_) continue;
            std::vector<int> acts;
            std::vector<float> probs;
            int chosen = sample_from_visits(g.root.get(), 0.0f, rng_, acts, probs);
            g.env.step_canonical(chosen);
            g.root = std::make_unique<MCTSNode>();
            g.sims_done = 0;
            int st = g.env.terminal_status();
            if (st != 2) record_finish(g, st);
        }
    }

    int rows_ = 6;
    int cols_ = 6;
    int size_ = 36;
    int num_sims_ = 64;
    float c_puct_ = 1.5f;
    std::string opp_type_;
    int ab_depth_ = 2;
    int ab_noise_cp_ = 5;
    std::mt19937_64 rng_;

    int wins_a_ = 0;
    int draws_ = 0;
    int wins_b_ = 0;

    std::vector<ArenaGame> games_;
    std::vector<PendingEval> pending_a_;
    std::vector<PendingEval> pending_b_;
};

// ---------------------------------------------------------------------------
// FastMultiArenaSession: Batch ALL Arena opponents in ONE lockstep GPU session
// with MCTS tree reuse (~4-6x faster Arena evaluation on GPU).
// ---------------------------------------------------------------------------
class FastMultiArenaSession {
public:
    // opponents: vector of (opp_type, ab_depth, ab_noise_cp)
    FastMultiArenaSession(
        std::string preset_name,
        int num_games_per_opp,
        int opening_plies,
        int num_sims,
        float c_puct,
        std::vector<std::tuple<std::string, int, int>> opponents,
        uint64_t seed
    )
        : num_sims_(num_sims),
          c_puct_(c_puct),
          opponents_(std::move(opponents)),
          rng_(seed) {
        const PresetSpec& spec = get_preset(preset_name);
        rows_ = spec.rows;
        cols_ = spec.cols;
        size_ = rows_ * cols_;

        const size_t n_opp = opponents_.size();
        wins_a_.assign(n_opp, 0);
        draws_.assign(n_opp, 0);
        wins_b_.assign(n_opp, 0);

        int pairs = std::max(1, num_games_per_opp / 2);
        games_.reserve(n_opp * pairs * 2);

        for (size_t oi = 0; oi < n_opp; ++oi) {
            for (int p = 0; p < pairs; ++p) {
                FastEnv opening = FastEnv::from_preset(preset_name);
                for (int k = 0; k < opening_plies; ++k) {
                    if (opening.terminal_status() != 2) break;
                    auto acts = opening.legal_canonical_actions();
                    std::uniform_int_distribution<size_t> d(0, acts.size() - 1);
                    opening.step_canonical(acts[d(rng_)]);
                }
                bool is_az_b = (std::get<0>(opponents_[oi]) == "az_b");

                ArenaGame g1;
                g1.opp_idx = oi;
                g1.is_az_b = is_az_b;
                g1.env = opening;
                g1.a_color = 1;
                g1.root_a = std::make_unique<MCTSNode>();
                if (is_az_b) g1.root_b = std::make_unique<MCTSNode>();
                games_.push_back(std::move(g1));

                ArenaGame g2;
                g2.opp_idx = oi;
                g2.is_az_b = is_az_b;
                g2.env = std::move(opening);
                g2.a_color = -1;
                g2.root_a = std::make_unique<MCTSNode>();
                if (is_az_b) g2.root_b = std::make_unique<MCTSNode>();
                games_.push_back(std::move(g2));
            }
        }
    }

    py::tuple next_batches() {
        pending_a_.clear();
        pending_b_.clear();

        while (true) {
            bool any_alive = false;
            for (size_t gi = 0; gi < games_.size(); ++gi) {
                ArenaGame& g = games_[gi];
                if (g.done) continue;

                // Advance any classical opponent moves immediately in C++ (with tree reuse on root_a)
                while (!g.done) {
                    int st = g.env.terminal_status();
                    if (st != 2) {
                        record_finish(g, st);
                        break;
                    }
                    bool is_a_turn = (g.env.turn == g.a_color);
                    if (is_a_turn || g.is_az_b) break;
                    int opp_act = select_classical_opponent(g.env, g.opp_idx);
                    g.env.step_canonical(opp_act);
                    g.root_a = reuse_subtree(g.root_a.get(), opp_act);
                    g.sims_done = 0;
                }
                if (g.done) continue;
                any_alive = true;

                bool is_a_turn = (g.env.turn == g.a_color);
                MCTSNode* cur_root = is_a_turn ? g.root_a.get() : g.root_b.get();
                auto& pend = is_a_turn ? pending_a_ : pending_b_;

                if (!cur_root->is_expanded) {
                    PendingEval pe;
                    pe.game_idx = gi;
                    pe.is_root = true;
                    pe.leaf_env = g.env;
                    pe.path = {cur_root};
                    pend.push_back(std::move(pe));
                    continue;
                }

                while (g.sims_done < num_sims_) {
                    FastEnv sim_env = g.env;
                    MCTSNode* node = cur_root;
                    std::vector<MCTSNode*> path;
                    path.reserve(32);
                    path.push_back(node);

                    while (node->is_expanded && !node->children.empty()) {
                        auto [act, child] = select_child(node, c_puct_);
                        sim_env.step_canonical(act);
                        node = child;
                        path.push_back(node);
                    }
                    ++g.sims_done;
                    int st = sim_env.terminal_status();
                    if (st != 2) {
                        backpropagate(path, double(st));
                    } else {
                        PendingEval pe;
                        pe.game_idx = gi;
                        pe.is_root = false;
                        pe.leaf_env = std::move(sim_env);
                        pe.path = std::move(path);
                        pend.push_back(std::move(pe));
                        break;
                    }
                }
            }

            if (!pending_a_.empty() || !pending_b_.empty() || !any_alive) break;
            step_finished_moves();
        }

        return py::make_tuple(encode_pending(pending_a_), encode_pending(pending_b_));
    }

    void apply_batches(
        py::array_t<float, py::array::c_style | py::array::forcecast> logits_a,
        py::array_t<float, py::array::c_style | py::array::forcecast> vals_a,
        py::array_t<float, py::array::c_style | py::array::forcecast> logits_b,
        py::array_t<float, py::array::c_style | py::array::forcecast> vals_b
    ) {
        apply_one(pending_a_, logits_a.data(), vals_a.data());
        apply_one(pending_b_, logits_b.data(), vals_b.data());
        pending_a_.clear();
        pending_b_.clear();
        step_finished_moves();
    }

    py::list get_scores() const {
        py::list out;
        for (size_t i = 0; i < opponents_.size(); ++i) {
            out.append(py::make_tuple(wins_a_[i], draws_[i], wins_b_[i]));
        }
        return out;
    }

private:
    struct ArenaGame {
        size_t opp_idx = 0;
        bool is_az_b = false;
        FastEnv env;
        int a_color = 1;
        std::unique_ptr<MCTSNode> root_a;
        std::unique_ptr<MCTSNode> root_b;
        int sims_done = 0;
        bool done = false;
    };

    struct PendingEval {
        size_t game_idx = 0;
        bool is_root = false;
        FastEnv leaf_env;
        std::vector<MCTSNode*> path;
    };

    int select_classical_opponent(FastEnv& env, size_t opp_idx) {
        const auto& spec = opponents_[opp_idx];
        const std::string& t = std::get<0>(spec);
        if (t == "random") {
            auto acts = env.legal_canonical_actions();
            std::uniform_int_distribution<size_t> d(0, acts.size() - 1);
            return acts[d(rng_)];
        }
        if (t == "greedy") return greedy_select_canonical(env, rng_);
        return ab_select_canonical(env, std::get<1>(spec), std::get<2>(spec), rng_);
    }

    void record_finish(ArenaGame& g, int st_for_turn) {
        g.done = true;
        int white_out = (g.env.turn == 1) ? st_for_turn : -st_for_turn;
        int a_out = white_out * g.a_color;
        if (a_out > 0) ++wins_a_[g.opp_idx];
        else if (a_out < 0) ++wins_b_[g.opp_idx];
        else ++draws_[g.opp_idx];
    }

    py::array_t<float> encode_pending(const std::vector<PendingEval>& pend) const {
        const size_t B = pend.size();
        py::array_t<float> out({static_cast<py::ssize_t>(B),
                                static_cast<py::ssize_t>(NUM_INPUT_PLANES),
                                static_cast<py::ssize_t>(rows_),
                                static_cast<py::ssize_t>(cols_)});
        float* ptr = out.mutable_data();
        const size_t stride = size_t(NUM_INPUT_PLANES) * size_;
        for (size_t i = 0; i < B; ++i) {
            pend[i].leaf_env.encode_canonical_into(ptr + i * stride);
        }
        return out;
    }

    void apply_one(const std::vector<PendingEval>& pend, const float* logits, const float* vals) {
        const size_t act_sz = size_t(size_) * size_;
        for (size_t i = 0; i < pend.size(); ++i) {
            const PendingEval& pe = pend[i];
            MCTSNode* leaf = pe.path.back();
            FastEnv tmp = pe.leaf_env;
            auto legal = tmp.legal_canonical_actions();
            expand_node(leaf, legal, logits + i * act_sz, false, 0.3f, 0.0f, rng_);
            if (pe.is_root) {
                leaf->visit_count = 1;
                leaf->value_sum = double(vals[i]);
            } else {
                backpropagate(pe.path, double(vals[i]));
            }
        }
    }

    void step_finished_moves() {
        for (auto& g : games_) {
            if (g.done) continue;
            bool is_a_turn = (g.env.turn == g.a_color);
            MCTSNode* cur_root = is_a_turn ? g.root_a.get() : g.root_b.get();
            if (!cur_root || !cur_root->is_expanded || g.sims_done < num_sims_) continue;

            std::vector<int> acts;
            std::vector<float> probs;
            int chosen = sample_from_visits(cur_root, 0.0f, rng_, acts, probs);
            g.env.step_canonical(chosen);
            g.root_a = reuse_subtree(g.root_a.get(), chosen);
            if (g.is_az_b) g.root_b = reuse_subtree(g.root_b.get(), chosen);
            g.sims_done = 0;

            int st = g.env.terminal_status();
            if (st != 2) record_finish(g, st);
        }
    }

    int rows_ = 6;
    int cols_ = 6;
    int size_ = 36;
    int num_sims_ = 64;
    float c_puct_ = 1.5f;
    std::vector<std::tuple<std::string, int, int>> opponents_;
    std::mt19937_64 rng_;

    std::vector<int> wins_a_;
    std::vector<int> draws_;
    std::vector<int> wins_b_;

    std::vector<ArenaGame> games_;
    std::vector<PendingEval> pending_a_;
    std::vector<PendingEval> pending_b_;
};

// ---------------------------------------------------------------------------
// Fast C++ Warmstart Teacher Generator & Classical Match Runner
// ---------------------------------------------------------------------------
static py::tuple generate_warmstart_cpp(
    const std::string& preset_name,
    int num_games,
    int teacher_depth,
    int opening_plies,
    uint64_t seed
) {
    const PresetSpec& spec = get_preset(preset_name);
    const int rows = spec.rows, cols = spec.cols, sz = rows * cols;
    std::mt19937_64 rng(seed);
    std::vector<FinishedSample> samples;
    int white_wins = 0, black_wins = 0, draws = 0, total_plies = 0;

    for (int g = 0; g < num_games; ++g) {
        FastEnv env = FastEnv::from_preset(preset_name);
        std::vector<RecordedStep> hist;
        while (true) {
            int st = env.terminal_status();
            if (st != 2) {
                int w_out = (env.turn == 1) ? st : -st;
                if (w_out > 0) ++white_wins;
                else if (w_out < 0) ++black_wins;
                else ++draws;
                total_plies += env.ply;
                for (auto& h : hist) {
                    float z = (h.turn == 1) ? float(w_out) : float(-w_out);
                    samples.push_back({std::move(h.state), std::move(h.actions), std::move(h.probs), z});
                }
                break;
            }
            auto legal = env.legal_canonical_actions();
            int chosen = 0;
            if (env.ply < opening_plies) {
                std::uniform_int_distribution<size_t> d(0, legal.size() - 1);
                chosen = legal[d(rng)];
            } else {
                chosen = ab_select_canonical(env, teacher_depth, 10, rng);
                RecordedStep rec;
                rec.state.resize(size_t(NUM_INPUT_PLANES) * sz);
                env.encode_canonical_into(rec.state.data());
                rec.actions = legal;
                float eps = 0.05f;
                rec.probs.assign(legal.size(), eps / float(legal.size()));
                for (size_t i = 0; i < legal.size(); ++i) {
                    if (legal[i] == chosen) { rec.probs[i] += 1.0f - eps; break; }
                }
                rec.turn = env.turn;
                hist.push_back(std::move(rec));
            }
            env.step_canonical(chosen);
        }
    }

    const size_t N = samples.size();
    py::array_t<float> states_arr({static_cast<py::ssize_t>(N),
                                   static_cast<py::ssize_t>(NUM_INPUT_PLANES),
                                   static_cast<py::ssize_t>(rows),
                                   static_cast<py::ssize_t>(cols)});
    py::array_t<float> vals_arr({static_cast<py::ssize_t>(N)});
    py::list actions_list, probs_list;
    float* s_ptr = states_arr.mutable_data();
    float* v_ptr = vals_arr.mutable_data();
    const size_t stride = size_t(NUM_INPUT_PLANES) * sz;

    for (size_t i = 0; i < N; ++i) {
        std::memcpy(s_ptr + i * stride, samples[i].state.data(), sizeof(float) * stride);
        v_ptr[i] = samples[i].value;
        py::array_t<int32_t> a_arr(samples[i].actions.size());
        py::array_t<float> p_arr(samples[i].probs.size());
        std::memcpy(a_arr.mutable_data(), samples[i].actions.data(), sizeof(int32_t) * samples[i].actions.size());
        std::memcpy(p_arr.mutable_data(), samples[i].probs.data(), sizeof(float) * samples[i].probs.size());
        actions_list.append(std::move(a_arr));
        probs_list.append(std::move(p_arr));
    }
    py::dict stats;
    stats["games"] = num_games;
    stats["samples"] = int(N);
    stats["white_wins"] = white_wins;
    stats["black_wins"] = black_wins;
    stats["draws"] = draws;
    stats["avg_plies"] = double(total_plies) / std::max(1, num_games);
    return py::make_tuple(states_arr, actions_list, probs_list, vals_arr, stats);
}

static py::tuple play_classical_match_cpp(
    const std::string& preset_name,
    const std::string& type_a, int depth_a,
    const std::string& type_b, int depth_b,
    int num_games,
    int opening_plies,
    uint64_t seed
) {
    std::mt19937_64 rng(seed);
    auto pick = [&](FastEnv& env, const std::string& t, int d) -> int {
        if (t == "random") {
            auto acts = env.legal_canonical_actions();
            std::uniform_int_distribution<size_t> dist(0, acts.size() - 1);
            return acts[dist(rng)];
        }
        if (t == "greedy") return greedy_select_canonical(env, rng);
        return ab_select_canonical(env, d, 5, rng);
    };

    int wins_a = 0, draws = 0, wins_b = 0;
    int pairs = std::max(1, num_games / 2);
    for (int p = 0; p < pairs; ++p) {
        FastEnv opening = FastEnv::from_preset(preset_name);
        for (int k = 0; k < opening_plies; ++k) {
            if (opening.terminal_status() != 2) break;
            auto acts = opening.legal_canonical_actions();
            std::uniform_int_distribution<size_t> dist(0, acts.size() - 1);
            opening.step_canonical(acts[dist(rng)]);
        }
        for (int side = 0; side < 2; ++side) {
            FastEnv env = opening;
            int a_color = (side == 0) ? 1 : -1;
            while (true) {
                int st = env.terminal_status();
                if (st != 2) {
                    int w_out = (env.turn == 1) ? st : -st;
                    int a_out = w_out * a_color;
                    if (a_out > 0) ++wins_a;
                    else if (a_out < 0) ++wins_b;
                    else ++draws;
                    break;
                }
                bool a_turn = (env.turn == a_color);
                int act = a_turn ? pick(env, type_a, depth_a) : pick(env, type_b, depth_b);
                env.step_canonical(act);
            }
        }
    }
    return py::make_tuple(wins_a, draws, wins_b);
}

}  // namespace mini_az

PYBIND11_MODULE(_mini_az_cpp, m) {
    m.doc() = "Fast C++17 M×N Chess, Batched MCTS, and Alpha-Beta backend for Mini-AlphaZero";

    py::class_<mini_az::FastEnv>(m, "FastEnv")
        .def_static("from_preset", &mini_az::FastEnv::from_preset)
        .def_static("from_board_list", &mini_az::FastEnv::from_board_list)
        .def_readonly("rows", &mini_az::FastEnv::rows)
        .def_readonly("cols", &mini_az::FastEnv::cols)
        .def_readonly("size", &mini_az::FastEnv::size)
        .def_readonly("turn", &mini_az::FastEnv::turn)
        .def_readonly("ply", &mini_az::FastEnv::ply)
        .def("legal_canonical_actions", &mini_az::FastEnv::legal_canonical_actions)
        .def("step_canonical", &mini_az::FastEnv::step_canonical)
        .def("terminal_status", &mini_az::FastEnv::terminal_status)
        .def("encode_canonical", [](const mini_az::FastEnv& e) {
            py::array_t<float> out({mini_az::NUM_INPUT_PLANES, e.rows, e.cols});
            e.encode_canonical_into(out.mutable_data());
            return out;
        });

    py::class_<mini_az::FastSelfPlaySession>(m, "FastSelfPlaySession")
        .def(py::init<std::string, int, int, int, int, float, float, float, float, int, float, bool, uint64_t>(),
             py::arg("preset_name"),
             py::arg("num_games"),
             py::arg("num_parallel"),
             py::arg("full_sims"),
             py::arg("fast_sims") = 0,
             py::arg("full_prob") = 1.0f,
             py::arg("c_puct") = 1.5f,
             py::arg("dirichlet_alpha") = 0.3f,
             py::arg("dirichlet_eps") = 0.25f,
             py::arg("temp_plies") = 8,
             py::arg("eval_temp") = 0.05f,
             py::arg("tree_reuse") = true,
             py::arg("seed") = 42)
        .def("is_done", &mini_az::FastSelfPlaySession::is_done)
        .def("next_batch", &mini_az::FastSelfPlaySession::next_batch)
        .def("apply_batch", &mini_az::FastSelfPlaySession::apply_batch)
        .def("harvest_results", &mini_az::FastSelfPlaySession::harvest_results);

    py::class_<mini_az::FastArenaSession>(m, "FastArenaSession")
        .def(py::init<std::string, int, int, int, float, std::string, int, int, uint64_t>(),
             py::arg("preset_name"),
             py::arg("num_games"),
             py::arg("opening_plies"),
             py::arg("num_sims"),
             py::arg("c_puct"),
             py::arg("opponent_type"),
             py::arg("ab_depth") = 2,
             py::arg("ab_noise_cp") = 5,
             py::arg("seed") = 42)
        .def("next_batches", &mini_az::FastArenaSession::next_batches)
        .def("apply_batches", &mini_az::FastArenaSession::apply_batches)
        .def("get_score", &mini_az::FastArenaSession::get_score);

    py::class_<mini_az::FastMultiArenaSession>(m, "FastMultiArenaSession")
        .def(py::init<std::string, int, int, int, float, std::vector<std::tuple<std::string, int, int>>, uint64_t>(),
             py::arg("preset_name"),
             py::arg("num_games_per_opp"),
             py::arg("opening_plies"),
             py::arg("num_sims"),
             py::arg("c_puct"),
             py::arg("opponents"),
             py::arg("seed") = 42)
        .def("next_batches", &mini_az::FastMultiArenaSession::next_batches)
        .def("apply_batches", &mini_az::FastMultiArenaSession::apply_batches)
        .def("get_scores", &mini_az::FastMultiArenaSession::get_scores);

    m.def("generate_warmstart_cpp", &mini_az::generate_warmstart_cpp);
    m.def("play_classical_match_cpp", &mini_az::play_classical_match_cpp);
}
