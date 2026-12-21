//! HMMER3-style 16-bit Viterbi filter for RNA Stage 2 (`p7_ViterbiFilter_longtarget`).
//!
//! Operates on padded windows around Stage 1 SSV hits using signed 16-bit
//! saturating arithmetic (1/500 bit units, base 12000, -infinity = -32768) in
//! a linear `@Vector(8, i16)` layout with lazy-F D->D propagation.
//!
//! Running `--nobias` at a loose P-value cutoff (default `0.01`, >3x looser
//! than `nhmmer`'s `--F2 0.003`) keeps a strict superset of `nhmmer`'s Stage 2
//! hits while dramatically reducing candidate sequences extracted from large
//! genomic RNA databases such as `nt_rna`.

const std = @import("std");
const alphabet = @import("alphabet.zig");
const hmm_mod = @import("hmm.zig");
const Hmm = hmm_mod.Hmm;
const msv = @import("msv.zig");

pub const lanes = 8;
const V = @Vector(lanes, i16);
const scale_w: f32 = @floatCast(500.0 / std.math.ln2);
const base_w: i16 = 12000;
const neg_inf: i16 = -32768;

/// diag lane 0 takes the last lane of the previous block, lanes 1.. take
/// lanes 0..6 of the current block.
const shift_mask = blk: {
    var m: [lanes]i32 = undefined;
    m[0] = lanes - 1;
    for (1..lanes) |i| m[i] = ~@as(i32, @intCast(i - 1));
    break :blk m;
};

fn hillisShiftMask(comptime shift: usize) [lanes]i32 {
    var m: [lanes]i32 = undefined;
    for (0..lanes) |i| {
        m[i] = if (i < shift) 0 else ~@as(i32, @intCast(i - shift));
    }
    return m;
}
const s1_mask = hillisShiftMask(1);
const s2_mask = hillisShiftMask(2);
const s4_mask = hillisShiftMask(4);

/// Easel RNA degeneracy sets (codes 5..15) over canonical residues ACGU (0..3).
const rna_degeneracies = [_]struct { code: u8, members: []const u8 }{
    .{ .code = 5, .members = &.{ 0, 2 } }, // R = A|G
    .{ .code = 6, .members = &.{ 1, 3 } }, // Y = C|U
    .{ .code = 7, .members = &.{ 0, 1 } }, // M = A|C
    .{ .code = 8, .members = &.{ 2, 3 } }, // K = G|U
    .{ .code = 9, .members = &.{ 1, 2 } }, // S = C|G
    .{ .code = 10, .members = &.{ 0, 3 } }, // W = A|U
    .{ .code = 11, .members = &.{ 0, 1, 3 } }, // H = A|C|U
    .{ .code = 12, .members = &.{ 1, 2, 3 } }, // B = C|G|U
    .{ .code = 13, .members = &.{ 0, 1, 2 } }, // V = A|C|G
    .{ .code = 14, .members = &.{ 0, 2, 3 } }, // D = A|G|U
    .{ .code = 15, .members = &.{ 0, 1, 2, 3 } }, // N = A|C|G|U
};

inline fn loadV(p: [*]const i16) V {
    return @as(*align(1) const V, @ptrCast(p)).*;
}

inline fn storeV(p: [*]i16, v: V) void {
    @as(*align(1) V, @ptrCast(p)).* = v;
}

/// Signed 16-bit saturating addition that treats `neg_inf` (-32768) as an
/// absorbing element on both sides. Raw `a +| b` violates absorption when the
/// other operand is positive (e.g. `30000 +| (-32768) = -2768`).
pub inline fn addInf(a: i16, b: i16) i16 {
    if (a == neg_inf or b == neg_inf) return neg_inf;
    const s: i32 = @as(i32, a) + @as(i32, b);
    if (s >= 32767) return 32767;
    if (s <= neg_inf) return neg_inf;
    return @intCast(s);
}

inline fn addDdV(comptime safe: bool, a: V, b: V) V {
    if (!safe) return a +| b;
    const neg_v: V = @splat(neg_inf);
    return @select(i16, b == neg_v, neg_v, a +| b);
}

fn wordify(sc: f32) i16 {
    if (std.math.isNan(sc)) return neg_inf;
    if (std.math.isInf(sc)) return if (sc > 0) 32767 else neg_inf;
    const v = @round(scale_w * sc);
    if (v >= 32767.0) return 32767;
    if (v <= -32768.0) return neg_inf;
    return @intFromFloat(v);
}

fn gumbelInvSurv(p: f64, mu: f64, lambda: f64) f64 {
    return mu - @log(-std.math.log1p(-p)) / lambda;
}

fn expect(row: []const f32, members: []const u8, bg: []const f32) f32 {
    var num: f32 = 0;
    var den: f32 = 0;
    for (members) |y| {
        num += row[y] * bg[y];
        den += bg[y];
    }
    return num / den;
}

pub const VitProfile = struct {
    m: usize,
    mp: usize,
    n_codes: usize,
    max_length: usize,
    vit_mu: f32,
    vit_lambda: f32,
    /// `n_codes * mp` match emission scores (1/500 bit units), padded with `neg_inf`.
    rsc: []i16,
    /// Linear transition arrays of length `mp`, padded with `neg_inf`.
    tbm: []i16,
    tmm: []i16,
    tim: []i16,
    tdm: []i16,
    tmi: []i16,
    tii: []i16,
    /// `tmd_shifted[k]` = log(M_{k-1} -> D_k) for 0-based `k >= 1`.
    tmd_shifted: []i16,
    /// `tdd_shifted[k]` = log(D_{k-1} -> D_k) for 0-based `k >= 2` (kept for test oracle).
    tdd_shifted: []i16,
    /// Precomputed 8-lane Hillis-Steele prefix-sum D->D costs (length `mp`).
    tdd_carry: []i16,
    tdd_s1: []i16,
    tdd_s2: []i16,
    tdd_s4: []i16,
    has_forbidden_dd: bool,

    pub fn init(gpa: std.mem.Allocator, hmm: *const Hmm) !VitProfile {
        if (hmm.alphabet_kind != .rna) return error.UnsupportedAlphabet;
        const vit_mu = hmm.vit_mu orelse return error.MissingViterbiStats;
        if (hmm.trans.len != hmm.m + 1) return error.MissingViterbiStats;

        const m = hmm.m;
        const mp = std.mem.alignForward(usize, m, lanes);
        const k_len = hmm.k;
        const n_codes = hmm.alphabet_kind.symbols().len;

        const msc = try gpa.alloc(f32, m * n_codes);
        defer gpa.free(msc);
        for (0..m) |k| {
            const row = msc[k * n_codes ..][0..n_codes];
            @memset(row, -std.math.inf(f32));
            for (0..k_len) |x| {
                row[x] = @log(hmm.mat[k * k_len + x] / hmm.bg[x]);
            }
            for (rna_degeneracies) |d| row[d.code] = expect(row, d.members, hmm.bg[0..k_len]);
        }

        const rsc = try gpa.alloc(i16, n_codes * mp);
        errdefer gpa.free(rsc);
        @memset(rsc, neg_inf);
        for (0..n_codes) |x| {
            for (0..m) |k| rsc[x * mp + k] = wordify(msc[k * n_codes + x]);
        }

        const tbm = try gpa.alloc(i16, mp);
        errdefer gpa.free(tbm);
        const tmm = try gpa.alloc(i16, mp);
        errdefer gpa.free(tmm);
        const tim = try gpa.alloc(i16, mp);
        errdefer gpa.free(tim);
        const tdm = try gpa.alloc(i16, mp);
        errdefer gpa.free(tdm);
        const tmi = try gpa.alloc(i16, mp);
        errdefer gpa.free(tmi);
        const tii = try gpa.alloc(i16, mp);
        errdefer gpa.free(tii);
        const tmd_shifted = try gpa.alloc(i16, mp);
        errdefer gpa.free(tmd_shifted);
        const tdd_shifted = try gpa.alloc(i16, mp);
        errdefer gpa.free(tdd_shifted);
        const tdd_carry = try gpa.alloc(i16, mp);
        errdefer gpa.free(tdd_carry);
        const tdd_s1 = try gpa.alloc(i16, mp);
        errdefer gpa.free(tdd_s1);
        const tdd_s2 = try gpa.alloc(i16, mp);
        errdefer gpa.free(tdd_s2);
        const tdd_s4 = try gpa.alloc(i16, mp);
        errdefer gpa.free(tdd_s4);

        @memset(tbm, neg_inf);
        @memset(tmm, neg_inf);
        @memset(tim, neg_inf);
        @memset(tdm, neg_inf);
        @memset(tmi, neg_inf);
        @memset(tii, neg_inf);
        @memset(tmd_shifted, neg_inf);
        @memset(tdd_shifted, neg_inf);
        @memset(tdd_carry, neg_inf);
        @memset(tdd_s1, neg_inf);
        @memset(tdd_s2, neg_inf);
        @memset(tdd_s4, neg_inf);

        // p7_hmm_CalculateOccupancy
        const occ = try gpa.alloc(f64, m + 1);
        defer gpa.free(occ);
        occ[0] = 0;
        occ[1] = @as(f64, hmm.trans[0][hmm_mod.trans_mm]) + @as(f64, hmm.trans[0][hmm_mod.trans_mi]);
        for (2..m + 1) |k| {
            const p = hmm.trans[k - 1];
            occ[k] = occ[k - 1] * (@as(f64, p[hmm_mod.trans_mm]) + @as(f64, p[hmm_mod.trans_mi])) +
                (1.0 - occ[k - 1]) * @as(f64, p[hmm_mod.trans_dm]);
        }
        var z_sum: f64 = 0;
        for (1..m + 1) |k| z_sum += occ[k] * @as(f64, @floatFromInt(m - k + 1));

        for (0..m) |k| {
            tbm[k] = @min(@as(i16, 0), wordify(@floatCast(@log(occ[k + 1] / z_sum))));
            if (k > 0) {
                tmm[k] = @min(@as(i16, 0), wordify(@log(hmm.trans[k][hmm_mod.trans_mm])));
                tim[k] = @min(@as(i16, 0), wordify(@log(hmm.trans[k][hmm_mod.trans_im])));
                tmd_shifted[k] = @min(@as(i16, 0), wordify(@log(hmm.trans[k][hmm_mod.trans_md])));
            }
            if (k >= 2) {
                // D_1 is wing-retracted so only k >= 2 (1-based D_2 -> M_3, D_2 -> D_3) are active.
                tdm[k] = @min(@as(i16, 0), wordify(@log(hmm.trans[k][hmm_mod.trans_dm])));
                tdd_shifted[k] = @min(@as(i16, 0), wordify(@log(hmm.trans[k][hmm_mod.trans_dd])));
            }
            if (k + 1 < m) {
                tmi[k] = @min(@as(i16, 0), wordify(@log(hmm.trans[k + 1][hmm_mod.trans_mi])));
                tii[k] = @min(@as(i16, -1), wordify(@log(hmm.trans[k + 1][hmm_mod.trans_ii])));
            }
        }

        // Precompute 8-lane Hillis-Steele prefix-sum D->D costs per block.
        var b: usize = 0;
        while (b < mp) : (b += lanes) {
            for (0..lanes) |r| {
                const k = b + r;
                tdd_carry[k] = if (r == 0) tdd_shifted[k] else addInf(tdd_carry[k - 1], tdd_shifted[k]);
                tdd_s1[k] = if (r >= 1) tdd_shifted[k] else neg_inf;
                tdd_s2[k] = if (r >= 2) addInf(tdd_shifted[k - 1], tdd_shifted[k]) else neg_inf;
                tdd_s4[k] = if (r >= 4) addInf(tdd_s2[k - 2], tdd_s2[k]) else neg_inf;
            }
        }

        var has_forbidden_dd = false;
        if (m > 2) {
            for (2..m) |k| {
                if (tdd_shifted[k] == neg_inf) {
                    has_forbidden_dd = true;
                    break;
                }
            }
        }

        const max_length = if (hmm.max_length > 0) hmm.max_length else 2 * m;
        return .{
            .m = m,
            .mp = mp,
            .n_codes = n_codes,
            .max_length = max_length,
            .vit_mu = vit_mu,
            .vit_lambda = hmm.vit_lambda,
            .rsc = rsc,
            .tbm = tbm,
            .tmm = tmm,
            .tim = tim,
            .tdm = tdm,
            .tmi = tmi,
            .tii = tii,
            .tmd_shifted = tmd_shifted,
            .tdd_shifted = tdd_shifted,
            .tdd_carry = tdd_carry,
            .tdd_s1 = tdd_s1,
            .tdd_s2 = tdd_s2,
            .tdd_s4 = tdd_s4,
            .has_forbidden_dd = has_forbidden_dd,
        };
    }

    pub fn deinit(self: *VitProfile, gpa: std.mem.Allocator) void {
        gpa.free(self.rsc);
        gpa.free(self.tbm);
        gpa.free(self.tmm);
        gpa.free(self.tim);
        gpa.free(self.tdm);
        gpa.free(self.tmi);
        gpa.free(self.tii);
        gpa.free(self.tmd_shifted);
        gpa.free(self.tdd_shifted);
        gpa.free(self.tdd_carry);
        gpa.free(self.tdd_s1);
        gpa.free(self.tdd_s2);
        gpa.free(self.tdd_s4);
    }

    /// Number of `i16` elements required in `scratch` for `passWindow`.
    pub fn scratchShorts(self: *const VitProfile) usize {
        return 6 * self.mp;
    }

    /// Number of `i16` elements required in `scratch` for `evalWindowsBatch`.
    pub fn batchScratchShorts(self: *const VitProfile) usize {
        return vit_slots * self.scratchShorts();
    }

    pub fn thresholdForLen(self: *const VitProfile, w_len: usize, vit_p: f64) i16 {
        const loc_len = @min(w_len, self.max_length);
        const l: f32 = @floatFromInt(loc_len);
        const p1 = l / (l + 1.0);
        const nullsc = l * @log(p1) + @log(1.0 - p1);
        const xw_e_move = wordify(@floatCast(-std.math.ln2));
        const xw_move = wordify(@log(3.0 / (l + 3.0)));
        const inv_p: f64 = gumbelInvSurv(vit_p, self.vit_mu, self.vit_lambda);
        const sc_f: f64 = @ceil(((@as(f64, nullsc) + std.math.ln2 * inv_p + 3.0) * @as(f64, scale_w)) -
            @as(f64, @floatFromInt(xw_e_move)) - @as(f64, @floatFromInt(xw_move)) + @as(f64, @floatFromInt(base_w)));
        if (sc_f >= 32767.0) return 32767;
        if (sc_f <= -32768.0) return neg_inf;
        return @intFromFloat(sc_f);
    }

    fn passWindowImpl(
        self: *const VitProfile,
        seq: []const u8,
        rev: bool,
        win_start: usize,
        win_end: usize,
        vit_p: f64,
        scratch: []i16,
        comptime scalar_dd: bool,
        comptime safe_dd: bool,
    ) bool {
        const w_len = win_end - win_start;
        if (w_len == 0) return false;
        const mp = self.mp;
        const loc_len = @min(w_len, self.max_length);
        const l: f32 = @floatFromInt(loc_len);
        const xw_e_loop = wordify(@floatCast(-std.math.ln2));
        const xw_move = wordify(@log(3.0 / (l + 3.0)));
        const sc_thresh = self.thresholdForLen(w_len, vit_p);

        var m_prev = scratch[0..mp];
        var m_cur = scratch[mp .. 2 * mp];
        var i_prev = scratch[2 * mp .. 3 * mp];
        var i_cur = scratch[3 * mp .. 4 * mp];
        var d_prev = scratch[4 * mp .. 5 * mp];
        var d_cur = scratch[5 * mp .. 6 * mp];

        @memset(m_prev, neg_inf);
        @memset(i_prev, neg_inf);
        @memset(d_prev, neg_inf);

        const xN: i16 = base_w;
        var xJ: i16 = neg_inf;
        var xB: i16 = xN +| xw_move;
        const neg_v: V = @splat(neg_inf);
        const seq_len = seq.len;

        var pos = win_start;
        while (pos < win_end) : (pos += 1) {
            const x: u8 = if (rev)
                alphabet.rna_complement[seq[seq_len - 1 - pos]]
            else
                seq[pos];
            const rsc_row = self.rsc[@as(usize, x) * mp ..][0..mp];
            const xbv: V = @splat(xB);
            var xev: V = neg_v;
            var m_carry: V = neg_v;
            var i_carry: V = neg_v;
            var d_carry: V = neg_v;
            var md_carry: V = neg_v;
            var d_block_carry: i16 = neg_inf;

            var k: usize = 0;
            while (k < mp) : (k += lanes) {
                const mpv = loadV(m_prev[k..].ptr);
                const ipv = loadV(i_prev[k..].ptr);
                const dpv = loadV(d_prev[k..].ptr);

                const m_diag = @shuffle(i16, m_carry, mpv, shift_mask);
                const i_diag = @shuffle(i16, i_carry, ipv, shift_mask);
                const d_diag = @shuffle(i16, d_carry, dpv, shift_mask);
                m_carry = mpv;
                i_carry = ipv;
                d_carry = dpv;

                var sv = xbv +| loadV(self.tbm[k..].ptr);
                sv = @max(sv, m_diag +| loadV(self.tmm[k..].ptr));
                sv = @max(sv, i_diag +| loadV(self.tim[k..].ptr));
                sv = @max(sv, d_diag +| loadV(self.tdm[k..].ptr));
                sv = sv +| loadV(rsc_row[k..].ptr);
                xev = @max(xev, sv);
                storeV(m_cur[k..].ptr, sv);

                const iv = @max(mpv +| loadV(self.tmi[k..].ptr), ipv +| loadV(self.tii[k..].ptr));
                storeV(i_cur[k..].ptr, iv);

                // M_{k-1} -> D_k (shifted one position forward).
                const md_prev_block = @shuffle(i16, md_carry, sv, shift_mask);
                md_carry = sv;
                var dv = md_prev_block +| loadV(self.tmd_shifted[k..].ptr);
                if (!scalar_dd) {
                    // Fused 8-lane Hillis-Steele prefix-max D->D propagation.
                    dv = @max(dv, addDdV(safe_dd, @as(V, @splat(d_block_carry)), loadV(self.tdd_carry[k..].ptr)));
                    dv = @max(dv, addDdV(safe_dd, @shuffle(i16, neg_v, dv, s1_mask), loadV(self.tdd_s1[k..].ptr)));
                    dv = @max(dv, addDdV(safe_dd, @shuffle(i16, neg_v, dv, s2_mask), loadV(self.tdd_s2[k..].ptr)));
                    dv = @max(dv, addDdV(safe_dd, @shuffle(i16, neg_v, dv, s4_mask), loadV(self.tdd_s4[k..].ptr)));
                    d_block_carry = dv[lanes - 1];
                }
                storeV(d_cur[k..].ptr, dv);
            }

            const xE = @reduce(.Max, xev);
            if (xE >= sc_thresh) return true;

            xJ = @max(xJ, xE +| xw_e_loop);
            xB = @max(xJ +| xw_move, xN +| xw_move);

            if (scalar_dd and self.m > 2) {
                for (2..self.m) |kk| {
                    d_cur[kk] = @max(d_cur[kk], addInf(d_cur[kk - 1], self.tdd_shifted[kk]));
                }
            }

            const tm = m_prev;
            m_prev = m_cur;
            m_cur = tm;
            const ti = i_prev;
            i_prev = i_cur;
            i_cur = ti;
            const td = d_prev;
            d_prev = d_cur;
            d_cur = td;
        }
        return false;
    }

    pub fn passWindow(
        self: *const VitProfile,
        seq: []const u8,
        rev: bool,
        win_start: usize,
        win_end: usize,
        vit_p: f64,
        scratch: []i16,
    ) bool {
        if (self.has_forbidden_dd) {
            return self.passWindowImpl(seq, rev, win_start, win_end, vit_p, scratch, false, true);
        }
        return self.passWindowImpl(seq, rev, win_start, win_end, vit_p, scratch, false, false);
    }

    inline fn initSlot(self: *const VitProfile, sl: *VitSlot, win: VitWindow, vit_p: f64) void {
        const w_len = win.end - win.start;
        const loc_len = @min(w_len, self.max_length);
        const l: f32 = @floatFromInt(loc_len);
        const xw_e_loop = wordify(@floatCast(-std.math.ln2));
        const xw_move = wordify(@log(3.0 / (l + 3.0)));
        @memset(sl.m_prev, neg_inf);
        @memset(sl.i_prev, neg_inf);
        @memset(sl.d_prev, neg_inf);
        sl.seq = win.seq;
        sl.rev = win.rev;
        sl.pos = win.start;
        sl.win_end = win.end;
        sl.xJ = neg_inf;
        sl.xB = base_w +| xw_move;
        sl.xw_e_loop = xw_e_loop;
        sl.xw_move = xw_move;
        sl.sc_thresh = self.thresholdForLen(w_len, vit_p);
        sl.tag = win.tag;
        sl.hit = false;
    }

    inline fn stepSlot(self: *const VitProfile, sl: *VitSlot, comptime safe_dd: bool) void {
        const mp = self.mp;
        const seq_len = sl.seq.len;
        const pos = sl.pos;
        const x: u8 = if (sl.rev)
            alphabet.rna_complement[sl.seq[seq_len - 1 - pos]]
        else
            sl.seq[pos];
        const rsc_row = self.rsc[@as(usize, x) * mp ..][0..mp];
        const xbv: V = @splat(sl.xB);
        const neg_v: V = @splat(neg_inf);
        var xev: V = neg_v;
        var m_carry: V = neg_v;
        var i_carry: V = neg_v;
        var d_carry: V = neg_v;
        var md_carry: V = neg_v;
        var d_block_carry: i16 = neg_inf;

        var k: usize = 0;
        while (k < mp) : (k += lanes) {
            const mpv = loadV(sl.m_prev[k..].ptr);
            const ipv = loadV(sl.i_prev[k..].ptr);
            const dpv = loadV(sl.d_prev[k..].ptr);

            const m_diag = @shuffle(i16, m_carry, mpv, shift_mask);
            const i_diag = @shuffle(i16, i_carry, ipv, shift_mask);
            const d_diag = @shuffle(i16, d_carry, dpv, shift_mask);
            m_carry = mpv;
            i_carry = ipv;
            d_carry = dpv;

            var sv = xbv +| loadV(self.tbm[k..].ptr);
            sv = @max(sv, m_diag +| loadV(self.tmm[k..].ptr));
            sv = @max(sv, i_diag +| loadV(self.tim[k..].ptr));
            sv = @max(sv, d_diag +| loadV(self.tdm[k..].ptr));
            sv = sv +| loadV(rsc_row[k..].ptr);
            xev = @max(xev, sv);
            storeV(sl.m_cur[k..].ptr, sv);

            const iv = @max(mpv +| loadV(self.tmi[k..].ptr), ipv +| loadV(self.tii[k..].ptr));
            storeV(sl.i_cur[k..].ptr, iv);

            const md_prev_block = @shuffle(i16, md_carry, sv, shift_mask);
            md_carry = sv;
            var dv = md_prev_block +| loadV(self.tmd_shifted[k..].ptr);
            dv = @max(dv, addDdV(safe_dd, @as(V, @splat(d_block_carry)), loadV(self.tdd_carry[k..].ptr)));
            dv = @max(dv, addDdV(safe_dd, @shuffle(i16, neg_v, dv, s1_mask), loadV(self.tdd_s1[k..].ptr)));
            dv = @max(dv, addDdV(safe_dd, @shuffle(i16, neg_v, dv, s2_mask), loadV(self.tdd_s2[k..].ptr)));
            dv = @max(dv, addDdV(safe_dd, @shuffle(i16, neg_v, dv, s4_mask), loadV(self.tdd_s4[k..].ptr)));
            d_block_carry = dv[lanes - 1];
            storeV(sl.d_cur[k..].ptr, dv);
        }

        const xE = @reduce(.Max, xev);
        if (xE >= sl.sc_thresh) {
            sl.hit = true;
            sl.pos = sl.win_end;
            return;
        }
        sl.xJ = @max(sl.xJ, xE +| sl.xw_e_loop);
        sl.xB = @max(sl.xJ +| sl.xw_move, base_w +| sl.xw_move);

        const tm = sl.m_prev;
        sl.m_prev = sl.m_cur;
        sl.m_cur = tm;
        const ti = sl.i_prev;
        sl.i_prev = sl.i_cur;
        sl.i_cur = ti;
        const td = sl.d_prev;
        sl.d_prev = sl.d_cur;
        sl.d_cur = td;
        sl.pos = pos + 1;
    }

    /// Evaluate a batch of Viterbi windows with `vit_slots` (4) interleaved
    /// slots to hide memory/dependency latency. Sets `hits[win.tag] = true` on
    /// passing windows and skips windows whose `tag` is already marked true.
    pub fn evalWindowsBatch(
        self: *const VitProfile,
        windows: []const VitWindow,
        vit_p: f64,
        batch_scratch: []i16,
        hits: []bool,
    ) void {
        if (windows.len == 0) return;
        if (self.has_forbidden_dd) {
            self.evalWindowsBatchImpl(windows, vit_p, batch_scratch, hits, true);
        } else {
            self.evalWindowsBatchImpl(windows, vit_p, batch_scratch, hits, false);
        }
    }

    fn evalWindowsBatchImpl(
        self: *const VitProfile,
        windows: []const VitWindow,
        vit_p: f64,
        batch_scratch: []i16,
        hits: []bool,
        comptime safe_dd: bool,
    ) void {
        const mp = self.mp;
        const stride = self.scratchShorts();
        var slots: [vit_slots]VitSlot = undefined;
        for (&slots, 0..) |*sl, i| {
            const s = batch_scratch[i * stride ..][0..stride];
            sl.* = .{
                .seq = &.{},
                .rev = false,
                .pos = 0,
                .win_end = 0,
                .m_prev = s[0..mp],
                .m_cur = s[mp .. 2 * mp],
                .i_prev = s[2 * mp .. 3 * mp],
                .i_cur = s[3 * mp .. 4 * mp],
                .d_prev = s[4 * mp .. 5 * mp],
                .d_cur = s[5 * mp .. 6 * mp],
                .xJ = neg_inf,
                .xB = neg_inf,
                .xw_e_loop = 0,
                .xw_move = 0,
                .sc_thresh = 0,
                .tag = 0,
                .hit = false,
            };
        }
        var active: [vit_slots]bool = @splat(false);
        var next_idx: usize = 0;
        var live: usize = 0;
        for (&slots, &active) |*sl, *a| {
            while (next_idx < windows.len) {
                const win = windows[next_idx];
                next_idx += 1;
                if (hits[win.tag] or win.start >= win.end) continue;
                self.initSlot(sl, win, vit_p);
                a.* = true;
                live += 1;
                break;
            }
        }
        while (live > 0) {
            inline for (0..vit_slots) |si| {
                if (active[si]) {
                    const sl = &slots[si];
                    if (hits[sl.tag]) {
                        sl.pos = sl.win_end;
                    } else {
                        self.stepSlot(sl, safe_dd);
                        if (sl.hit) hits[sl.tag] = true;
                    }
                    if (sl.pos >= sl.win_end) {
                        var refilled = false;
                        while (next_idx < windows.len) {
                            const win = windows[next_idx];
                            next_idx += 1;
                            if (hits[win.tag] or win.start >= win.end) continue;
                            self.initSlot(sl, win, vit_p);
                            refilled = true;
                            break;
                        }
                        if (!refilled) {
                            active[si] = false;
                            live -= 1;
                        }
                    }
                }
            }
        }
    }
};

pub const vit_slots = 4;

pub const VitWindow = struct {
    seq: []const u8,
    start: u32,
    end: u32,
    tag: u32,
    rev: bool,
};

const VitSlot = struct {
    seq: []const u8,
    rev: bool,
    pos: usize,
    win_end: usize,
    m_prev: []i16,
    m_cur: []i16,
    i_prev: []i16,
    i_cur: []i16,
    d_prev: []i16,
    d_cur: []i16,
    xJ: i16,
    xB: i16,
    xw_e_loop: i16,
    xw_move: i16,
    sc_thresh: i16,
    tag: u32,
    hit: bool,
};

const ssv_shift_mask = blk: {
    var sm: [msv.lanes]i32 = undefined;
    sm[0] = msv.lanes - 1;
    for (1..msv.lanes) |i| sm[i] = ~@as(i32, @intCast(i - 1));
    break :blk sm;
};

/// True when a Stage-1 hit at `start_hint` covers the entire target `[0, seq_len)`
/// so Stage 2 can skip SSV re-scanning and run Viterbi directly on `[0, seq_len)`.
pub fn isSingleWindow(p: *const msv.Profile, seq_len: usize, start_hint: usize) bool {
    const pad_left = p.max_length;
    const pad_right = @max(p.m, p.max_length / 2);
    return seq_len <= @min(pad_left, pad_right) + 1 or
        (start_hint <= pad_left and start_hint + pad_right + 1 >= seq_len);
}

/// Re-scan a Stage-1-hitting strand deterministically starting from
/// `start_hint - (M - 1)`, merge asymmetrically padded SSV hit windows
/// (`[-pad_left, +pad_right]` around the diagonal-end hit position), and run
/// the 16-bit Viterbi filter on each merged window. Skips SSV re-scanning
/// whenever a single hit already covers `[0, seq.len)`.
pub fn passSsvWindows(
    p: *const msv.Profile,
    vp: *const VitProfile,
    seq: []const u8,
    rev: bool,
    ssv_thresh: u8,
    vit_p: f64,
    ssv_scratch: []u8,
    vit_scratch: []i16,
    start_hint: usize,
) bool {
    const seq_len = seq.len;
    if (seq_len == 0) return false;
    const pad_left = p.max_length;
    const pad_right = @max(p.m, p.max_length / 2);
    // Short-sequence fast path: identical window [0, seq_len) on both CPU
    // (start_hint = first_hit) and GPU (start_hint = 0).
    if (seq_len <= @min(pad_left, pad_right) + 1 or
        (start_hint > 0 and start_hint <= pad_left and start_hint + pad_right + 1 >= seq_len))
    {
        return vp.passWindow(seq, rev, 0, seq_len, vit_p, vit_scratch);
    }

    const mp = p.mp;
    const overlap = if (p.m > 1) p.m - 1 else 0;
    const scan_from = start_hint -| overlap;

    var prev = ssv_scratch[0..mp];
    var cur = ssv_scratch[mp .. 2 * mp];
    @memset(prev, 0);

    const xb = p.ssvXb();
    const xbv: @Vector(msv.lanes, u8) = @splat(xb);
    const biasv: @Vector(msv.lanes, u8) = @splat(p.bias);

    var has_win = false;
    var win_start: usize = 0;
    var win_end: usize = 0;

    var pos = scan_from;
    while (pos < seq_len) : (pos += 1) {
        const x: u8 = if (rev)
            alphabet.rna_complement[seq[seq_len - 1 - pos]]
        else
            seq[pos];
        const cost = p.costs[@as(usize, x) * mp ..][0..mp];
        var xev: @Vector(msv.lanes, u8) = @splat(0);
        var carry: @Vector(msv.lanes, u8) = @splat(0);
        var k: usize = 0;
        while (k < mp) : (k += msv.lanes) {
            const pv = @as(*align(1) const @Vector(msv.lanes, u8), @ptrCast(prev[k..].ptr)).*;
            const diag = @shuffle(u8, carry, pv, ssv_shift_mask);
            carry = pv;
            const cv = @as(*align(1) const @Vector(msv.lanes, u8), @ptrCast(cost[k..].ptr)).*;
            const sv = (@max(diag, xbv) +| biasv) -| cv;
            xev = @max(xev, sv);
            @as(*align(1) @Vector(msv.lanes, u8), @ptrCast(cur[k..].ptr)).* = sv;
        }
        const xe = @reduce(.Max, xev);
        if (xe >= ssv_thresh) {
            const hs = pos -| pad_left;
            const he = @min(seq_len, pos + pad_right + 1);
            if (has_win and hs <= win_end) {
                win_end = @max(win_end, he);
            } else if (has_win) {
                if (vp.passWindow(seq, rev, win_start, win_end, vit_p, vit_scratch)) return true;
                win_start = hs;
                win_end = he;
            } else {
                has_win = true;
                win_start = hs;
                win_end = he;
            }
        } else if (has_win and pos >= win_end) {
            if (vp.passWindow(seq, rev, win_start, win_end, vit_p, vit_scratch)) return true;
            has_win = false;
        }
        const t = prev;
        prev = cur;
        cur = t;
    }
    if (has_win) {
        return vp.passWindow(seq, rev, win_start, win_end, vit_p, vit_scratch);
    }
    return false;
}

/// Collect merged asymmetrically padded SSV hit windows for a Stage-1-hitting
/// strand into `out`, starting from `start_hint - (M - 1)`. Produces the exact
/// same window sequence that `passSsvWindows` evaluates.
pub fn collectSsvWindows(
    gpa: std.mem.Allocator,
    p: *const msv.Profile,
    seq: []const u8,
    rev: bool,
    tag: u32,
    ssv_thresh: u8,
    ssv_scratch: []u8,
    start_hint: usize,
    out: *std.ArrayList(VitWindow),
) !void {
    const seq_len = seq.len;
    if (seq_len == 0) return;
    const pad_left = p.max_length;
    const pad_right = @max(p.m, p.max_length / 2);
    if (seq_len <= @min(pad_left, pad_right) + 1 or
        (start_hint <= pad_left and start_hint + pad_right + 1 >= seq_len))
    {
        try out.append(gpa, .{ .seq = seq, .start = 0, .end = @intCast(seq_len), .tag = tag, .rev = rev });
        return;
    }

    const mp = p.mp;
    const overlap = if (p.m > 1) p.m - 1 else 0;
    const scan_from = start_hint -| overlap;

    var prev = ssv_scratch[0..mp];
    var cur = ssv_scratch[mp .. 2 * mp];
    @memset(prev, 0);

    const xb = p.ssvXb();
    const xbv: @Vector(msv.lanes, u8) = @splat(xb);
    const biasv: @Vector(msv.lanes, u8) = @splat(p.bias);

    var has_win = false;
    var win_start: usize = 0;
    var win_end: usize = 0;

    var pos = scan_from;
    while (pos < seq_len) : (pos += 1) {
        const x: u8 = if (rev)
            alphabet.rna_complement[seq[seq_len - 1 - pos]]
        else
            seq[pos];
        const cost = p.costs[@as(usize, x) * mp ..][0..mp];
        var xev: @Vector(msv.lanes, u8) = @splat(0);
        var carry: @Vector(msv.lanes, u8) = @splat(0);
        var k: usize = 0;
        while (k < mp) : (k += msv.lanes) {
            const pv = @as(*align(1) const @Vector(msv.lanes, u8), @ptrCast(prev[k..].ptr)).*;
            const diag = @shuffle(u8, carry, pv, ssv_shift_mask);
            carry = pv;
            const cv = @as(*align(1) const @Vector(msv.lanes, u8), @ptrCast(cost[k..].ptr)).*;
            const sv = (@max(diag, xbv) +| biasv) -| cv;
            xev = @max(xev, sv);
            @as(*align(1) @Vector(msv.lanes, u8), @ptrCast(cur[k..].ptr)).* = sv;
        }
        const xe = @reduce(.Max, xev);
        if (xe >= ssv_thresh) {
            const hs = pos -| pad_left;
            const he = @min(seq_len, pos + pad_right + 1);
            if (has_win and hs <= win_end) {
                win_end = @max(win_end, he);
            } else if (has_win) {
                try out.append(gpa, .{ .seq = seq, .start = @intCast(win_start), .end = @intCast(win_end), .tag = tag, .rev = rev });
                win_start = hs;
                win_end = he;
            } else {
                has_win = true;
                win_start = hs;
                win_end = he;
            }
        } else if (has_win and pos >= win_end) {
            try out.append(gpa, .{ .seq = seq, .start = @intCast(win_start), .end = @intCast(win_end), .tag = tag, .rev = rev });
            has_win = false;
        }
        const t = prev;
        prev = cur;
        cur = t;
    }
    if (has_win) {
        try out.append(gpa, .{ .seq = seq, .start = @intCast(win_start), .end = @intCast(win_end), .tag = tag, .rev = rev });
    }
}

fn buildTestRnaHmm(gpa: std.mem.Allocator, query: []const u8) !Hmm {
    const m = query.len;
    const mat = try gpa.alloc(f32, m * 4);
    errdefer gpa.free(mat);
    const trans = try gpa.alloc([7]f32, m + 1);
    errdefer gpa.free(trans);
    var bg: [hmm_mod.max_k]f32 = @splat(0);
    for (0..4) |x| bg[x] = 0.25;
    for (0..m) |k| {
        for (0..4) |x| mat[k * 4 + x] = 0.13;
        mat[k * 4 + alphabet.rna_map[query[k]]] = 0.61;
    }
    const base_t: [7]f32 = .{ 0.9375, 0.03125, 0.03125, 0.25, 0.75, 0.25, 0.75 };
    for (0..m) |k| trans[k] = base_t;
    trans[m] = .{ 1, 0, 0, 0.25, 0.75, 0, 0 };
    return .{
        .name = try gpa.dupe(u8, "vit_test"),
        .alphabet_kind = .rna,
        .k = 4,
        .m = m,
        .max_length = 139,
        .mat = mat,
        .bg = bg,
        .msv_mu = -9.1329,
        .msv_lambda = 0.76810,
        .vit_mu = -10.7748,
        .vit_lambda = 0.76810,
        .trans = trans,
    };
}

test "viterbi fused Hillis-Steele D->D matches scalar reference across model lengths" {
    const gpa = std.testing.allocator;
    const base_q = "AACUCCGGAAUGUUCCCAGGUACAAUCCUGGCCAAUUUGGGCCAAACCGGUUGGCAAUCCGGAAUGUUCCCAGGUACAAUCCUGGCCAAUUUGGGCCAA";
    var prng = std.Random.DefaultPrng.init(11);
    for ([_]usize{ 1, 7, 8, 9, 56, 99 }) |len| {
        const q = base_q[0..len];
        var hmm = try buildTestRnaHmm(gpa, q);
        defer hmm.deinit(gpa);
        var mp = try msv.Profile.init(gpa, &hmm);
        defer mp.deinit(gpa);
        var vp = try VitProfile.init(gpa, &hmm);
        defer vp.deinit(gpa);
        const vit_scratch = try gpa.alloc(i16, vp.scratchShorts());
        defer gpa.free(vit_scratch);

        var seq: [180]u8 = undefined;
        for (&seq) |*c| c.* = prng.random().uintLessThan(u8, 4);
        try std.testing.expectEqual(
            vp.passWindowImpl(&seq, false, 0, seq.len, 0.006, vit_scratch, true, true),
            vp.passWindow(&seq, false, 0, seq.len, 0.006, vit_scratch),
        );
        // Plant a gapped hit (3-base deletion + 1-base insertion) when long enough.
        var pos: usize = 20;
        for (q, 0..) |ch, qi| {
            if (len >= 20 and qi >= 10 and qi < 13) continue;
            if (len >= 30 and qi == 22) {
                seq[pos] = 0;
                pos += 1;
            }
            seq[pos] = alphabet.rna_map[ch];
            pos += 1;
        }
        try std.testing.expectEqual(
            vp.passWindowImpl(&seq, false, 0, seq.len, 0.006, vit_scratch, true, true),
            vp.passWindow(&seq, false, 0, seq.len, 0.006, vit_scratch),
        );
        if (len >= 56) {
            try std.testing.expect(vp.passWindow(&seq, false, 0, seq.len, 0.006, vit_scratch));
            var rev: [180]u8 = undefined;
            for (0..seq.len) |i| rev[seq.len - 1 - i] = alphabet.rna_complement[seq[i]];
            try std.testing.expect(vp.passWindow(&rev, true, 0, rev.len, 0.006, vit_scratch));
            const ssv_scratch = try gpa.alloc(u8, mp.rowBytes());
            defer gpa.free(ssv_scratch);
            const ssv_thresh = mp.ssvMinXe(0.025);
            try std.testing.expect(passSsvWindows(&mp, &vp, &seq, false, ssv_thresh, 0.006, ssv_scratch, vit_scratch, 0));
            try std.testing.expect(passSsvWindows(&mp, &vp, &seq, false, ssv_thresh, 0.006, ssv_scratch, vit_scratch, 20));
            try std.testing.expect(passSsvWindows(&mp, &vp, &rev, true, ssv_thresh, 0.006, ssv_scratch, vit_scratch, 0));
            try std.testing.expect(passSsvWindows(&mp, &vp, &rev, true, ssv_thresh, 0.006, ssv_scratch, vit_scratch, 20));
        }
    }
}

test "viterbi addInf absorbs neg_inf and Hillis-Steele matches scalar with forbidden D->D" {
    const gpa = std.testing.allocator;
    // Direct counterexample showing raw `+|` fails to absorb neg_inf.
    try std.testing.expectEqual(@as(i16, -2768), @as(i16, 30000) +| neg_inf);
    try std.testing.expectEqual(neg_inf, addInf(30000, neg_inf));
    try std.testing.expectEqual(neg_inf, addInf(neg_inf, 30000));
    try std.testing.expectEqual(@as(i16, 32767), addInf(30000, 10000));

    // Build a model with forbidden D->D transitions (p_dd = 0 => neg_inf) at
    // block boundaries and interior lanes, plus strong positive match scores.
    const q = "AACUCCGGAAUGUUCCCAGGUACAAUCCUGGCCAAUUUGGGCCAAACCGGUUGGCA";
    var hmm = try buildTestRnaHmm(gpa, q);
    defer hmm.deinit(gpa);
    for ([_]usize{ 2, 7, 8, 9, 15, 16, 23, 24, 31 }) |k| {
        hmm.trans[k][hmm_mod.trans_dd] = 0;
        hmm.trans[k][hmm_mod.trans_dm] = 1.0;
    }
    var vp = try VitProfile.init(gpa, &hmm);
    defer vp.deinit(gpa);
    // Inject extreme near-overflow scores into tdd/rsc? Test direct addInf in
    // table invariants: forbidden slots remain neg_inf.
    try std.testing.expectEqual(neg_inf, vp.tdd_shifted[7]);
    try std.testing.expectEqual(neg_inf, vp.tdd_carry[7]);
    try std.testing.expectEqual(neg_inf, vp.tdd_s1[7]);
    try std.testing.expectEqual(neg_inf, vp.tdd_s2[7]);
    try std.testing.expectEqual(neg_inf, vp.tdd_s4[7]);
    try std.testing.expectEqual(neg_inf, vp.tdd_carry[8]);
    try std.testing.expectEqual(neg_inf, vp.tdd_s2[9]);
    try std.testing.expectEqual(neg_inf, vp.tdd_carry[15]);
    try std.testing.expectEqual(neg_inf, vp.tdd_s4[19]);

    const vit_scratch = try gpa.alloc(i16, vp.scratchShorts());
    defer gpa.free(vit_scratch);
    var prng = std.Random.DefaultPrng.init(42);
    var seq: [140]u8 = undefined;
    for (&seq) |*c| c.* = prng.random().uintLessThan(u8, 4);
    for (q, 0..) |ch, qi| {
        if (qi >= 12 and qi < 18) continue;
        seq[10 + qi - (if (qi >= 18) @as(usize, 6) else 0)] = alphabet.rna_map[ch];
    }
    try std.testing.expectEqual(
        vp.passWindowImpl(&seq, false, 0, seq.len, 0.006, vit_scratch, true, true),
        vp.passWindow(&seq, false, 0, seq.len, 0.006, vit_scratch),
    );
}

test "collectSsvWindows + 4-slot evalWindowsBatch matches passSsvWindows" {
    const gpa = std.testing.allocator;
    const q = "AACUCCGGAAUGUUCCCAGGUACAAUCCUGGCCAAUUUGGGCCAAACCGGUUGGCA";
    var hmm = try buildTestRnaHmm(gpa, q);
    defer hmm.deinit(gpa);
    var mp = try msv.Profile.init(gpa, &hmm);
    defer mp.deinit(gpa);
    var vp = try VitProfile.init(gpa, &hmm);
    defer vp.deinit(gpa);

    const ssv_scratch = try gpa.alloc(u8, mp.rowBytes());
    defer gpa.free(ssv_scratch);
    const vit_scratch = try gpa.alloc(i16, vp.scratchShorts());
    defer gpa.free(vit_scratch);
    const batch_scratch = try gpa.alloc(i16, vp.batchScratchShorts());
    defer gpa.free(batch_scratch);

    var prng = std.Random.DefaultPrng.init(99);
    var seqs: [10][420]u8 = undefined;
    for (&seqs, 0..) |*s, i| {
        for (s) |*c| c.* = prng.random().uintLessThan(u8, 4);
        if (i % 3 == 0) {
            for (q, 0..) |ch, qi| s[60 + qi] = alphabet.rna_map[ch];
        } else if (i % 3 == 1) {
            for (q, 0..) |ch, qi| s[300 - qi] = alphabet.rna_complement[alphabet.rna_map[ch]];
        } else if (i == 5) {
            // Partial weak hit that passes SSV but may fail or pass Viterbi.
            for (q[0..28], 0..) |ch, qi| s[150 + qi] = alphabet.rna_map[ch];
        }
    }

    const ssv_thresh = mp.ssvMinXe(0.025);
    var expected: [10]bool = @splat(false);
    var actual: [10]bool = @splat(false);
    var windows: std.ArrayList(VitWindow) = .empty;
    defer windows.deinit(gpa);

    for (&seqs, 0..) |*s, i| {
        const rev = (i % 3 == 1);
        const hint: usize = if (i % 3 == 0) 60 else if (i % 3 == 1) 119 else 0;
        expected[i] = passSsvWindows(&mp, &vp, s, rev, ssv_thresh, 0.006, ssv_scratch, vit_scratch, hint);
        try collectSsvWindows(gpa, &mp, s, rev, @intCast(i), ssv_thresh, ssv_scratch, hint, &windows);
    }
    vp.evalWindowsBatch(windows.items, 0.006, batch_scratch, &actual);
    try std.testing.expectEqualSlices(bool, &expected, &actual);
}
