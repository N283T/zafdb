//! HMMER3-style 8-bit MSV filter.
//!
//! Emulates the byte arithmetic of HMMER's SIMD MSV filter (scores in
//! third-bits, base 190, saturating unsigned bytes) so that filter scores
//! track HMMER's closely. The dynamic programming row is laid out linearly
//! instead of striped; the recurrence M_k(i) = max(M_{k-1}(i-1), B) + e_k(x_i)
//! only reads the previous row, so a one-element offset load replaces the
//! striped shift.
//!
//! The P-value follows p7_Pipeline: (score - null score) / ln 2, then the
//! Gumbel survival function with the model's MSV mu and lambda.

const std = @import("std");
const alphabet = @import("alphabet.zig");
const hmm_mod = @import("hmm.zig");
const Hmm = hmm_mod.Hmm;
const K = hmm_mod.K;

pub const Strand = enum { both, watson, crick };

pub const lanes = 16;
const V = @Vector(lanes, u8);
pub const base: u8 = 190;
const scale: f32 = @floatCast(3.0 / std.math.ln2);

/// diag lane 0 takes the last lane of the previous block, lanes 1.. take
/// lanes 0..14 of the current block (NEON ext / SSE alignr).
const shift_mask = blk: {
    var m: [lanes]i32 = undefined;
    m[0] = lanes - 1;
    for (1..lanes) |i| m[i] = ~@as(i32, @intCast(i - 1));
    break :blk m;
};

/// Easel amino degeneracy sets (codes 21..26) over canonical residues.
const amino_degeneracies = [_]struct { code: u8, members: []const u8 }{
    .{ .code = 21, .members = &.{ 2, 11 } }, // B = D|N
    .{ .code = 22, .members = &.{ 7, 9 } }, // J = I|L
    .{ .code = 23, .members = &.{ 3, 13 } }, // Z = E|Q
    .{ .code = 24, .members = &.{8} }, // O = K
    .{ .code = 25, .members = &.{1} }, // U = C
};
const amino_x_code = 26;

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

inline fn loadV(p: [*]const u8) V {
    return @as(*align(1) const V, @ptrCast(p)).*;
}

inline fn storeV(p: [*]u8, v: V) void {
    @as(*align(1) V, @ptrCast(p)).* = v;
}

fn unbiasedByteify(sc: f32) u8 {
    const v = -@round(scale * sc);
    return if (v > 255) 255 else @intFromFloat(v);
}

fn biasedByteify(sc: f32, bias: u8) u8 {
    const v = -@round(scale * sc);
    // Positive match scores give negative costs; adding the bias (the
    // largest score) keeps the result in 0..255.
    if (v > @as(f32, @floatFromInt(255 - @as(u16, bias)))) return 255;
    return @intCast(@as(i32, @intFromFloat(v)) + bias);
}

pub const Profile = struct {
    name: []const u8,
    alphabet_kind: alphabet.Kind,
    n_codes: usize,
    m: usize,
    /// Row length, a multiple of `lanes`.
    mp: usize,
    /// Model MAXL used by nhmmer's SSV filter (defaults to 2*m when absent).
    max_length: usize,
    /// `n_codes * mp` biased byte costs; row x holds costs for residue x.
    costs: []u8,
    bias: u8,
    tbm: u8,
    tec: u8,
    mu: f32,
    lambda: f32,

    pub fn init(gpa: std.mem.Allocator, hmm: *const Hmm) !Profile {
        const alpha_kind = hmm.alphabet_kind;
        const k_len = alpha_kind.canonicalCount();
        const n_codes = alpha_kind.symbols().len;
        const m = hmm.m;
        const mp = std.mem.alignForward(usize, m, lanes);
        // Match scores in nats, as p7_ProfileConfig: log(e / f), degenerate
        // residues get the background-weighted expectation, others -inf.
        const msc = try gpa.alloc(f32, m * n_codes);
        defer gpa.free(msc);
        var max: f32 = 0;
        for (0..m) |k| {
            const row = msc[k * n_codes ..][0..n_codes];
            @memset(row, -std.math.inf(f32));
            for (0..k_len) |x| {
                row[x] = @log(hmm.mat[k * k_len + x] / hmm.bg[x]);
                max = @max(max, row[x]);
            }
            switch (alpha_kind) {
                .amino => {
                    for (amino_degeneracies) |d| row[d.code] = expect(row, d.members, hmm.bg[0..k_len]);
                    var all: [K]u8 = undefined;
                    for (&all, 0..) |*a, i| a.* = @intCast(i);
                    row[amino_x_code] = expect(row, &all, hmm.bg[0..k_len]);
                },
                .rna => {
                    for (rna_degeneracies) |d| row[d.code] = expect(row, d.members, hmm.bg[0..k_len]);
                },
            }
        }
        const bias = unbiasedByteify(-max);
        const costs = try gpa.alloc(u8, n_codes * mp);
        @memset(costs, 255);
        for (0..n_codes) |x| {
            for (0..m) |k| costs[x * mp + k] = biasedByteify(msc[k * n_codes + x], bias);
        }
        const mf: f32 = @floatFromInt(m);
        const max_length = if (hmm.max_length > 0) hmm.max_length else 2 * m;
        return .{
            .name = hmm.name,
            .alphabet_kind = alpha_kind,
            .n_codes = n_codes,
            .m = m,
            .mp = mp,
            .max_length = max_length,
            .costs = costs,
            .bias = bias,
            .tbm = unbiasedByteify(@log(2.0 / (mf * (mf + 1)))),
            .tec = unbiasedByteify(@log(@as(f32, 0.5))),
            .mu = hmm.msv_mu,
            .lambda = hmm.msv_lambda,
        };
    }

    pub fn deinit(self: *Profile, gpa: std.mem.Allocator) void {
        gpa.free(self.costs);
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

    /// Scratch space needed by `score`.
    pub fn rowBytes(self: *const Profile) usize {
        return 2 * self.mp;
    }

    /// DP state for one target sequence, so that several targets can be
    /// advanced row by row in turn. A single target is a serial chain (each
    /// row's maximum feeds the next row's entry score); interleaving
    /// independent targets lets out-of-order execution overlap them.
    pub const Slot = struct {
        seq: []const u8 = &.{},
        i: usize = 0,
        prev: []u8,
        cur: []u8,
        xj: u8 = 0,
        xb: u8 = 0,
        tjb: u8 = 0,
        tjbm: u8 = 0,
        overflow: bool = false,
        tag: u32 = 0,

        pub fn initScratch(scratch: []u8, mp: usize) Slot {
            return .{ .prev = scratch[0..mp], .cur = scratch[mp .. 2 * mp] };
        }

        pub fn done(self: *const Slot) bool {
            return self.overflow or self.i == self.seq.len;
        }
    };

    /// Byte cost of the J->B / N->B / C->T transition for a target of `len`.
    pub fn tjbFor(len: usize) u8 {
        const l: f32 = @floatFromInt(len);
        return unbiasedByteify(@log(3.0 / (l + 3.0)));
    }

    /// Raw score in nats from the final byte J score.
    pub fn rawFromBytes(xj: u8, tjb: u8) f32 {
        const raw: f32 = @as(f32, @floatFromInt(@as(i32, xj) - tjb)) - @as(f32, @floatFromInt(base));
        return raw / scale - 3.0;
    }

    /// Raw score in nats from a per-row E-state byte score (SSV filter).
    pub fn rawFromXe(xe: u8, tec: u8, tjb: u8) f32 {
        const raw: f32 = @as(f32, @floatFromInt(@as(i32, xe) - @as(i32, tec) - @as(i32, tjb))) - @as(f32, @floatFromInt(base));
        return raw / scale - 3.0;
    }

    /// SSV J->B cost configured for fixed `max_length` (matching p7_SSVFilter_longtarget).
    pub fn ssvTjb(self: *const Profile) u8 {
        return tjbFor(self.max_length);
    }

    /// Constant B-state entry byte score used by SSV (no J->B feedback loop).
    pub fn ssvXb(self: *const Profile) u8 {
        return base -| (self.ssvTjb() +% self.tbm);
    }

    /// Smallest E-state byte score `xe` whose SSV P-value (at `max_length`)
    /// is at most `max_p`, clamped so overflow triggers a pass.
    pub fn ssvMinXe(self: *const Profile, max_p: f64) u8 {
        const tjb = self.ssvTjb();
        var lo: u16 = 0;
        var hi: u16 = 256;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (self.pvalue(rawFromXe(@intCast(mid), self.tec, tjb), self.max_length) <= max_p) hi = mid else lo = mid + 1;
        }
        return @intCast(@min(lo, 255 - @as(u16, self.bias)));
    }

    /// DP state for one target strand in HMMER3's long-target SSV filter.
    pub const SsvSlot = struct {
        seq: []const u8 = &.{},
        pos: usize = 0,
        rev: bool = false,
        prev: []u8,
        cur: []u8,
        xb: u8 = 0,
        thresh: u8 = 0,
        hit: bool = false,
        tag: u32 = 0,

        pub fn initScratch(scratch: []u8, mp: usize) SsvSlot {
            return .{ .prev = scratch[0..mp], .cur = scratch[mp .. 2 * mp] };
        }

        pub fn done(self: *const SsvSlot) bool {
            return self.hit or self.pos == (if (self.rev) 0 else self.seq.len);
        }
    };

    pub fn beginSsv(self: *const Profile, slot: *SsvSlot, seq: []const u8, rev: bool, thresh: u8, tag: u32) void {
        slot.seq = seq;
        slot.pos = if (rev) seq.len else 0;
        slot.rev = rev;
        slot.xb = self.ssvXb();
        slot.thresh = thresh;
        slot.hit = false;
        slot.tag = tag;
        @memset(slot.prev[0..self.mp], 0);
    }

    pub inline fn stepSsv(self: *const Profile, slot: *SsvSlot) void {
        const mp = self.mp;
        const x: u8 = if (slot.rev) blk: {
            slot.pos -= 1;
            break :blk alphabet.rna_complement[slot.seq[slot.pos]];
        } else blk: {
            const c = slot.seq[slot.pos];
            slot.pos += 1;
            break :blk c;
        };
        const cost = self.costs[@as(usize, x) * mp ..][0..mp];
        const prev = slot.prev;
        const cur = slot.cur;
        const xbv: V = @splat(slot.xb);
        const biasv: V = @splat(self.bias);
        var xev: V = @splat(0);
        var carry: V = @splat(0);
        var k: usize = 0;
        while (k < mp) : (k += lanes) {
            const pv = loadV(prev[k..].ptr);
            const diag = @shuffle(u8, carry, pv, shift_mask);
            carry = pv;
            const sv = (@max(diag, xbv) +| biasv) -| loadV(cost[k..].ptr);
            xev = @max(xev, sv);
            storeV(cur[k..].ptr, sv);
        }
        const xe = @reduce(.Max, xev);
        if (xe >= slot.thresh) slot.hit = true;
        slot.prev = cur;
        slot.cur = prev;
    }

    pub fn scoreSsv(self: *const Profile, seq: []const u8, strand: Strand, max_p: f64, scratch: []u8) bool {
        const thresh = self.ssvMinXe(max_p);
        var slot = SsvSlot.initScratch(scratch, self.mp);
        if (strand == .both or strand == .watson) {
            self.beginSsv(&slot, seq, false, thresh, 0);
            while (!slot.done()) self.stepSsv(&slot);
            if (slot.hit) return true;
        }
        if (strand == .both or strand == .crick) {
            self.beginSsv(&slot, seq, true, thresh, 0);
            while (!slot.done()) self.stepSsv(&slot);
            if (slot.hit) return true;
        }
        return false;
    }

    /// Smallest final byte J score whose P-value is at most `max_p` for a
    /// target of `len` (256 if none). The P-value increases monotonically
    /// as the score falls, so `xj >= minPassingXj(len)` is the same test as
    /// `pvalue(rawFromBytes(xj, tjb), len) <= max_p`.
    pub fn minPassingXj(self: *const Profile, len: usize, max_p: f64) u16 {
        const tjb = tjbFor(len);
        var lo: u16 = 0;
        var hi: u16 = 256;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (self.pvalue(rawFromBytes(@intCast(mid), tjb), len) <= max_p) hi = mid else lo = mid + 1;
        }
        return lo;
    }

    pub fn begin(self: *const Profile, slot: *Slot, seq: []const u8, tag: u32) void {
        slot.seq = seq;
        slot.i = 0;
        slot.tag = tag;
        slot.overflow = false;
        slot.tjb = tjbFor(seq.len);
        slot.tjbm = slot.tjb +% self.tbm;
        slot.xj = 0;
        slot.xb = base -| slot.tjbm;
        @memset(slot.prev[0..self.mp], 0);
    }

    /// Advance one residue.
    pub inline fn step(self: *const Profile, slot: *Slot) void {
        const mp = self.mp;
        const x = slot.seq[slot.i];
        slot.i += 1;
        const cost = self.costs[@as(usize, x) * mp ..][0..mp];
        const prev = slot.prev;
        const cur = slot.cur;
        const xbv: V = @splat(slot.xb);
        const biasv: V = @splat(self.bias);
        var xev: V = @splat(0);
        var carry: V = @splat(0);
        var k: usize = 0;
        while (k < mp) : (k += lanes) {
            const pv = loadV(prev[k..].ptr);
            const diag = @shuffle(u8, carry, pv, shift_mask);
            carry = pv;
            const sv = (@max(diag, xbv) +| biasv) -| loadV(cost[k..].ptr);
            xev = @max(xev, sv);
            storeV(cur[k..].ptr, sv);
        }
        const xe = @reduce(.Max, xev);
        if (xe >= 255 - self.bias) slot.overflow = true;
        slot.xj = @max(slot.xj, xe -| self.tec);
        slot.xb = @max(base, slot.xj) -| slot.tjbm;
        slot.prev = cur;
        slot.cur = prev;
    }

    /// Raw score in nats of a finished slot, +inf on byte overflow (HMMER
    /// treats that as passing).
    pub fn finish(self: *const Profile, slot: *const Slot) f32 {
        _ = self;
        if (slot.overflow) return std.math.inf(f32);
        return rawFromBytes(slot.xj, slot.tjb);
    }

    /// Raw MSV score of one sequence (see `finish`).
    pub fn score(self: *const Profile, seq: []const u8, scratch: []u8) f32 {
        var slot = Slot.initScratch(scratch, self.mp);
        self.begin(&slot, seq, 0);
        while (!slot.done()) self.step(&slot);
        return self.finish(&slot);
    }

    /// P-value of a raw MSV score for a target of length `n`.
    pub fn pvalue(self: *const Profile, raw: f32, n: usize) f64 {
        if (std.math.isInf(raw)) return 0;
        const l: f32 = @floatFromInt(n);
        const p1 = l / (l + 1);
        const nullsc = l * @log(p1) + @log(1 - p1);
        const bits: f32 = (raw - nullsc) / @as(f32, @floatCast(std.math.ln2));
        return gumbelSurv(bits, self.mu, self.lambda);
    }
};

/// esl_gumbel_surv.
pub fn gumbelSurv(x: f64, mu: f64, lambda: f64) f64 {
    const y = lambda * (x - mu);
    const ey = -@exp(-y);
    if (@abs(ey) < std.math.floatEps(f64)) return -ey;
    return 1 - @exp(ey);
}

test "minPassingXj agrees with pvalue" {
    const gpa = std.testing.allocator;
    const m = 50;
    const mat = try gpa.alloc(f32, m * K);
    defer gpa.free(mat);
    for (0..m) |k| for (0..K) |x| {
        mat[k * K + x] = if (x == k % K) 0.62 else 0.02;
    };
    const hmm: Hmm = .{ .name = @constCast("t"), .alphabet_kind = .amino, .k = K, .m = m, .mat = mat, .bg = @splat(0.05), .msv_mu = -8.0, .msv_lambda = 0.7 };
    var p = try Profile.init(gpa, &hmm);
    defer p.deinit(gpa);
    for ([_]usize{ 1, 10, 150, 999, 40000 }) |len| {
        const t = p.minPassingXj(len, 1e-3);
        const tjb = Profile.tjbFor(len);
        for (0..256) |xj| {
            const pass = p.pvalue(Profile.rawFromBytes(@intCast(xj), tjb), len) <= 1e-3;
            try std.testing.expectEqual(pass, xj >= t);
        }
    }
}

test "identical target scores far better than a random one" {
    const gpa = std.testing.allocator;
    const m = 30;
    const mat = try gpa.alloc(f32, m * K);
    defer gpa.free(mat);
    const query = "MKTAYIAKQRQISFVKSHFSRQLEERLGLI";
    const bg: [hmm_mod.max_k]f32 = @splat(0.05);
    for (0..m) |k| {
        for (0..K) |x| mat[k * K + x] = 0.01;
        mat[k * K + alphabet.map[query[k]]] = 0.81;
    }
    const hmm: Hmm = .{ .name = @constCast("t"), .alphabet_kind = .amino, .k = K, .m = m, .mat = mat, .bg = bg, .msv_mu = -8.0, .msv_lambda = 0.7 };
    var p = try Profile.init(gpa, &hmm);
    defer p.deinit(gpa);
    const scratch = try gpa.alloc(u8, p.rowBytes());
    defer gpa.free(scratch);

    var target: [200]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(1);
    for (&target) |*t| t.* = prng.random().uintLessThan(u8, 20);
    const random_p = p.pvalue(p.score(&target, scratch), target.len);
    for (query, 0..) |c, i| target[80 + i] = alphabet.map[c];
    const hit_p = p.pvalue(p.score(&target, scratch), target.len);
    try std.testing.expect(hit_p < 1e-6);
    try std.testing.expect(random_p > 1e-3);
}

test "rna SSV detects both strands and respects strand flag" {
    const gpa = std.testing.allocator;
    const query = "AACUCCGGAAUGUUCCCAGGUACAAUCCUGGCCAAUUUGGGCCAAACCGGUUGGCA";
    const m = query.len;
    const mat = try gpa.alloc(f32, m * 4);
    defer gpa.free(mat);
    var bg: [hmm_mod.max_k]f32 = @splat(0);
    for (0..4) |x| bg[x] = 0.25;
    for (0..m) |k| {
        for (0..4) |x| mat[k * 4 + x] = 0.13;
        mat[k * 4 + alphabet.rna_map[query[k]]] = 0.61;
    }
    const hmm: Hmm = .{
        .name = @constCast("rna_t"),
        .alphabet_kind = .rna,
        .k = 4,
        .m = m,
        .max_length = 139,
        .mat = mat,
        .bg = bg,
        .msv_mu = -9.1329,
        .msv_lambda = 0.76810,
    };
    var p = try Profile.init(gpa, &hmm);
    defer p.deinit(gpa);
    const scratch = try gpa.alloc(u8, p.rowBytes());
    defer gpa.free(scratch);

    // Check ssvMinXe agrees with rawFromXe + pvalue.
    const thresh = p.ssvMinXe(0.04);
    const tjb = p.ssvTjb();
    for (0..256) |xe| {
        const pass = p.pvalue(Profile.rawFromXe(@intCast(xe), p.tec, tjb), p.max_length) <= 0.04;
        if (xe < 255 - p.bias) {
            try std.testing.expectEqual(pass, xe >= thresh);
        } else {
            try std.testing.expect(xe >= thresh);
        }
    }

    var fwd: [120]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    for (&fwd) |*c| c.* = prng.random().uintLessThan(u8, 4);
    try std.testing.expect(!p.scoreSsv(&fwd, .both, 1e-3, scratch));

    // Plant forward hit.
    for (query, 0..) |ch, i| fwd[30 + i] = alphabet.rna_map[ch];
    try std.testing.expect(p.scoreSsv(&fwd, .both, 1e-3, scratch));
    try std.testing.expect(p.scoreSsv(&fwd, .watson, 1e-3, scratch));
    try std.testing.expect(!p.scoreSsv(&fwd, .crick, 1e-3, scratch));

    // Build reverse complement of fwd.
    var rev: [120]u8 = undefined;
    for (0..fwd.len) |i| rev[fwd.len - 1 - i] = alphabet.rna_complement[fwd[i]];
    try std.testing.expect(p.scoreSsv(&rev, .both, 1e-3, scratch));
    try std.testing.expect(p.scoreSsv(&rev, .crick, 1e-3, scratch));
    try std.testing.expect(!p.scoreSsv(&rev, .watson, 1e-3, scratch));
}
