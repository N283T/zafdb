//! Minimal reader for HMMER3 text profile files (amino acid and RNA/DNA models).
//!
//! Reads what the MSV/SSV and Viterbi filters need: alphabet, model length,
//! MAXL, match emission probabilities, transitions, background frequencies
//! (insert emissions of node 1, which HMMER sets to the background) and the
//! MSV/Viterbi Gumbel parameters.

const std = @import("std");
const alphabet = @import("alphabet.zig");

pub const K = 20;
pub const max_k = 20;

/// Transition probability indices in HMMER3 text format (`m->m m->i m->d i->m i->i d->m d->d`).
pub const trans_mm = 0;
pub const trans_mi = 1;
pub const trans_md = 2;
pub const trans_im = 3;
pub const trans_ii = 4;
pub const trans_dm = 5;
pub const trans_dd = 6;

pub const Hmm = struct {
    name: []u8,
    alphabet_kind: alphabet.Kind,
    k: usize,
    m: usize,
    max_length: usize = 0,
    /// Match emission probabilities, `m * k`, row node_idx for node node_idx+1.
    mat: []f32,
    /// Background frequencies; first `k` entries are populated.
    bg: [max_k]f32,
    msv_mu: f32,
    msv_lambda: f32,
    vit_mu: ?f32 = null,
    vit_lambda: f32 = 0,
    /// Transitions for nodes `0..m` (length `m + 1`), or empty for synthetic MSV-only models.
    trans: [][7]f32 = &.{},

    pub fn deinit(self: *Hmm, gpa: std.mem.Allocator) void {
        gpa.free(self.name);
        gpa.free(self.mat);
        if (self.trans.len > 0) gpa.free(self.trans);
    }
};

pub const ParseError = error{ BadHmm, UnsupportedAlphabet, MissingMsvStats, OutOfMemory };

fn negLogProb(tok: []const u8) ParseError!f32 {
    if (std.mem.eql(u8, tok, "*")) return 0;
    const v = std.fmt.parseFloat(f64, tok) catch return error.BadHmm;
    return @floatCast(@exp(-v));
}

fn parseTransLine(line: []const u8, out: *[7]f32) ParseError!void {
    var ti = std.mem.tokenizeAny(u8, line, " \t\r");
    for (0..7) |i| {
        out[i] = try negLogProb(ti.next() orelse return error.BadHmm);
    }
}

/// Parse the first model in `text`.
pub fn parse(gpa: std.mem.Allocator, text: []const u8) ParseError!Hmm {
    var lines = std.mem.splitScalar(u8, text, '\n');
    const first = lines.next() orelse return error.BadHmm;
    if (!std.mem.startsWith(u8, first, "HMMER3/")) return error.BadHmm;

    var name: ?[]u8 = null;
    errdefer if (name) |n| gpa.free(n);
    var m: usize = 0;
    var max_length: usize = 0;
    var mu: ?f32 = null;
    var lambda: f32 = 0;
    var vit_mu: ?f32 = null;
    var vit_lambda: f32 = 0;
    var kind: ?alphabet.Kind = null;

    while (lines.next()) |line| {
        var it = std.mem.tokenizeAny(u8, line, " \t\r");
        const tag = it.next() orelse continue;
        if (std.mem.eql(u8, tag, "NAME")) {
            name = try gpa.dupe(u8, it.next() orelse return error.BadHmm);
        } else if (std.mem.eql(u8, tag, "LENG")) {
            m = std.fmt.parseInt(usize, it.next() orelse return error.BadHmm, 10) catch return error.BadHmm;
        } else if (std.mem.eql(u8, tag, "MAXL")) {
            max_length = std.fmt.parseInt(usize, it.next() orelse return error.BadHmm, 10) catch return error.BadHmm;
        } else if (std.mem.eql(u8, tag, "ALPH")) {
            const alph = it.next() orelse "";
            if (std.ascii.eqlIgnoreCase(alph, "amino")) {
                kind = .amino;
            } else if (std.ascii.eqlIgnoreCase(alph, "rna") or std.ascii.eqlIgnoreCase(alph, "dna")) {
                kind = .rna;
            } else {
                kind = null;
            }
        } else if (std.mem.eql(u8, tag, "STATS")) {
            _ = it.next();
            const which = it.next() orelse "";
            if (std.mem.eql(u8, which, "MSV")) {
                mu = std.fmt.parseFloat(f32, it.next() orelse return error.BadHmm) catch return error.BadHmm;
                lambda = std.fmt.parseFloat(f32, it.next() orelse return error.BadHmm) catch return error.BadHmm;
            } else if (std.mem.eql(u8, which, "VITERBI")) {
                vit_mu = std.fmt.parseFloat(f32, it.next() orelse return error.BadHmm) catch return error.BadHmm;
                vit_lambda = std.fmt.parseFloat(f32, it.next() orelse return error.BadHmm) catch return error.BadHmm;
            }
        } else if (std.mem.eql(u8, tag, "HMM")) break;
    }
    const alpha_kind = kind orelse return error.UnsupportedAlphabet;
    const k_len = alpha_kind.canonicalCount();
    if (m == 0) return error.BadHmm;
    const msv_mu = mu orelse return error.MissingMsvStats;

    _ = lines.next(); // transition labels
    const mat = try gpa.alloc(f32, m * k_len);
    errdefer gpa.free(mat);
    const trans = try gpa.alloc([7]f32, m + 1);
    errdefer gpa.free(trans);
    trans[0] = .{ 1, 0, 0, 1, 0, 1, 0 };
    var bg: [max_k]f32 = @splat(0);
    var node: usize = 0;
    while (lines.next()) |line| {
        var it = std.mem.tokenizeAny(u8, line, " \t\r");
        const tag = it.next() orelse continue;
        if (std.mem.eql(u8, tag, "//")) break;
        if (std.mem.eql(u8, tag, "COMPO")) {
            _ = lines.next() orelse return error.BadHmm; // node 0 insert emissions
            const t0 = lines.next() orelse return error.BadHmm; // node 0 transitions
            try parseTransLine(t0, &trans[0]);
            continue;
        }
        const k = std.fmt.parseInt(usize, tag, 10) catch return error.BadHmm;
        if (k != node + 1 or k > m) return error.BadHmm;
        for (0..k_len) |x| mat[node * k_len + x] = try negLogProb(it.next() orelse return error.BadHmm);
        const ins = lines.next() orelse return error.BadHmm;
        if (node == 0) {
            var ii = std.mem.tokenizeAny(u8, ins, " \t\r");
            for (0..k_len) |x| bg[x] = try negLogProb(ii.next() orelse return error.BadHmm);
        }
        const tline = lines.next() orelse return error.BadHmm; // transitions
        try parseTransLine(tline, &trans[node + 1]);
        node += 1;
    }
    if (node != m) return error.BadHmm;
    return .{
        .name = name orelse try gpa.dupe(u8, "query"),
        .alphabet_kind = alpha_kind,
        .k = k_len,
        .m = m,
        .max_length = max_length,
        .mat = mat,
        .bg = bg,
        .msv_mu = msv_mu,
        .msv_lambda = lambda,
        .vit_mu = vit_mu,
        .vit_lambda = vit_lambda,
        .trans = trans,
    };
}

test "parse a two-node model" {
    const text =
        \\HMMER3/f [3.4 | Aug 2023]
        \\NAME  q
        \\LENG  2
        \\ALPH  amino
        \\STATS LOCAL MSV       -8.3272  0.75119
        \\HMM          A        C        D        E        F        G        H        I        K        L        M        N        P        Q        R        S        T        V        W        Y
        \\            m->m     m->i     m->d     i->m     i->i     d->m     d->d
        \\  COMPO   1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
        \\          1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
        \\          0 0 0 0 0 0 0
        \\      1   0 * * * * * * * * * * * * * * * * * * * 1 a - - -
        \\          2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573
        \\          0 0 0 0 0 0 0
        \\      2   * 0 * * * * * * * * * * * * * * * * * * 2 c - - -
        \\          2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573 2.99573
        \\          0 * * 0 * * *
        \\//
        \\
    ;
    var h = try parse(std.testing.allocator, text);
    defer h.deinit(std.testing.allocator);
    try std.testing.expectEqual(alphabet.Kind.amino, h.alphabet_kind);
    try std.testing.expectEqual(@as(usize, 20), h.k);
    try std.testing.expectEqual(@as(usize, 2), h.m);
    try std.testing.expectEqualStrings("q", h.name);
    try std.testing.expectEqual(@as(f32, 1), h.mat[0]);
    try std.testing.expectEqual(@as(f32, 0), h.mat[1]);
    try std.testing.expectEqual(@as(f32, 1), h.mat[K + 1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), h.bg[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -8.3272), h.msv_mu, 1e-6);
    try std.testing.expectEqual(@as(?f32, null), h.vit_mu);
    try std.testing.expectEqual(@as(usize, 3), h.trans.len);
}

test "parse an RNA model with MAXL and Viterbi stats" {
    const text =
        \\HMMER3/f [3.4 | Aug 2023]
        \\NAME  rna_q
        \\LENG  2
        \\MAXL  139
        \\ALPH  RNA
        \\STATS LOCAL MSV       -9.1329  0.76810
        \\STATS LOCAL VITERBI  -10.7748  0.76810
        \\HMM          A        C        G        U
        \\            m->m     m->i     m->d     i->m     i->i     d->m     d->d
        \\  COMPO   1.38629  1.38629  1.38629  1.38629
        \\          1.38629  1.38629  1.38629  1.38629
        \\          0.06454  3.46574  3.46574  1.38629  0.28768  1.38629  0.28768
        \\      1   0 * * * - a - - -
        \\          1.38629  1.38629  1.38629  1.38629
        \\          0.06454  3.46574  3.46574  1.38629  0.28768  1.38629  0.28768
        \\      2   * * * 0 - u - - -
        \\          1.38629  1.38629  1.38629  1.38629
        \\          0 * * 0 * * *
        \\//
        \\
    ;
    var h = try parse(std.testing.allocator, text);
    defer h.deinit(std.testing.allocator);
    try std.testing.expectEqual(alphabet.Kind.rna, h.alphabet_kind);
    try std.testing.expectEqual(@as(usize, 4), h.k);
    try std.testing.expectEqual(@as(usize, 2), h.m);
    try std.testing.expectEqual(@as(usize, 139), h.max_length);
    try std.testing.expectEqualStrings("rna_q", h.name);
    try std.testing.expectEqual(@as(f32, 1), h.mat[0]);
    try std.testing.expectEqual(@as(f32, 1), h.mat[4 + 3]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), h.bg[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -9.1329), h.msv_mu, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -10.7748), h.vit_mu.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.76810), h.vit_lambda, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @exp(-0.06454)), h.trans[0][trans_mm], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @exp(-3.46574)), h.trans[1][trans_md], 1e-5);
    try std.testing.expectEqual(@as(f32, 0), h.trans[2][trans_dd]);
}
