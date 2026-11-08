//! Minimal reader for HMMER3 text profile files (amino acid models only).
//!
//! Reads what the MSV filter needs: model length, match emission
//! probabilities, the background frequencies (insert emissions of node 1,
//! which HMMER sets to the background) and the MSV Gumbel parameters.

const std = @import("std");

pub const K = 20;

pub const Hmm = struct {
    name: []u8,
    m: usize,
    /// Match emission probabilities, `m * K`, row k-1 for node k.
    mat: []f32,
    bg: [K]f32,
    msv_mu: f32,
    msv_lambda: f32,

    pub fn deinit(self: *Hmm, gpa: std.mem.Allocator) void {
        gpa.free(self.name);
        gpa.free(self.mat);
    }
};

pub const ParseError = error{ BadHmm, UnsupportedAlphabet, MissingMsvStats, OutOfMemory };

fn negLogProb(tok: []const u8) ParseError!f32 {
    if (std.mem.eql(u8, tok, "*")) return 0;
    const v = std.fmt.parseFloat(f64, tok) catch return error.BadHmm;
    return @floatCast(@exp(-v));
}

/// Parse the first model in `text`.
pub fn parse(gpa: std.mem.Allocator, text: []const u8) ParseError!Hmm {
    var lines = std.mem.splitScalar(u8, text, '\n');
    const first = lines.next() orelse return error.BadHmm;
    if (!std.mem.startsWith(u8, first, "HMMER3/")) return error.BadHmm;

    var name: ?[]u8 = null;
    errdefer if (name) |n| gpa.free(n);
    var m: usize = 0;
    var mu: ?f32 = null;
    var lambda: f32 = 0;
    var amino = false;

    while (lines.next()) |line| {
        var it = std.mem.tokenizeAny(u8, line, " \t\r");
        const tag = it.next() orelse continue;
        if (std.mem.eql(u8, tag, "NAME")) {
            name = try gpa.dupe(u8, it.next() orelse return error.BadHmm);
        } else if (std.mem.eql(u8, tag, "LENG")) {
            m = std.fmt.parseInt(usize, it.next() orelse return error.BadHmm, 10) catch return error.BadHmm;
        } else if (std.mem.eql(u8, tag, "ALPH")) {
            amino = std.mem.eql(u8, it.next() orelse "", "amino");
        } else if (std.mem.eql(u8, tag, "STATS")) {
            _ = it.next();
            if (std.mem.eql(u8, it.next() orelse "", "MSV")) {
                mu = std.fmt.parseFloat(f32, it.next() orelse return error.BadHmm) catch return error.BadHmm;
                lambda = std.fmt.parseFloat(f32, it.next() orelse return error.BadHmm) catch return error.BadHmm;
            }
        } else if (std.mem.eql(u8, tag, "HMM")) break;
    }
    if (!amino) return error.UnsupportedAlphabet;
    if (m == 0) return error.BadHmm;
    const msv_mu = mu orelse return error.MissingMsvStats;

    _ = lines.next(); // transition labels
    const mat = try gpa.alloc(f32, m * K);
    errdefer gpa.free(mat);
    var bg: [K]f32 = undefined;
    var node: usize = 0;
    while (lines.next()) |line| {
        var it = std.mem.tokenizeAny(u8, line, " \t\r");
        const tag = it.next() orelse continue;
        if (std.mem.eql(u8, tag, "//")) break;
        if (std.mem.eql(u8, tag, "COMPO")) {
            _ = lines.next();
            _ = lines.next();
            continue;
        }
        const k = std.fmt.parseInt(usize, tag, 10) catch return error.BadHmm;
        if (k != node + 1 or k > m) return error.BadHmm;
        for (0..K) |x| mat[node * K + x] = try negLogProb(it.next() orelse return error.BadHmm);
        const ins = lines.next() orelse return error.BadHmm;
        if (node == 0) {
            var ii = std.mem.tokenizeAny(u8, ins, " \t\r");
            for (0..K) |x| bg[x] = try negLogProb(ii.next() orelse return error.BadHmm);
        }
        _ = lines.next() orelse return error.BadHmm; // transitions
        node += 1;
    }
    if (node != m) return error.BadHmm;
    return .{
        .name = name orelse try gpa.dupe(u8, "query"),
        .m = m,
        .mat = mat,
        .bg = bg,
        .msv_mu = msv_mu,
        .msv_lambda = lambda,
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
    try std.testing.expectEqual(@as(usize, 2), h.m);
    try std.testing.expectEqualStrings("q", h.name);
    try std.testing.expectEqual(@as(f32, 1), h.mat[0]);
    try std.testing.expectEqual(@as(f32, 0), h.mat[1]);
    try std.testing.expectEqual(@as(f32, 1), h.mat[K + 1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), h.bg[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -8.3272), h.msv_mu, 1e-6);
}
