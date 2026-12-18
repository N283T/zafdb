//! Easel-compatible amino acid digitization for FASTA sequence lines.

const std = @import("std");

/// Easel amino alphabet order; a residue's code is its index here.
pub const symbols = "ACDEFGHIKLMNPQRSTVWY-BJZOUX*~";
pub const gap_code: u8 = 20;
/// Byte is skipped inside sequence lines (digits, spaces, tabs, CR).
pub const ignored: u8 = 0xFE;
/// Byte is not allowed in a sequence line.
pub const invalid: u8 = 0xFF;

pub const map: [256]u8 = blk: {
    var m: [256]u8 = @splat(invalid);
    for (symbols, 0..) |c, i| {
        m[c] = i;
        if (std.ascii.isUpper(c)) m[std.ascii.toLower(c)] = i;
    }
    m['.'] = gap_code;
    m['_'] = gap_code;
    for ('0'..'9' + 1) |c| m[c] = ignored;
    m[' '] = ignored;
    m['\t'] = ignored;
    m['\r'] = ignored;
    break :blk m;
};

pub fn decode(code: u8) u8 {
    return symbols[code];
}

test "map covers every letter case-insensitively" {
    for ('A'..'Z' + 1) |c| {
        try std.testing.expect(map[c] < symbols.len);
        try std.testing.expectEqual(map[c], map[std.ascii.toLower(@as(u8, @intCast(c)))]);
    }
    try std.testing.expectEqual(@as(u8, 0), map['A']);
    try std.testing.expectEqual(@as(u8, 19), map['Y']);
    try std.testing.expectEqual(@as(u8, 26), map['X']);
    try std.testing.expectEqual(gap_code, map['-']);
    try std.testing.expectEqual(gap_code, map['.']);
    try std.testing.expectEqual(ignored, map['7']);
    try std.testing.expectEqual(invalid, map['#']);
    try std.testing.expectEqual(invalid, map['>']);
}
