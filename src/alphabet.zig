//! Easel-compatible amino acid and RNA digitization for FASTA sequence lines.

const std = @import("std");

pub const Kind = enum {
    amino,
    rna,

    pub fn symbols(self: Kind) []const u8 {
        return switch (self) {
            .amino => amino_symbols,
            .rna => rna_symbols,
        };
    }

    pub fn mapTable(self: Kind) *const [256]u8 {
        return switch (self) {
            .amino => &amino_map,
            .rna => &rna_map,
        };
    }

    pub fn canonicalCount(self: Kind) usize {
        return switch (self) {
            .amino => amino_k,
            .rna => rna_k,
        };
    }

    pub fn decode(self: Kind, code: u8) u8 {
        return self.symbols()[code];
    }

    pub fn fromSymbols(s: []const u8) error{UnsupportedAlphabet}!Kind {
        if (std.mem.eql(u8, s, amino_symbols)) return .amino;
        if (std.mem.eql(u8, s, rna_symbols)) return .rna;
        return error.UnsupportedAlphabet;
    }
};

pub const max_codes: usize = 29;

/// Easel amino alphabet order; a residue's code is its index here.
pub const amino_symbols = "ACDEFGHIKLMNPQRSTVWY-BJZOUX*~";
pub const amino_k: usize = 20;
pub const gap_code: u8 = 20;

/// Easel RNA alphabet order (`eslRNA`); a residue's code is its index here.
pub const rna_symbols = "ACGU-RYMKSWHBVDN*~";
pub const rna_k: usize = 4;
pub const rna_gap_code: u8 = 4;

/// Watson-Crick complement for each Easel RNA code (0..17).
/// A<->U, C<->G, -<->-, R<->Y, M<->K, S<->S, W<->W, H<->D, B<->V, N<->N, *<->*, ~<->~.
pub const rna_complement: [rna_symbols.len]u8 = .{
    3, // A -> U
    2, // C -> G
    1, // G -> C
    0, // U -> A
    4, // - -> -
    6, // R (AG) -> Y (CU)
    5, // Y (CU) -> R (AG)
    8, // M (AC) -> K (GU)
    7, // K (GU) -> M (AC)
    9, // S (CG) -> S (CG)
    10, // W (AU) -> W (AU)
    14, // H (ACU) -> D (AGU)
    13, // B (CGU) -> V (ACG)
    12, // V (ACG) -> B (CGU)
    11, // D (AGU) -> H (ACU)
    15, // N -> N
    16, // * -> *
    17, // ~ -> ~
};

/// Byte is skipped inside sequence lines (digits, spaces, tabs, CR).
pub const ignored: u8 = 0xFE;
/// Byte is not allowed in a sequence line.
pub const invalid: u8 = 0xFF;

pub const amino_map: [256]u8 = blk: {
    var m: [256]u8 = @splat(invalid);
    for (amino_symbols, 0..) |c, i| {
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

pub const rna_map: [256]u8 = blk: {
    var m: [256]u8 = @splat(invalid);
    for (rna_symbols, 0..) |c, i| {
        m[c] = i;
        if (std.ascii.isUpper(c)) m[std.ascii.toLower(c)] = i;
    }
    // Easel eslRNA synonyms: T->U, X->N, I->A, '.'/'_' -> '-'
    m['T'] = 3;
    m['t'] = 3;
    m['X'] = 15;
    m['x'] = 15;
    m['I'] = 0;
    m['i'] = 0;
    m['.'] = rna_gap_code;
    m['_'] = rna_gap_code;
    for ('0'..'9' + 1) |c| m[c] = ignored;
    m[' '] = ignored;
    m['\t'] = ignored;
    m['\r'] = ignored;
    break :blk m;
};

// Backwards-compatible amino aliases.
pub const symbols = amino_symbols;
pub const map = amino_map;

pub fn decode(code: u8) u8 {
    return amino_symbols[code];
}

test "map covers every letter case-insensitively" {
    for ('A'..'Z' + 1) |c| {
        try std.testing.expect(amino_map[c] < amino_symbols.len);
        try std.testing.expectEqual(amino_map[c], amino_map[std.ascii.toLower(@as(u8, @intCast(c)))]);
    }
    try std.testing.expectEqual(@as(u8, 0), amino_map['A']);
    try std.testing.expectEqual(@as(u8, 19), amino_map['Y']);
    try std.testing.expectEqual(@as(u8, 26), amino_map['X']);
    try std.testing.expectEqual(gap_code, amino_map['-']);
    try std.testing.expectEqual(gap_code, amino_map['.']);
    try std.testing.expectEqual(ignored, amino_map['7']);
    try std.testing.expectEqual(invalid, amino_map['#']);
    try std.testing.expectEqual(invalid, amino_map['>']);
}

test "rna_map synonyms and rna_complement involution" {
    try std.testing.expectEqual(@as(u8, 0), rna_map['A']);
    try std.testing.expectEqual(@as(u8, 0), rna_map['a']);
    try std.testing.expectEqual(@as(u8, 0), rna_map['I']);
    try std.testing.expectEqual(@as(u8, 0), rna_map['i']);
    try std.testing.expectEqual(@as(u8, 1), rna_map['C']);
    try std.testing.expectEqual(@as(u8, 2), rna_map['G']);
    try std.testing.expectEqual(@as(u8, 3), rna_map['U']);
    try std.testing.expectEqual(@as(u8, 3), rna_map['T']);
    try std.testing.expectEqual(@as(u8, 3), rna_map['t']);
    try std.testing.expectEqual(@as(u8, 15), rna_map['N']);
    try std.testing.expectEqual(@as(u8, 15), rna_map['X']);
    try std.testing.expectEqual(@as(u8, 15), rna_map['x']);
    try std.testing.expectEqual(rna_gap_code, rna_map['-']);
    try std.testing.expectEqual(rna_gap_code, rna_map['.']);
    try std.testing.expectEqual(rna_gap_code, rna_map['_']);
    try std.testing.expectEqual(ignored, rna_map['5']);
    try std.testing.expectEqual(invalid, rna_map['#']);
    try std.testing.expectEqual(invalid, rna_map['E']);

    for (rna_symbols, 0..) |c, i| {
        try std.testing.expectEqual(@as(u8, @intCast(i)), rna_map[c]);
        if (std.ascii.isUpper(c)) {
            try std.testing.expectEqual(rna_map[c], rna_map[std.ascii.toLower(c)]);
        }
        const comp = rna_complement[i];
        try std.testing.expectEqual(@as(u8, @intCast(i)), rna_complement[comp]);
    }
    try std.testing.expectEqual(Kind.amino, try Kind.fromSymbols(amino_symbols));
    try std.testing.expectEqual(Kind.rna, try Kind.fromSymbols(rna_symbols));
    try std.testing.expectError(error.UnsupportedAlphabet, Kind.fromSymbols("BOGUS"));
}
