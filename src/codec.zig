//! Domain-specific lossless codecs for zafdb v1:
//!   - `base20`: pack 3 canonical amino acids (0..19) into 13 bits (20^3=8000<8192,
//!     4.333 bits/residue) with a sparse exception list for non-canonical codes (>=20).
//!   - `mgyp`: delta-varint + 2-bit flag codec for MGnify headers
//!     (`MGYP<12 digits>[ FL=0| FL=1]`).
//!   - `hdr_block`: length-prefixed header blocks (`[uvarint len][bytes]`) that
//!     eliminate per-record `u64` offset arrays when paired with zstd block framing.

const std = @import("std");
const Io = std.Io;

// ---------------------------------------------------------------------------
// Varint helpers (unsigned LEB128 + zigzag signed)
// ---------------------------------------------------------------------------

pub fn writeUvarint(out: *std.ArrayList(u8), gpa: std.mem.Allocator, value: u64) !void {
    var v = value;
    while (v >= 0x80) {
        try out.append(gpa, @as(u8, @intCast((v & 0x7F) | 0x80)));
        v >>= 7;
    }
    try out.append(gpa, @as(u8, @intCast(v)));
}

pub fn readUvarint(buf: []const u8, pos: *usize) !u64 {
    var result: u64 = 0;
    var shift: u6 = 0;
    while (true) {
        if (pos.* >= buf.len) return error.CorruptStream;
        const b = buf[pos.*];
        pos.* += 1;
        result |= @as(u64, b & 0x7F) << shift;
        if (b & 0x80 == 0) return result;
        if (shift >= 63) return error.CorruptStream;
        shift += 7;
    }
}

inline fn zigzagEncode(v: i64) u64 {
    return @bitCast((v << 1) ^ (v >> 63));
}

inline fn zigzagDecode(u: u64) i64 {
    return @as(i64, @bitCast(u >> 1)) ^ -@as(i64, @intCast(u & 1));
}

// ---------------------------------------------------------------------------
// base20 + rare exception codec (3 residues <-> 13 bits, 4.333 bits/res)
// ---------------------------------------------------------------------------

/// Compute exact byte length of the packed 13-bit stream for `raw_len` residues.
pub fn base20PackedBytes(raw_len: usize) usize {
    const triples = (raw_len + 2) / 3;
    const total_bits = triples * 13;
    return (total_bits + 7) / 8;
}

/// Encode `raw` digitized residues into `packed_out` (size `base20PackedBytes(raw.len)`)
/// and append any non-canonical residue positions (`code >= 20`) as
/// `(uvarint delta_pos, u8 code)` into `exc_out`.
pub fn base20Encode(
    gpa: std.mem.Allocator,
    raw: []const u8,
    packed_out: []u8,
    exc_out: *std.ArrayList(u8),
) !void {
    std.debug.assert(packed_out.len == base20PackedBytes(raw.len));
    @memset(packed_out, 0);

    var bit_pos: usize = 0;
    var last_exc_pos: usize = 0;
    var i: usize = 0;
    while (i < raw.len) : (i += 3) {
        var vals: [3]u16 = .{ 0, 0, 0 };
        inline for (0..3) |j| {
            const idx = i + j;
            if (idx < raw.len) {
                const c = raw[idx];
                if (c < 20) {
                    vals[j] = c;
                } else {
                    vals[j] = 0;
                    try writeUvarint(exc_out, gpa, idx - last_exc_pos);
                    last_exc_pos = idx;
                    try exc_out.append(gpa, c);
                }
            }
        }
        const triple: u32 = vals[0] + vals[1] * 20 + vals[2] * 400; // 0..7999 (< 8192 = 2^13)
        const byte_idx = bit_pos >> 3;
        const shift: u5 = @intCast(bit_pos & 7);
        const word: u32 = triple << shift;
        packed_out[byte_idx] |= @intCast(word & 0xFF);
        if (byte_idx + 1 < packed_out.len) packed_out[byte_idx + 1] |= @intCast((word >> 8) & 0xFF);
        if (byte_idx + 2 < packed_out.len) packed_out[byte_idx + 2] |= @intCast((word >> 16) & 0xFF);
        bit_pos += 13;
    }
}

const base20_lut: [8000][3]u8 = blk: {
    @setEvalBranchQuota(200_000);
    var t: [8000][3]u8 = undefined;
    for (0..8000) |v| {
        t[v] = .{
            @intCast(v % 20),
            @intCast((v / 20) % 20),
            @intCast(v / 400),
        };
    }
    break :blk t;
};

/// Decode `packed_in` + `exc_in` back into exact `raw_out`.
pub fn base20Decode(raw_out: []u8, packed_in: []const u8, exc_in: []const u8) !void {
    if (packed_in.len != base20PackedBytes(raw_out.len)) return error.CorruptStream;
    var bit_pos: usize = 0;
    var i: usize = 0;
    while (i + 3 <= raw_out.len) : (i += 3) {
        const byte_idx = bit_pos >> 3;
        const shift: u5 = @intCast(bit_pos & 7);
        const w: u32 = if (byte_idx + 3 <= packed_in.len)
            @as(u32, packed_in[byte_idx]) | (@as(u32, packed_in[byte_idx + 1]) << 8) | (@as(u32, packed_in[byte_idx + 2]) << 16)
        else blk: {
            var tmp: u32 = packed_in[byte_idx];
            if (byte_idx + 1 < packed_in.len) tmp |= @as(u32, packed_in[byte_idx + 1]) << 8;
            break :blk tmp;
        };
        const triple: usize = (w >> shift) & 0x1FFF;
        if (triple >= 8000) return error.CorruptStream;
        const tri = base20_lut[triple];
        raw_out[i] = tri[0];
        raw_out[i + 1] = tri[1];
        raw_out[i + 2] = tri[2];
        bit_pos += 13;
    }
    if (i < raw_out.len) {
        const byte_idx = bit_pos >> 3;
        const shift: u5 = @intCast(bit_pos & 7);
        var w: u32 = packed_in[byte_idx];
        if (byte_idx + 1 < packed_in.len) w |= @as(u32, packed_in[byte_idx + 1]) << 8;
        if (byte_idx + 2 < packed_in.len) w |= @as(u32, packed_in[byte_idx + 2]) << 16;
        const triple: usize = (w >> shift) & 0x1FFF;
        if (triple >= 8000) return error.CorruptStream;
        const tri = base20_lut[triple];
        raw_out[i] = tri[0];
        if (i + 1 < raw_out.len) raw_out[i + 1] = tri[1];
    }
    // Patch rare non-canonical residues.
    var pos: usize = 0;
    var last_exc: usize = 0;
    while (pos < exc_in.len) {
        const delta = try readUvarint(exc_in, &pos);
        if (pos >= exc_in.len) return error.CorruptStream;
        const code = exc_in[pos];
        pos += 1;
        const idx = last_exc + @as(usize, @intCast(delta));
        if (idx >= raw_out.len) return error.CorruptStream;
        raw_out[idx] = code;
        last_exc = idx;
    }
}

// ---------------------------------------------------------------------------
// MGnify header codec: `MGYP<12 digits>[ FL=0| FL=1]`
// ---------------------------------------------------------------------------

pub const MgypRecord = struct { id: i64, flag: u2 };

/// Parse a header if it strictly matches `^MGYP[0-9]{12}( FL=[01])?$`.
pub fn parseMgyp(hdr: []const u8) ?MgypRecord {
    if (hdr.len != 16 and hdr.len != 21) return null;
    if (!std.mem.eql(u8, hdr[0..4], "MGYP")) return null;
    var id: i64 = 0;
    for (hdr[4..16]) |c| {
        if (c < '0' or c > '9') return null;
        id = id * 10 + (c - '0');
    }
    if (hdr.len == 16) return .{ .id = id, .flag = 0 };
    if (std.mem.eql(u8, hdr[16..21], " FL=0")) return .{ .id = id, .flag = 1 };
    if (std.mem.eql(u8, hdr[16..21], " FL=1")) return .{ .id = id, .flag = 2 };
    return null;
}

/// Format an `MgypRecord` back into its exact original bytes.
pub fn formatMgyp(rec: MgypRecord, buf: *[21]u8) []const u8 {
    @memcpy(buf[0..4], "MGYP");
    var v: u64 = @intCast(rec.id);
    var k: usize = 16;
    while (k > 4) {
        k -= 1;
        buf[k] = @intCast('0' + (v % 10));
        v /= 10;
    }
    return switch (rec.flag) {
        0 => buf[0..16],
        1 => blk: {
            @memcpy(buf[16..21], " FL=0");
            break :blk buf[0..21];
        },
        2 => blk: {
            @memcpy(buf[16..21], " FL=1");
            break :blk buf[0..21];
        },
        else => unreachable,
    };
}

/// Encode a block of `MgypRecord`s using zigzag delta-varint + 2-bit flag.
pub fn encodeMgypBlock(gpa: std.mem.Allocator, recs: []const MgypRecord, out: *std.ArrayList(u8)) !void {
    var prev: i64 = 0;
    for (recs) |r| {
        const delta = r.id - prev;
        prev = r.id;
        const z = zigzagEncode(delta);
        try writeUvarint(out, gpa, (z << 2) | r.flag);
    }
}

/// Decode `count` records from an encoded MGYP block.
pub fn decodeMgypBlock(encoded: []const u8, out: []MgypRecord) !void {
    var pos: usize = 0;
    var prev: i64 = 0;
    for (out) |*r| {
        const packed_v = try readUvarint(encoded, &pos);
        const flag: u2 = @intCast(packed_v & 3);
        if (flag == 3) return error.CorruptStream;
        const delta = zigzagDecode(packed_v >> 2);
        prev += delta;
        r.* = .{ .id = prev, .flag = flag };
    }
    if (pos != encoded.len) return error.CorruptStream;
}

// ---------------------------------------------------------------------------
// Generic length-prefixed header block helpers
// ---------------------------------------------------------------------------

pub fn encodeHeaderBlock(
    gpa: std.mem.Allocator,
    hdr_bytes: []const u8,
    offs: []const u64, // length = n_recs + 1
    out: *std.ArrayList(u8),
) !void {
    const base = offs[0];
    for (0..offs.len - 1) |i| {
        const h = hdr_bytes[offs[i] - base .. offs[i + 1] - base];
        try writeUvarint(out, gpa, h.len);
        try out.appendSlice(gpa, h);
    }
}

pub fn decodeHeaderBlockInto(
    gpa: std.mem.Allocator,
    block: []const u8,
    count: usize,
    strs: *std.ArrayList([]const u8),
) !void {
    strs.clearRetainingCapacity();
    try strs.ensureTotalCapacity(gpa, count);
    var pos: usize = 0;
    for (0..count) |_| {
        const len: usize = @intCast(try readUvarint(block, &pos));
        if (pos + len > block.len) return error.CorruptStream;
        strs.appendAssumeCapacity(block[pos .. pos + len]);
        pos += len;
    }
    if (pos != block.len) return error.CorruptStream;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "base20 roundtrip across lengths and non-canonical residues" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(123);
    const rng = prng.random();
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 7, 15, 24, 100, 1003 }) |n| {
        const raw = try gpa.alloc(u8, n);
        defer gpa.free(raw);
        for (raw) |*c| {
            c.* = if (rng.uintLessThan(u32, 100) < 2) 20 + rng.uintLessThan(u8, 9) else rng.uintLessThan(u8, 20);
        }
        const packed_buf = try gpa.alloc(u8, base20PackedBytes(n));
        defer gpa.free(packed_buf);
        var exc: std.ArrayList(u8) = .empty;
        defer exc.deinit(gpa);
        try base20Encode(gpa, raw, packed_buf, &exc);

        const dec = try gpa.alloc(u8, n);
        defer gpa.free(dec);
        try base20Decode(dec, packed_buf, exc.items);
        try std.testing.expectEqualSlices(u8, raw, dec);
    }
}

test "mgyp parse, format, and block roundtrip" {
    const gpa = std.testing.allocator;
    const samples = [_][]const u8{
        "MGYP000000077819",
        "MGYP000000184299 FL=1",
        "MGYP000000354330 FL=0",
        "MGYP000000000001",
    };
    var recs: [samples.len]MgypRecord = undefined;
    for (samples, &recs) |s, *r| r.* = parseMgyp(s).?;
    try std.testing.expect(parseMgyp("MGYP000000077819 FL=2") == null);
    try std.testing.expect(parseMgyp("sp|P1|A") == null);

    var encoded: std.ArrayList(u8) = .empty;
    defer encoded.deinit(gpa);
    try encodeMgypBlock(gpa, &recs, &encoded);

    var decoded: [samples.len]MgypRecord = undefined;
    try decodeMgypBlock(encoded.items, &decoded);
    var buf: [21]u8 = undefined;
    for (samples, decoded) |expected, got| {
        try std.testing.expectEqualStrings(expected, formatMgyp(got, &buf));
    }
}

test "uvarint and header block roundtrip" {
    const gpa = std.testing.allocator;
    const h = "alpha\x00beta";
    const offs = [_]u64{ 10, 15, 15, 20 };
    var enc: std.ArrayList(u8) = .empty;
    defer enc.deinit(gpa);
    try encodeHeaderBlock(gpa, h, &offs, &enc);
    var strs: std.ArrayList([]const u8) = .empty;
    defer strs.deinit(gpa);
    try decodeHeaderBlockInto(gpa, enc.items, 3, &strs);
    try std.testing.expectEqual(@as(usize, 3), strs.items.len);
    try std.testing.expectEqualStrings("alpha", strs.items[0]);
    try std.testing.expectEqualStrings("", strs.items[1]);
    try std.testing.expectEqualStrings("\x00beta", strs.items[2]);
}
