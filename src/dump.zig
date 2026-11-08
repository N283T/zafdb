//! Reconstruct one database of a zafdb directory as FASTA (one line per sequence).
//! Used to verify a build against its source file.

const std = @import("std");
const Io = std.Io;
const alphabet = @import("alphabet.zig");

const Mapped = @import("mapped.zig").Mapped;

/// Write every record of database `name`, or only those whose sequence id
/// is set in `filter`, in source order. Returns the number written.
pub fn dump(gpa: std.mem.Allocator, io: Io, dir_path: []const u8, name: []const u8, filter: ?*const std.DynamicBitSetUnmanaged, out: *Io.Writer) !u64 {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const off = try Mapped.open(io, dir, "seq.off");
    defer off.close();
    const res = try Mapped.open(io, dir, "seq.res");
    defer res.close();

    var name_buf: [96]u8 = undefined;
    const ids = try Mapped.open(io, dir, try std.fmt.bufPrint(&name_buf, "db.{s}.ids", .{name}));
    defer ids.close();
    const hdroff = try Mapped.open(io, dir, try std.fmt.bufPrint(&name_buf, "db.{s}.hdroff", .{name}));
    defer hdroff.close();
    const hdr = try Mapped.open(io, dir, try std.fmt.bufPrint(&name_buf, "db.{s}.hdr", .{name}));
    defer hdr.close();

    const n_records = ids.bytes.len / 4;
    if (hdroff.bytes.len != (n_records + 1) * 8) return error.InconsistentDatabase;

    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    var written: u64 = 0;
    for (0..n_records) |r| {
        const id = std.mem.readInt(u32, ids.bytes[r * 4 ..][0..4], .little);
        if (filter) |f| if (id >= f.bit_length or !f.isSet(id)) continue;
        try out.writeByte('>');
        try out.writeAll(hdr.bytes[hdroff.u64At(r)..hdroff.u64At(r + 1)]);
        try out.writeByte('\n');
        const codes = res.bytes[off.u64At(id)..off.u64At(@as(usize, id) + 1)];
        try text.resize(gpa, codes.len);
        for (codes, text.items) |c, *t| t.* = alphabet.decode(c);
        try out.writeAll(text.items);
        try out.writeByte('\n');
        written += 1;
    }
    return written;
}

/// Load a `.pass` file (sorted u32 ids) into a bitset over `n` sequences.
pub fn loadPass(gpa: std.mem.Allocator, io: Io, path: []const u8, n: usize) !std.DynamicBitSetUnmanaged {
    const bytes = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(bytes);
    var set = try std.DynamicBitSetUnmanaged.initEmpty(gpa, n);
    var i: usize = 0;
    while (i + 4 <= bytes.len) : (i += 4) {
        const id = std.mem.readInt(u32, bytes[i..][0..4], .little);
        if (id >= n) return error.InconsistentDatabase;
        set.set(id);
    }
    return set;
}
