//! Reconstruct one database of a zafdb directory as FASTA (one line per sequence).
//! Used to verify a build against its source file.

const std = @import("std");
const Io = std.Io;
const alphabet = @import("alphabet.zig");

const Mapped = @import("mapped.zig").Mapped;

const Db = struct {
    off: Mapped,
    res: Mapped,
    ids: Mapped,
    hdroff: Mapped,
    hdr: Mapped,
    n_records: usize,

    fn open(io: Io, dir_path: []const u8, name: []const u8) !Db {
        var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);
        var name_buf: [96]u8 = undefined;
        var db: Db = undefined;
        db.off = try Mapped.open(io, dir, "seq.off");
        errdefer db.off.close();
        db.res = try Mapped.open(io, dir, "seq.res");
        errdefer db.res.close();
        db.ids = try Mapped.open(io, dir, try std.fmt.bufPrint(&name_buf, "db.{s}.ids", .{name}));
        errdefer db.ids.close();
        db.hdroff = try Mapped.open(io, dir, try std.fmt.bufPrint(&name_buf, "db.{s}.hdroff", .{name}));
        errdefer db.hdroff.close();
        db.hdr = try Mapped.open(io, dir, try std.fmt.bufPrint(&name_buf, "db.{s}.hdr", .{name}));
        db.n_records = db.ids.bytes.len / 4;
        if (db.hdroff.bytes.len != (db.n_records + 1) * 8) return error.InconsistentDatabase;
        return db;
    }

    fn close(self: Db) void {
        self.off.close();
        self.res.close();
        self.ids.close();
        self.hdroff.close();
        self.hdr.close();
    }

    /// Write records r0..r1 (optionally filtered) as FASTA.
    fn writeRange(self: *const Db, r0: usize, r1: usize, filter: ?*const std.DynamicBitSetUnmanaged, out: *Io.Writer) !u64 {
        var text: [4096]u8 = undefined;
        var written: u64 = 0;
        for (r0..r1) |r| {
            const id = std.mem.readInt(u32, self.ids.bytes[r * 4 ..][0..4], .little);
            if (filter) |f| if (id >= f.bit_length or !f.isSet(id)) continue;
            try out.writeByte('>');
            try out.writeAll(self.hdr.bytes[self.hdroff.u64At(r)..self.hdroff.u64At(r + 1)]);
            try out.writeByte('\n');
            var codes = self.res.bytes[self.off.u64At(id)..self.off.u64At(@as(usize, id) + 1)];
            while (codes.len > 0) {
                const n = @min(codes.len, text.len);
                for (codes[0..n], text[0..n]) |c, *t| t.* = alphabet.decode(c);
                try out.writeAll(text[0..n]);
                codes = codes[n..];
            }
            try out.writeByte('\n');
            written += 1;
        }
        return written;
    }
};

/// Write every record of database `name` in source order.
pub fn dump(io: Io, dir_path: []const u8, name: []const u8, out: *Io.Writer) !u64 {
    const db = try Db.open(io, dir_path, name);
    defer db.close();
    return db.writeRange(0, db.n_records, null, out);
}

const Part = struct {
    db: *const Db,
    filter: *const std.DynamicBitSetUnmanaged,
    r0: usize,
    r1: usize,
    out: Io.Writer.Allocating,
    written: u64 = 0,
    err: ?anyerror = null,

    fn run(self: *Part) void {
        self.written = self.db.writeRange(self.r0, self.r1, self.filter, &self.out.writer) catch |e| {
            self.err = e;
            return;
        };
    }
};

/// Write the records of database `name` whose sequence id is set in
/// `filter`, in source order. Record ranges are processed by `threads`
/// workers so that the random reads of headers and residues overlap; each
/// part is buffered in memory and written in order.
pub fn extract(gpa: std.mem.Allocator, io: Io, dir_path: []const u8, name: []const u8, filter: *const std.DynamicBitSetUnmanaged, threads: usize, out: *Io.Writer) !u64 {
    const db = try Db.open(io, dir_path, name);
    defer db.close();
    const n_parts = @max(1, threads) * 4;
    const parts = try gpa.alloc(Part, n_parts);
    defer gpa.free(parts);
    for (parts, 0..) |*p, i| p.* = .{
        .db = &db,
        .filter = filter,
        .r0 = db.n_records * i / n_parts,
        .r1 = db.n_records * (i + 1) / n_parts,
        .out = .init(gpa),
    };
    defer for (parts) |*p| p.out.deinit();

    // Run `threads` parts at a time, writing finished parts in order.
    var written: u64 = 0;
    var i: usize = 0;
    const batch = @max(1, threads);
    const handles = try gpa.alloc(std.Thread, batch);
    defer gpa.free(handles);
    while (i < n_parts) : (i += batch) {
        const end = @min(n_parts, i + batch);
        for (parts[i..end], handles[0 .. end - i]) |*p, *h| h.* = try std.Thread.spawn(.{}, Part.run, .{p});
        for (handles[0 .. end - i]) |h| h.join();
        for (parts[i..end]) |*p| {
            if (p.err) |e| return e;
            try out.writeAll(p.out.written());
            p.out.clearRetainingCapacity();
            written += p.written;
        }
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
