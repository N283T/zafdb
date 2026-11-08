//! Reconstruct one database of a zafdb directory as FASTA (one line per sequence).
//! Used to verify a build against its source file.

const std = @import("std");
const Io = std.Io;
const alphabet = @import("alphabet.zig");

const Mapped = struct {
    bytes: []align(std.heap.page_size_min) const u8,

    fn open(io: Io, dir: Io.Dir, name: []const u8) !Mapped {
        const file = try dir.openFile(io, name, .{});
        defer file.close(io);
        const size = (try file.stat(io)).size;
        if (size == 0) return .{ .bytes = &.{} };
        const bytes = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        return .{ .bytes = bytes };
    }

    fn close(self: Mapped) void {
        if (self.bytes.len > 0) std.posix.munmap(self.bytes);
    }

    fn u64At(self: Mapped, i: usize) u64 {
        return std.mem.readInt(u64, self.bytes[i * 8 ..][0..8], .little);
    }
};

pub fn dump(gpa: std.mem.Allocator, io: Io, dir_path: []const u8, name: []const u8, out: *Io.Writer) !void {
    var dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    const off = try Mapped.open(io, dir, "seq.off");
    defer off.close();
    const res = try Mapped.open(io, dir, "seq.res");
    defer res.close();

    var name_buf: [96]u8 = undefined;
    const ids_file = try dir.openFile(io, try std.fmt.bufPrint(&name_buf, "db.{s}.ids", .{name}), .{});
    defer ids_file.close(io);
    const hdroff_file = try dir.openFile(io, try std.fmt.bufPrint(&name_buf, "db.{s}.hdroff", .{name}), .{});
    defer hdroff_file.close(io);
    const hdr_file = try dir.openFile(io, try std.fmt.bufPrint(&name_buf, "db.{s}.hdr", .{name}), .{});
    defer hdr_file.close(io);

    const n_records = (try ids_file.stat(io)).size / 4;
    const bufs = try gpa.alloc(u8, 3 << 20);
    defer gpa.free(bufs);
    var ids_reader = ids_file.reader(io, bufs[0 .. 1 << 20]);
    var hdroff_reader = hdroff_file.reader(io, bufs[1 << 20 .. 2 << 20]);
    var hdr_reader = hdr_file.reader(io, bufs[2 << 20 ..]);
    const ids_r = &ids_reader.interface;
    const hdroff_r = &hdroff_reader.interface;
    const hdr_r = &hdr_reader.interface;

    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    var prev = try hdroff_r.takeInt(u64, .little);
    for (0..n_records) |_| {
        const id = try ids_r.takeInt(u32, .little);
        const next = try hdroff_r.takeInt(u64, .little);
        try out.writeByte('>');
        try hdr_r.streamExact64(out, next - prev);
        try out.writeByte('\n');
        prev = next;

        const start = off.u64At(id);
        const end = off.u64At(@as(usize, id) + 1);
        const codes = res.bytes[start..end];
        try text.resize(gpa, codes.len);
        for (codes, text.items) |c, *t| t.* = alphabet.decode(c);
        try out.writeAll(text.items);
        try out.writeByte('\n');
    }
}
