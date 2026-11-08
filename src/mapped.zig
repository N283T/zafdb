//! Read-only memory-mapped files.

const std = @import("std");
const Io = std.Io;

pub const Mapped = struct {
    bytes: []align(std.heap.page_size_min) const u8,

    pub fn open(io: Io, dir: Io.Dir, name: []const u8) !Mapped {
        const file = try dir.openFile(io, name, .{});
        defer file.close(io);
        const size = (try file.stat(io)).size;
        if (size == 0) return .{ .bytes = &.{} };
        const bytes = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, file.handle, 0);
        return .{ .bytes = bytes };
    }

    pub fn close(self: Mapped) void {
        if (self.bytes.len > 0) std.posix.munmap(self.bytes);
    }

    pub fn u64At(self: Mapped, i: usize) u64 {
        return std.mem.readInt(u64, self.bytes[i * 8 ..][0..8], .little);
    }
};
