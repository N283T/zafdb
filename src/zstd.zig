//! Zstandard compression (via `libzstd` loaded at runtime) and decompression
//! (via `libzstd` when available, falling back to Zig's pure `std.compress.zstd`).
//!
//! Search order for `libzstd`:
//!   1. `$ZAFDB_LIBZSTD`
//!   2. Standard library names / Homebrew / `/usr/local` / `~/.nix-profile`
//!   3. Prefix relative to `zstd` found in `$PATH` (`realpath` → `../lib/libzstd*`)
//!   4. `/nix/store/*-zstd-*/lib/libzstd*` (skipping `.drv`)

const std = @import("std");
const builtin = @import("builtin");

const FnCompressBound = *const fn (usize) callconv(.c) usize;
const FnIsError = *const fn (usize) callconv(.c) c_uint;
const FnCreateCCtx = *const fn () callconv(.c) ?*anyopaque;
const FnFreeCCtx = *const fn (*anyopaque) callconv(.c) usize;
const FnCompressCCtx = *const fn (*anyopaque, [*]u8, usize, [*]const u8, usize, c_int) callconv(.c) usize;
const FnCreateDCtx = *const fn () callconv(.c) ?*anyopaque;
const FnFreeDCtx = *const fn (*anyopaque) callconv(.c) usize;
const FnDecompressDCtx = *const fn (*anyopaque, [*]u8, usize, [*]const u8, usize) callconv(.c) usize;

const Lib = struct {
    handle: *anyopaque,
    compressBound: FnCompressBound,
    isError: FnIsError,
    createCCtx: FnCreateCCtx,
    freeCCtx: FnFreeCCtx,
    compressCCtx: FnCompressCCtx,
    createDCtx: FnCreateDCtx,
    freeDCtx: FnFreeDCtx,
    decompressDCtx: FnDecompressDCtx,
};

var lib_init_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=loading, 2=done
var lib_state: ?Lib = null;

fn loadFrom(path: [*:0]const u8) ?*anyopaque {
    return std.c.dlopen(path, .{ .LAZY = true });
}

fn sym(comptime T: type, handle: *anyopaque, name: [*:0]const u8) ?T {
    const p = std.c.dlsym(handle, name) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn platformLibNames() []const []const u8 {
    return if (builtin.os.tag == .macos)
        &.{ "libzstd.dylib", "libzstd.1.dylib" }
    else
        &.{ "libzstd.so.1", "libzstd.so" };
}

fn tryLoadPrefix(prefix: []const u8) ?*anyopaque {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    for (platformLibNames()) |lib_name| {
        if (std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/lib/{s}", .{ prefix, lib_name })) |p| {
            path_buf[p.len] = 0;
            if (loadFrom(@ptrCast(p.ptr))) |h| return h;
        } else |_| {}
    }
    return null;
}

extern "c" fn realpath(file_name: [*:0]const u8, resolved_name: [*]u8) ?[*:0]u8;

fn tryLoadFromPathZstd() ?*anyopaque {
    const path_env_ptr = std.c.getenv("PATH") orelse return null;
    const path_env = std.mem.span(path_env_ptr);
    var cand_buf: [std.fs.max_path_bytes]u8 = undefined;
    var real_buf: [std.fs.max_path_bytes]u8 = undefined;
    var it = std.mem.splitScalar(u8, path_env, ':');
    while (it.next()) |dir| {
        if (dir.len == 0) continue;
        const cand = std.fmt.bufPrint(cand_buf[0 .. cand_buf.len - 1], "{s}/zstd", .{dir}) catch continue;
        cand_buf[cand.len] = 0;
        const resolved_ptr = realpath(@ptrCast(cand.ptr), &real_buf) orelse continue;
        const resolved = std.mem.span(resolved_ptr);
        const bin_dir = std.fs.path.dirname(resolved) orelse continue;
        const prefix = std.fs.path.dirname(bin_dir) orelse continue;
        if (tryLoadPrefix(prefix)) |h| return h;
    }
    return null;
}

fn tryLoadFromNixStore() ?*anyopaque {
    const dir = std.c.opendir("/nix/store") orelse return null;
    defer _ = std.c.closedir(dir);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    while (std.c.readdir(dir)) |entry| {
        const name = std.mem.sliceTo(&entry.name, 0);
        if (std.mem.endsWith(u8, name, ".drv")) continue;
        if (std.mem.indexOf(u8, name, "-zstd-") == null) continue;
        const prefix = std.fmt.bufPrint(&path_buf, "/nix/store/{s}", .{name}) catch continue;
        if (tryLoadPrefix(prefix)) |h| return h;
    }
    return null;
}

fn initLib() void {
    var handle: ?*anyopaque = null;
    if (std.c.getenv("ZAFDB_LIBZSTD")) |env| {
        handle = loadFrom(env);
    }
    if (handle == null) {
        const candidates: []const [*:0]const u8 = if (builtin.os.tag == .macos) &.{
            "libzstd.dylib",
            "libzstd.1.dylib",
            "/opt/homebrew/lib/libzstd.dylib",
            "/usr/local/lib/libzstd.dylib",
        } else &.{
            "libzstd.so.1",
            "libzstd.so",
        };
        for (candidates) |c| {
            handle = loadFrom(c);
            if (handle != null) break;
        }
        if (handle == null) {
            if (std.c.getenv("HOME")) |home_ptr| {
                var path_buf: [512]u8 = undefined;
                const home = std.mem.span(home_ptr);
                const suffix = if (builtin.os.tag == .macos) "/.nix-profile/lib/libzstd.dylib" else "/.nix-profile/lib/libzstd.so.1";
                if (std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}{s}", .{ home, suffix })) |p| {
                    path_buf[p.len] = 0;
                    handle = loadFrom(@ptrCast(p.ptr));
                } else |_| {}
            }
        }
        if (handle == null) handle = tryLoadFromPathZstd();
        if (handle == null) handle = tryLoadFromNixStore();
    }
    const h = handle orelse return;
    lib_state = .{
        .handle = h,
        .compressBound = sym(FnCompressBound, h, "ZSTD_compressBound") orelse return,
        .isError = sym(FnIsError, h, "ZSTD_isError") orelse return,
        .createCCtx = sym(FnCreateCCtx, h, "ZSTD_createCCtx") orelse return,
        .freeCCtx = sym(FnFreeCCtx, h, "ZSTD_freeCCtx") orelse return,
        .compressCCtx = sym(FnCompressCCtx, h, "ZSTD_compressCCtx") orelse return,
        .createDCtx = sym(FnCreateDCtx, h, "ZSTD_createDCtx") orelse return,
        .freeDCtx = sym(FnFreeDCtx, h, "ZSTD_freeDCtx") orelse return,
        .decompressDCtx = sym(FnDecompressDCtx, h, "ZSTD_decompressDCtx") orelse return,
    };
}

fn getLib() ?*const Lib {
    if (lib_init_state.load(.acquire) != 2) {
        if (lib_init_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
            initLib();
            lib_init_state.store(2, .release);
        } else {
            while (lib_init_state.load(.acquire) != 2) std.atomic.spinLoopHint();
        }
    }
    if (lib_state) |*l| return l;
    return null;
}

pub fn hasCompressor() bool {
    return getLib() != null;
}

pub fn compressBound(src_len: usize) usize {
    if (getLib()) |l| return l.compressBound(src_len);
    return src_len + (src_len >> 8) + 128;
}

pub const CCtx = struct {
    ptr: *anyopaque,
    lib: *const Lib,

    pub fn init() !CCtx {
        const l = getLib() orelse return error.ZstdUnavailable;
        const p = l.createCCtx() orelse return error.OutOfMemory;
        return .{ .ptr = p, .lib = l };
    }

    pub fn deinit(self: *CCtx) void {
        _ = self.lib.freeCCtx(self.ptr);
    }

    pub fn compress(self: *CCtx, dst: []u8, src: []const u8, level: c_int) ![]u8 {
        const n = self.lib.compressCCtx(self.ptr, dst.ptr, dst.len, src.ptr, src.len, level);
        if (self.lib.isError(n) != 0) return error.ZstdCompressFailed;
        return dst[0..n];
    }
};

pub const DCtx = struct {
    ptr: ?*anyopaque,
    lib: ?*const Lib,
    /// Lazily allocated 16 MiB indirect buffer for Zig's pure `std.compress.zstd`
    /// fallback (2× window_len so `rebase` runs once per 8 MiB instead of per 128 KB).
    fallback_buf: []u8 = &.{},

    pub fn init() DCtx {
        if (getLib()) |l| {
            if (l.createDCtx()) |p| return .{ .ptr = p, .lib = l };
        }
        return .{ .ptr = null, .lib = null };
    }

    pub fn deinit(self: *DCtx) void {
        if (self.ptr) |p| _ = self.lib.?.freeDCtx(p);
        if (self.fallback_buf.len > 0) std.heap.page_allocator.free(self.fallback_buf);
    }

    /// Decompress a single zstd frame into `dst`, verifying exact length match.
    /// Uses `libzstd` when available, otherwise Zig's pure `std.compress.zstd`.
    pub fn decompressExact(self: *DCtx, dst: []u8, src: []const u8) !void {
        if (self.ptr) |p| {
            const n = self.lib.?.decompressDCtx(p, dst.ptr, dst.len, src.ptr, src.len);
            if (self.lib.?.isError(n) != 0 or n != dst.len) return error.ZstdDecompressFailed;
            return;
        }
        if (self.fallback_buf.len == 0) {
            self.fallback_buf = try std.heap.page_allocator.alloc(u8, 2 * std.compress.zstd.default_window_len);
        }
        var in_reader = std.Io.Reader.fixed(src);
        var dec = std.compress.zstd.Decompress.init(&in_reader, self.fallback_buf, .{
            .verify_checksum = false,
            .window_len = std.compress.zstd.default_window_len,
        });
        dec.reader.readSliceAll(dst) catch return error.ZstdDecompressFailed;
    }
};

test "zstd roundtrip if libzstd available" {
    if (!hasCompressor()) return error.SkipZigTest;
    var cctx = try CCtx.init();
    defer cctx.deinit();
    var dctx = DCtx.init();
    defer dctx.deinit();

    var input: [2000]u8 = undefined;
    const motif = "ACDEFGHIKLMNPQRSTVWY";
    for (0..100) |k| @memcpy(input[k * motif.len ..][0..motif.len], motif);
    const bound = compressBound(input.len);
    const comp_buf = try std.testing.allocator.alloc(u8, bound);
    defer std.testing.allocator.free(comp_buf);
    const comp = try cctx.compress(comp_buf, &input, 1);
    try std.testing.expect(comp.len < input.len);

    const out = try std.testing.allocator.alloc(u8, input.len);
    defer std.testing.allocator.free(out);
    try dctx.decompressExact(out, comp);
    try std.testing.expectEqualStrings(&input, out);

    // Also verify the pure-Zig fallback produces identical bytes.
    var fallback: DCtx = .{ .ptr = null, .lib = null };
    defer fallback.deinit();
    @memset(out, 0);
    try fallback.decompressExact(out, comp);
    try std.testing.expectEqualStrings(&input, out);
}
