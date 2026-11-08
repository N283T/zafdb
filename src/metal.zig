//! Minimal Metal compute bindings through the Objective-C runtime (macOS).
//!
//! Only what the MSV kernel needs: compile a library from source, build a
//! pipeline, wrap host memory in shared buffers, dispatch and wait.

const std = @import("std");

pub const Id = ?*anyopaque;
const Sel = ?*anyopaque;

extern "c" fn objc_getClass(name: [*:0]const u8) Id;
extern "c" fn sel_registerName(name: [*:0]const u8) Sel;
extern "c" fn objc_msgSend() void;
extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;
extern "c" fn MTLCreateSystemDefaultDevice() Id;

pub const Size = extern struct { width: usize, height: usize, depth: usize };

fn sel(name: [*:0]const u8) Sel {
    return sel_registerName(name);
}

/// objc_msgSend cast to `fn (Id, Sel, Args...) R`.
fn send(comptime Fn: type) *const Fn {
    return @ptrCast(&objc_msgSend);
}

const FnId = fn (Id, Sel) callconv(.c) Id;
const FnIdId = fn (Id, Sel, Id) callconv(.c) Id;
const FnIdCstr = fn (Id, Sel, [*:0]const u8) callconv(.c) Id;
const FnCstr = fn (Id, Sel) callconv(.c) ?[*:0]const u8;
const FnLibrary = fn (Id, Sel, Id, Id, *Id) callconv(.c) Id;
const FnPipeline = fn (Id, Sel, Id, *Id) callconv(.c) Id;
const FnBufferNoCopy = fn (Id, Sel, ?*anyopaque, usize, usize, Id) callconv(.c) Id;
const FnBufferLength = fn (Id, Sel, usize, usize) callconv(.c) Id;
const FnContents = fn (Id, Sel) callconv(.c) ?*anyopaque;
const FnVoid = fn (Id, Sel) callconv(.c) void;
const FnSetPipeline = fn (Id, Sel, Id) callconv(.c) void;
const FnSetBuffer = fn (Id, Sel, Id, usize, usize) callconv(.c) void;
const FnSetBytes = fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void;
const FnDispatch = fn (Id, Sel, Size, Size) callconv(.c) void;
const FnUsize = fn (Id, Sel) callconv(.c) usize;
const FnIsize = fn (Id, Sel) callconv(.c) isize;

pub const Error = error{ NoMetalDevice, CompileFailed, PipelineFailed, BufferFailed, CommandFailed };

pub fn release(obj: Id) void {
    if (obj != null) send(FnVoid)(obj, sel("release"));
}

fn describe(err: Id) [*:0]const u8 {
    if (err == null) return "unknown error";
    const desc = send(FnId)(err, sel("localizedDescription"));
    return send(FnCstr)(desc, sel("UTF8String")) orelse "unknown error";
}

pub const Device = struct {
    device: Id,
    queue: Id,

    pub fn init() Error!Device {
        const device = MTLCreateSystemDefaultDevice() orelse return error.NoMetalDevice;
        const queue = send(FnId)(device, sel("newCommandQueue"));
        return .{ .device = device, .queue = queue };
    }

    pub fn deinit(self: *Device) void {
        release(self.queue);
        release(self.device);
    }

    pub fn name(self: *const Device) [*:0]const u8 {
        const n = send(FnId)(self.device, sel("name"));
        return send(FnCstr)(n, sel("UTF8String")) orelse "?";
    }

    /// Compile `source` and return a pipeline for kernel `entry`.
    pub fn pipeline(self: *const Device, source: [:0]const u8, entry: [:0]const u8, log: *std.Io.Writer) !Pipeline {
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);
        const NSString = objc_getClass("NSString");
        const src = send(FnIdCstr)(NSString, sel("stringWithUTF8String:"), source.ptr);
        var err: Id = null;
        const lib = send(FnLibrary)(self.device, sel("newLibraryWithSource:options:error:"), src, null, &err);
        if (lib == null) {
            try log.print("metal: compile failed: {s}\n", .{describe(err)});
            return error.CompileFailed;
        }
        defer release(lib);
        const fname = send(FnIdCstr)(NSString, sel("stringWithUTF8String:"), entry.ptr);
        const func = send(FnIdId)(lib, sel("newFunctionWithName:"), fname);
        if (func == null) return error.CompileFailed;
        defer release(func);
        err = null;
        const pso = send(FnPipeline)(self.device, sel("newComputePipelineStateWithFunction:error:"), func, &err);
        if (pso == null) {
            try log.print("metal: pipeline failed: {s}\n", .{describe(err)});
            return error.PipelineFailed;
        }
        return .{
            .pso = pso,
            .max_threads = send(FnUsize)(pso, sel("maxTotalThreadsPerThreadgroup")),
            .simd_width = send(FnUsize)(pso, sel("threadExecutionWidth")),
        };
    }

    /// Wrap page-aligned host memory without copying (shared storage).
    pub fn wrap(self: *const Device, bytes: []align(std.heap.page_size_min) u8) Error!Buffer {
        const len = std.mem.alignForward(usize, @max(bytes.len, 1), std.heap.pageSize());
        const buf = send(FnBufferNoCopy)(self.device, sel("newBufferWithBytesNoCopy:length:options:deallocator:"), bytes.ptr, len, 0, null);
        if (buf == null) return error.BufferFailed;
        return .{ .buf = buf };
    }

    /// A new shared buffer of `len` bytes.
    pub fn buffer(self: *const Device, len: usize) Error!Buffer {
        const buf = send(FnBufferLength)(self.device, sel("newBufferWithLength:options:"), @max(len, 1), 0);
        if (buf == null) return error.BufferFailed;
        return .{ .buf = buf };
    }
};

pub const Pipeline = struct {
    pso: Id,
    max_threads: usize,
    simd_width: usize,

    pub fn deinit(self: *Pipeline) void {
        release(self.pso);
    }
};

pub const Buffer = struct {
    buf: Id,

    pub fn deinit(self: *Buffer) void {
        release(self.buf);
    }

    pub fn contents(self: *const Buffer) [*]u8 {
        return @ptrCast(send(FnContents)(self.buf, sel("contents")).?);
    }
};

pub const Arg = union(enum) {
    buffer: *const Buffer,
    buffer_at: struct { buf: *const Buffer, offset: usize },
    bytes: []const u8,
};

pub const Dispatch = struct {
    pipeline: *const Pipeline,
    args: []const Arg,
    groups: usize,
    threads_per_group: usize,
};

/// Encode each dispatch in its own command buffer, commit them all, then
/// wait for the last (the queue runs them in order). Keeping each command
/// buffer short avoids the window server's watchdog, which aborts long GPU
/// work on the display GPU ("Impacting Interactivity").
pub fn runAll(dev: *const Device, dispatches: []const Dispatch, log: *std.Io.Writer) !void {
    const pool = objc_autoreleasePoolPush();
    defer objc_autoreleasePoolPop(pool);
    var cbs: [4096]Id = undefined;
    if (dispatches.len > cbs.len) return error.CommandFailed;
    for (dispatches, 0..) |d, k| {
        const cb = send(FnId)(dev.queue, sel("commandBuffer"));
        const enc = send(FnId)(cb, sel("computeCommandEncoder"));
        send(FnSetPipeline)(enc, sel("setComputePipelineState:"), d.pipeline.pso);
        for (d.args, 0..) |a, i| switch (a) {
            .buffer => |b| send(FnSetBuffer)(enc, sel("setBuffer:offset:atIndex:"), b.buf, 0, i),
            .buffer_at => |b| send(FnSetBuffer)(enc, sel("setBuffer:offset:atIndex:"), b.buf.buf, b.offset, i),
            .bytes => |b| send(FnSetBytes)(enc, sel("setBytes:length:atIndex:"), b.ptr, b.len, i),
        };
        send(FnDispatch)(enc, sel("dispatchThreadgroups:threadsPerThreadgroup:"), .{ .width = d.groups, .height = 1, .depth = 1 }, .{ .width = d.threads_per_group, .height = 1, .depth = 1 });
        send(FnVoid)(enc, sel("endEncoding"));
        send(FnVoid)(cb, sel("commit"));
        cbs[k] = cb;
    }
    if (dispatches.len == 0) return;
    send(FnVoid)(cbs[dispatches.len - 1], sel("waitUntilCompleted"));
    for (cbs[0..dispatches.len]) |cb| {
        send(FnVoid)(cb, sel("waitUntilCompleted"));
        // MTLCommandBufferStatusCompleted = 4, Error = 5.
        if (send(FnIsize)(cb, sel("status")) != 4) {
            try log.print("metal: command failed: {s}\n", .{describe(send(FnId)(cb, sel("error")))});
            try log.flush();
            return error.CommandFailed;
        }
    }
}
