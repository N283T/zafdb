// Adapted from zprop/src/cuda.zig (N283T/zprop).
//! Self-contained NVIDIA CUDA Driver + NVRTC backend for zafdb loaded via
//! `dlopen` at runtime. Requires no CUDA SDK or `nvcc` at build time.
//! Mirrors `metal.zig`'s minimal API (`Device`, `Pipeline`, `Buffer`, `Arg`,
//! `Dispatch`, `runAll`).

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
const CUfunction = *anyopaque;
const CUstream = *anyopaque;
const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const Runtime = struct {
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuFuncGetAttribute: *const fn (*c_int, c_int, CUfunction) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemAllocHost: ?*const fn (*?*anyopaque, usize) callconv(.c) CUresult,
    cuMemFreeHost: ?*const fn (*anyopaque) callconv(.c) CUresult,
    cuMemHostRegister: ?*const fn (*anyopaque, usize, c_uint) callconv(.c) CUresult,
    cuMemHostUnregister: ?*const fn (*anyopaque) callconv(.c) CUresult,
    cuMemsetD8Async: *const fn (CUdeviceptr, u8, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyHtoDAsync: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoHAsync: *const fn (*anyopaque, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoH: *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0);

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadNow() ?Runtime {
    // Preload WSL2 DXCore dependency so binaries linked against non-system
    // glibc (e.g. Nix) can dlopen /usr/lib/wsl/lib/libcuda.so.1.
    _ = std.c.dlopen("/usr/lib/wsl/lib/libdxcore.so", .{ .LAZY = true, .GLOBAL = true });
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuFuncGetAttribute = sym(@FieldType(Runtime, "cuFuncGetAttribute"), cu, "cuFuncGetAttribute") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemAllocHost = sym(*const fn (*?*anyopaque, usize) callconv(.c) CUresult, cu, "cuMemAllocHost_v2"),
        .cuMemFreeHost = sym(*const fn (*anyopaque) callconv(.c) CUresult, cu, "cuMemFreeHost"),
        .cuMemHostRegister = sym(*const fn (*anyopaque, usize, c_uint) callconv(.c) CUresult, cu, "cuMemHostRegister_v2"),
        .cuMemHostUnregister = sym(*const fn (*anyopaque) callconv(.c) CUresult, cu, "cuMemHostUnregister"),
        .cuMemsetD8Async = sym(@FieldType(Runtime, "cuMemsetD8Async"), cu, "cuMemsetD8Async") orelse return null,
        .cuMemcpyHtoDAsync = sym(@FieldType(Runtime, "cuMemcpyHtoDAsync"), cu, "cuMemcpyHtoDAsync_v2") orelse return null,
        .cuMemcpyDtoHAsync = sym(@FieldType(Runtime, "cuMemcpyDtoHAsync"), cu, "cuMemcpyDtoHAsync_v2") orelse return null,
        .cuMemcpyDtoH = sym(@FieldType(Runtime, "cuMemcpyDtoH"), cu, "cuMemcpyDtoH_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

pub const Error = error{ NoMetalDevice, CompileFailed, PipelineFailed, BufferFailed, CommandFailed };

pub const Device = struct {
    dev: CUdevice,
    cu_ctx: CUcontext,
    stream: CUstream,
    sm_count: usize,
    cc_major: c_int,
    cc_minor: c_int,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn init() Error!Device {
        if (comptime !enabled) return error.NoMetalDevice;
        const r = load() orelse return error.NoMetalDevice;
        if (r.cuInit(0) != CU_SUCCESS) return error.NoMetalDevice;
        var count: c_int = 0;
        if (r.cuDeviceGetCount(&count) != CU_SUCCESS or count <= 0) return error.NoMetalDevice;
        var dev: CUdevice = 0;
        if (r.cuDeviceGet(&dev, 0) != CU_SUCCESS) return error.NoMetalDevice;
        var cu_ctx: ?CUcontext = null;
        if (r.cuDevicePrimaryCtxRetain(&cu_ctx, dev) != CU_SUCCESS or cu_ctx == null) return error.NoMetalDevice;
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);
        if (r.cuCtxSetCurrent(cu_ctx) != CU_SUCCESS) return error.NoMetalDevice;
        var sm_count: c_int = 1;
        _ = r.cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        var stream: ?CUstream = null;
        if (r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CU_SUCCESS or stream == null) return error.NoMetalDevice;
        var self: Device = .{
            .dev = dev,
            .cu_ctx = cu_ctx.?,
            .stream = stream.?,
            .sm_count = @intCast(@max(sm_count, 1)),
            .cc_major = cc_major,
            .cc_minor = cc_minor,
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const label = std.fmt.bufPrint(&self.name_buf, "{s} (CUDA sm_{d}{d})", .{ gpu_name, cc_major, cc_minor }) catch gpu_name;
        self.name_len = label.len;
        return self;
    }

    pub fn deinit(self: *Device) void {
        if (comptime !enabled) return;
        const r = rt();
        _ = r.cuStreamSynchronize(self.stream);
        _ = r.cuStreamDestroy(self.stream);
        _ = r.cuDevicePrimaryCtxRelease(self.dev);
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn pipeline(self: *const Device, source: [:0]const u8, entry: [:0]const u8, log: *Io.Writer) !Pipeline {
        if (comptime !enabled) return error.NoMetalDevice;
        const r = rt();
        const gpa = std.heap.smp_allocator;
        const ptx = try compilePtx(r, gpa, source, self.cc_major, self.cc_minor, log);
        defer gpa.free(ptx);
        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        const mres = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (mres != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            try log.print("cuda: PTX load failed ({s}): {s}\n", .{ cuErrText(mres), std.mem.sliceTo(err_log[0..log_len], 0) });
            return error.CompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);
        var func: ?CUfunction = null;
        const fres = r.cuModuleGetFunction(&func, module.?, entry.ptr);
        if (fres != CU_SUCCESS or func == null) {
            try log.print("cuda: kernel '{s}' not found: {s}\n", .{ entry, cuErrText(fres) });
            return error.PipelineFailed;
        }
        var max_threads: c_int = 1024;
        _ = r.cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func.?);
        return .{ .module = module.?, .func = func.?, .max_threads = @intCast(@max(max_threads, 1)), .simd_width = 32 };
    }

    pub fn wrap(_: *const Device, bytes: []align(std.heap.page_size_min) u8) Error!Buffer {
        if (comptime !enabled) return error.NoMetalDevice;
        const n = @max(bytes.len, 16);
        var dptr: CUdeviceptr = 0;
        if (rt().cuMemAlloc(&dptr, n) != CU_SUCCESS) return error.BufferFailed;
        return .{ .dev_ptr = dptr, .host_ptr = bytes.ptr, .len = n, .host_kind = .borrowed };
    }

    pub fn devBuffer(_: *const Device, len: usize) Error!Buffer {
        if (comptime !enabled) return error.NoMetalDevice;
        const n = @max(len, 16);
        var dptr: CUdeviceptr = 0;
        if (rt().cuMemAlloc(&dptr, n) != CU_SUCCESS) return error.BufferFailed;
        return .{ .dev_ptr = dptr, .host_ptr = undefined, .len = n, .host_kind = .none };
    }

    pub fn buffer(_: *const Device, len: usize) Error!Buffer {
        if (comptime !enabled) return error.NoMetalDevice;
        const n = @max(len, 16);
        const r = rt();
        var host_ptr: [*]u8 = undefined;
        var host_kind: Buffer.HostKind = .heap;
        if (r.cuMemAllocHost != null and r.cuMemFreeHost != null) {
            var hp: ?*anyopaque = null;
            if (r.cuMemAllocHost.?(&hp, n) == CU_SUCCESS and hp != null) {
                host_ptr = @ptrCast(hp.?);
                host_kind = .pinned;
            }
        }
        if (host_kind == .heap) {
            const mem = std.heap.smp_allocator.alignedAlloc(u8, .@"64", n) catch return error.BufferFailed;
            host_ptr = mem.ptr;
        }
        errdefer switch (host_kind) {
            .pinned => _ = r.cuMemFreeHost.?(host_ptr),
            .heap => {
                const aligned: [*]align(64) u8 = @alignCast(host_ptr);
                std.heap.smp_allocator.free(aligned[0..n]);
            },
            .borrowed, .none => {},
        };
        var dptr: CUdeviceptr = 0;
        if (r.cuMemAlloc(&dptr, n) != CU_SUCCESS) return error.BufferFailed;
        return .{ .dev_ptr = dptr, .host_ptr = host_ptr, .len = n, .host_kind = host_kind };
    }

    pub fn registerHost(_: *const Device, ptr: [*]u8, len: usize) bool {
        if (comptime !enabled) return false;
        const f = rt().cuMemHostRegister orelse return false;
        return f(ptr, len, 0) == CU_SUCCESS;
    }

    pub fn unregisterHost(_: *const Device, ptr: [*]u8) void {
        if (comptime !enabled) return;
        const f = rt().cuMemHostUnregister orelse return;
        _ = f(ptr);
    }

    pub fn upload(self: *const Device, b: *const Buffer, byte_len: usize) Error!void {
        if (comptime !enabled) return error.NoMetalDevice;
        const n = @min(byte_len, b.len);
        if (n == 0) return;
        if (rt().cuMemcpyHtoDAsync(b.dev_ptr, b.host_ptr, n, self.stream) != CU_SUCCESS) return error.CommandFailed;
    }

    pub fn uploadFrom(self: *const Device, b: *const Buffer, src: [*]const u8, byte_len: usize) Error!void {
        if (comptime !enabled) return error.NoMetalDevice;
        const n = @min(byte_len, b.len);
        if (n == 0) return;
        if (rt().cuMemcpyHtoDAsync(b.dev_ptr, src, n, self.stream) != CU_SUCCESS) return error.CommandFailed;
    }

    pub fn memsetAsync(self: *const Device, b: *const Buffer, val: u8, byte_len: usize) Error!void {
        if (comptime !enabled) return error.NoMetalDevice;
        const n = @min(byte_len, b.len);
        if (n == 0) return;
        if (rt().cuMemsetD8Async(b.dev_ptr, val, n, self.stream) != CU_SUCCESS) return error.CommandFailed;
    }

    pub fn download(self: *const Device, b: *const Buffer, byte_len: usize) Error!void {
        if (comptime !enabled) return error.NoMetalDevice;
        const n = @min(byte_len, b.len);
        if (n == 0) return;
        const r = rt();
        if (r.cuMemcpyDtoHAsync(b.host_ptr, b.dev_ptr, n, self.stream) != CU_SUCCESS) return error.CommandFailed;
        if (r.cuStreamSynchronize(self.stream) != CU_SUCCESS) return error.CommandFailed;
    }

    pub fn downloadAsync(self: *const Device, b: *const Buffer, byte_len: usize) Error!void {
        if (comptime !enabled) return error.NoMetalDevice;
        const n = @min(byte_len, b.len);
        if (n == 0) return;
        if (rt().cuMemcpyDtoHAsync(b.host_ptr, b.dev_ptr, n, self.stream) != CU_SUCCESS) return error.CommandFailed;
    }

    pub fn sync(self: *const Device) Error!void {
        if (comptime !enabled) return error.NoMetalDevice;
        if (rt().cuStreamSynchronize(self.stream) != CU_SUCCESS) return error.CommandFailed;
    }
};

pub const Pipeline = struct {
    module: CUmodule,
    func: CUfunction,
    max_threads: usize,
    simd_width: usize,

    pub fn deinit(self: *Pipeline) void {
        if (comptime !enabled) return;
        _ = rt().cuModuleUnload(self.module);
    }
};

pub const Buffer = struct {
    pub const HostKind = enum { none, borrowed, heap, pinned };

    dev_ptr: CUdeviceptr,
    host_ptr: [*]u8,
    len: usize,
    host_kind: HostKind,

    pub fn deinit(self: *Buffer) void {
        if (comptime !enabled) return;
        const r = rt();
        _ = r.cuMemFree(self.dev_ptr);
        switch (self.host_kind) {
            .pinned => _ = r.cuMemFreeHost.?(self.host_ptr),
            .heap => {
                const aligned: [*]align(64) u8 = @alignCast(self.host_ptr);
                std.heap.smp_allocator.free(aligned[0..self.len]);
            },
            .borrowed, .none => {},
        }
    }

    pub fn contents(self: *const Buffer) [*]u8 {
        return self.host_ptr;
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

pub fn runAll(dev: *const Device, dispatches: []const Dispatch, log: *Io.Writer) !void {
    if (comptime !enabled) return error.NoMetalDevice;
    if (dispatches.len == 0) return;
    const r = rt();

    for (dispatches) |d| {
        var slots: [16][64]u8 align(16) = undefined;
        var ptrs: [16]?*anyopaque = undefined;
        for (d.args, 0..) |a, i| {
            switch (a) {
                .buffer => |b| {
                    const ptr: u64 = b.dev_ptr;
                    @memcpy(slots[i][0..@sizeOf(u64)], std.mem.asBytes(&ptr));
                },
                .buffer_at => |ba| {
                    const ptr: u64 = ba.buf.dev_ptr + ba.offset;
                    @memcpy(slots[i][0..@sizeOf(u64)], std.mem.asBytes(&ptr));
                },
                .bytes => |bytes| {
                    std.debug.assert(bytes.len <= 64);
                    @memcpy(slots[i][0..bytes.len], bytes);
                },
            }
            ptrs[i] = &slots[i];
        }
        const res = r.cuLaunchKernel(
            d.pipeline.func,
            @intCast(d.groups),
            1,
            1,
            @intCast(d.threads_per_group),
            1,
            1,
            0,
            dev.stream,
            &ptrs,
            null,
        );
        if (res != CU_SUCCESS) {
            try log.print("cuda: cuLaunchKernel failed: {s}\n", .{cuErrText(res)});
            return error.CommandFailed;
        }
    }
}

fn compilePtx(r: *const Runtime, gpa: std.mem.Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int, log: *Io.Writer) ![:0]u8 {
    var nvrtc_maj: c_int = 0;
    var nvrtc_min: c_int = 0;
    if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);
    var cache_dir_buf: [512]u8 = undefined;
    var cache_path_buf: [640]u8 = undefined;
    var cache_dir: ?[:0]const u8 = null;
    var cache_path: ?[:0]const u8 = null;
    var hasher = std.hash.Wyhash.init(0);
    hasher.update(source);
    hasher.update(std.mem.asBytes(&cc_major));
    hasher.update(std.mem.asBytes(&cc_minor));
    hasher.update(std.mem.asBytes(&nvrtc_maj));
    hasher.update(std.mem.asBytes(&nvrtc_min));
    const h = hasher.final();
    const dir_slice: ?[]const u8 = blk: {
        if (std.c.getenv("XDG_CACHE_HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zafdb\x00", .{s}) catch null;
        }
        if (std.c.getenv("HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zafdb\x00", .{s}) catch null;
        }
        break :blk null;
    };
    if (dir_slice) |ds| {
        cache_dir = ds[0 .. ds.len - 1 :0];
        if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
            cache_path = ps[0 .. ps.len - 1 :0];
            if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
        } else |_| {}
    }

    var arch_buf: [48]u8 = @splat(0);
    const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
    const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
    const attempts = [_][1][*:0]const u8{ .{arch_flag}, .{"--gpu-architecture=compute_80"} };
    for (attempts, 0..) |flags, idx| {
        var prog: ?nvrtcProgram = null;
        if (r.nvrtcCreateProgram(&prog, source.ptr, "zafdb.cu", 0, null, null) != NVRTC_SUCCESS or prog == null) return error.CompileFailed;
        defer _ = r.nvrtcDestroyProgram(&prog);
        var fp = [_][*:0]const u8{flags[0]};
        const comp = r.nvrtcCompileProgram(prog.?, 1, &fp);
        if (comp != NVRTC_SUCCESS) {
            if (idx == 0 and comp == 5) continue;
            var log_sz: usize = 0;
            _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
            const lb = gpa.alloc(u8, @max(log_sz, 1)) catch return error.CompileFailed;
            defer gpa.free(lb);
            if (log_sz > 0) _ = r.nvrtcGetProgramLog(prog.?, lb.ptr);
            try log.print("cuda: compile failed: {s}\n", .{if (log_sz > 0) std.mem.sliceTo(lb[0..log_sz], 0) else std.mem.span(r.nvrtcGetErrorString(comp))});
            return error.CompileFailed;
        }
        var ptx_sz: usize = 0;
        if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) return error.CompileFailed;
        const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch return error.CompileFailed;
        errdefer gpa.free(ptx);
        if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) return error.CompileFailed;
        if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
        return ptx;
    }
    unreachable;
}

fn readCachedPtx(gpa: std.mem.Allocator, path: [:0]const u8) ?[:0]u8 {
    const S = struct {
        extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
        extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
        extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
    };
    const fd = S.open(path.ptr, 0);
    if (fd < 0) return null;
    defer _ = S.close(fd);
    const end = S.lseek(fd, 0, 2);
    if (end <= 0 or end > 16 * 1024 * 1024) return null;
    if (S.lseek(fd, 0, 0) != 0) return null;
    const sz: usize = @intCast(end);
    const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
    var off: usize = 0;
    while (off < sz) {
        const n = S.read(fd, buf.ptr + off, sz - off);
        if (n <= 0) {
            gpa.free(buf);
            return null;
        }
        off += @intCast(n);
    }
    return buf;
}

fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
    const S = struct {
        extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
        extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
        extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
        extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
        extern "c" fn unlink(p: [*:0]const u8) c_int;
        extern "c" fn getpid() c_int;
    };
    var parent_buf: [512]u8 = undefined;
    if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
        if (slash < parent_buf.len) {
            @memcpy(parent_buf[0..slash], dir[0..slash]);
            parent_buf[slash] = 0;
            _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
        }
    };
    _ = S.mkdir(dir.ptr, 0o755);
    var tmp_buf: [700]u8 = undefined;
    const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
    const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
    const fd = S.open(tmp_z.ptr, 577, 0o644);
    if (fd < 0) return;
    var off: usize = 0;
    var ok = true;
    while (off < ptx.len) {
        const n = S.write(fd, ptx.ptr + off, ptx.len - off);
        if (n <= 0) {
            ok = false;
            break;
        }
        off += @intCast(n);
    }
    _ = S.close(fd);
    if (ok) {
        if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
    } else {
        _ = S.unlink(tmp_z.ptr);
    }
}
