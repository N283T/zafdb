//! MSV scan on the GPU (Metal), producing the same pass sets as the CPU scan.
//!
//! One SIMD-group of 32 threads scores one target. Thread t holds model
//! positions t*CELLS .. t*CELLS+CELLS-1 of the DP row in registers; the
//! diagonal predecessor of its first cell comes from thread t-1 through
//! simd_shuffle_up, and the row maximum through simd_max. The arithmetic is
//! HMMER's saturating byte arithmetic carried in 32-bit integers, so the
//! final byte J score equals the CPU kernel's exactly.
//!
//! Everything that involves floating point stays on the CPU: the per-length
//! J->B cost (`tjb`) and the per-length minimum passing byte score are
//! precomputed tables, so the GPU only does integer work.

const std = @import("std");
const Io = std.Io;
const metal = @import("metal.zig");
const msv = @import("msv.zig");
const Mapped = @import("mapped.zig").Mapped;

const n_codes = 29;
const simd_width = 32;

/// Lanes per target. Fewer lanes with more cells each was faster on small
/// BFD (M=42: 2.0 s with 4 lanes vs 5.2 s with 16; M=150: 4.0 s with 4 vs
/// 6.0 s with 32; M=337: 8.7 s with 8, 8.8 s with 32, 10.4 s with 16), so
/// use 4 lanes up to 48 cells each, then 8, then the whole SIMD-group.
fn groupWidth(m: usize) usize {
    const max_cells = 48;
    if (m <= 4 * max_cells) return 4;
    if (m <= 8 * max_cells) return 8;
    return simd_width;
}

test "group width grows with the model" {
    try std.testing.expectEqual(@as(usize, 4), groupWidth(42));
    try std.testing.expectEqual(@as(usize, 4), groupWidth(150));
    try std.testing.expectEqual(@as(usize, 8), groupWidth(337));
    try std.testing.expectEqual(@as(usize, 32), groupWidth(2000));
}

/// Metal sources: one SIMD-group per target, and groups of W lanes per
/// target for short models. CELLS (and W) are defined per query.
const kernel_full = @embedFile("msv.metal");
const kernel_grouped = @embedFile("msv_grouped.metal");

const Params = extern struct { first: u32, n: u32, stride: u32, bias: u32, tbm: u32, tec: u32, base: u32, overflow: u32 };

/// Targets longer than this go to the whole-SIMD-group kernel, whose rows
/// are shortest: a dispatch lasts as long as its longest target, and with
/// the grouped kernel a few long targets held up whole dispatches. Full
/// store, M=337: 372 s grouped only, 191 s whole-SIMD-group only; with this
/// split 177 s at 1024, 158 s at 512, 160 s at 256.
const long_target = 512;

/// One compiled kernel variant for a query.
const Kernel = struct {
    pipeline: metal.Pipeline,
    costs: metal.Buffer,
    cells: usize,
    /// Lanes per target (a power of two dividing 32).
    width: usize,

    fn init(gpa: std.mem.Allocator, dev: *const metal.Device, p: *const msv.Profile, w: usize, log: *Io.Writer) !Kernel {
        const cells = (p.m + w - 1) / w;
        // Measured on small BFD: threadgroup costs and 16-bit DP values were
        // each about 8% faster than device costs and 32-bit values.
        const tg_costs: u8 = if (n_codes * cells * w <= 28 * 1024) 1 else 0;
        const src = try std.fmt.allocPrintSentinel(gpa, "#define W {d}\n#define CELLS {d}\n#define TG_COSTS {d}\n#define DPT ushort\n{s}", .{ w, cells, tg_costs, if (w == simd_width) kernel_full else kernel_grouped }, 0);
        defer gpa.free(src);
        var pipeline = try dev.pipeline(src, "msv", log);
        errdefer pipeline.deinit();
        const stride = cells * w;
        var costs = try dev.buffer(n_codes * stride);
        const c = costs.contents()[0 .. n_codes * stride];
        @memset(c, 255);
        for (0..n_codes) |x| @memcpy(c[x * stride ..][0..p.m], p.costs[x * p.mp ..][0..p.m]);
        return .{ .pipeline = pipeline, .costs = costs, .cells = cells, .width = w };
    }

    fn deinit(self: *Kernel) void {
        self.pipeline.deinit();
        self.costs.deinit();
    }
};

/// A query compiled for the GPU.
const GpuQuery = struct {
    profile: *const msv.Profile,
    short: Kernel,
    /// Whole-SIMD-group kernel for long targets; null when `short` is one.
    long: ?Kernel,
    /// Minimum passing byte J score per target length.
    min_xj: std.ArrayList(u16) = .empty,

    fn forLong(self: *const GpuQuery) *const Kernel {
        return if (self.long) |*k| k else &self.short;
    }
};

pub const Result = struct {
    residues: u64 = 0,
    scored: u64 = 0,
    gpu_seconds: f64 = 0,
    read_seconds: f64 = 0,
    /// Time the GPU thread waited for the prefetching reader.
    read_wait_seconds: f64 = 0,
    chunks: u64 = 0,
    /// Chunk runs repeated after a GPU command failure.
    retries: u64 = 0,
};

pub fn scan(
    gpa: std.mem.Allocator,
    io: Io,
    profiles: []const msv.Profile,
    res_file: Io.File,
    off: Mapped,
    mask: []const u8,
    db_mask: u8,
    max_p: f64,
    pass: []std.ArrayList(u32),
    /// Shared with CPU workers: the next unclaimed id, and the count of ids
    /// finished.
    next: *std.atomic.Value(usize),
    done: *std.atomic.Value(usize),
    log: *Io.Writer,
) !Result {
    var dev = try metal.Device.init();
    defer dev.deinit();
    try log.print("msv: GPU {s}\n", .{dev.name()});

    const queries = try gpa.alloc(GpuQuery, profiles.len);
    defer gpa.free(queries);
    var built: usize = 0;
    defer for (queries[0..built]) |*q| {
        q.short.deinit();
        if (q.long) |*k| k.deinit();
        q.min_xj.deinit(gpa);
    };
    for (profiles, queries) |*p, *q| {
        const w = groupWidth(p.m);
        var short = try Kernel.init(gpa, &dev, p, w, log);
        errdefer short.deinit();
        const long: ?Kernel = if (w == simd_width) null else try Kernel.init(gpa, &dev, p, simd_width, log);
        q.* = .{ .profile = p, .short = short, .long = long };
        built += 1;
    }

    var st: State = .{
        .gpa = gpa,
        .io = io,
        .dev = &dev,
        .queries = queries,
        .off = off,
        .mask = mask,
        .db_mask = db_mask,
        .max_p = max_p,
        .pass = pass,
        .log = log,
        .starts = try dev.buffer((chunk_ids + 1) * 4),
        .out = try dev.buffer(chunk_ids * 2),
        .counter = try dev.buffer(max_dispatches * 4),
        .out_long = try dev.buffer(chunk_ids * 2),
        .counter_long = try dev.buffer(max_dispatches * 4),
        .sel = try dev.buffer(chunk_ids * 4),
    };
    defer st.deinit();

    // Double buffering: a helper thread reads the next chunk while the GPU
    // scores the current one.
    const n = mask.len;
    var bufs: [2][]align(std.heap.page_size_min) u8 = .{ &.{}, &.{} };
    defer for (bufs) |b| if (b.len > 0) std.heap.page_allocator.free(b);
    var cur = claimNonEmpty(next, done, n, mask, db_mask, off) orelse return st.result;
    {
        const t0 = Io.Clock.awake.now(io);
        try ensure(&bufs[0], cur.bytes(off));
        var r: Reader = .{ .io = io, .file = res_file, .off = off, .mask = mask, .db_mask = db_mask, .range = cur, .buf = bufs[0] };
        r.run();
        if (r.err) |e| return e;
        st.result.read_seconds += secondsBetween(t0, Io.Clock.awake.now(io));
    }
    var idx: usize = 0;
    while (true) {
        const nxt = claimNonEmpty(next, done, n, mask, db_mask, off);
        var reader: Reader = undefined;
        var thread: ?std.Thread = null;
        if (nxt) |r| {
            try ensure(&bufs[idx ^ 1], r.bytes(off));
            reader = .{ .io = io, .file = res_file, .off = off, .mask = mask, .db_mask = db_mask, .range = r, .buf = bufs[idx ^ 1] };
            thread = try std.Thread.spawn(.{}, Reader.run, .{&reader});
        }
        try st.process(cur, bufs[idx]);
        _ = done.fetchAdd(cur.end - cur.start, .monotonic);
        if (thread) |t| {
            const w0 = Io.Clock.awake.now(io);
            t.join();
            st.result.read_wait_seconds += secondsBetween(w0, Io.Clock.awake.now(io));
            if (reader.err) |e| {
                try log.print("msv: GPU read of ids {d}..{d} failed: {t}\n", .{ reader.range.start, reader.range.end, e });
                return e;
            }
        }
        cur = nxt orelse break;
        idx ^= 1;
    }
    return st.result;
}

const chunk_ids: usize = 1 << 20;
const max_dispatches = 4096;
/// Attempts per chunk and query before a GPU failure is fatal.
const max_attempts = 5;
/// DP cells per dispatch; keeps each command buffer short enough for the
/// window server watchdog while avoiding submission overhead on fast GPUs.
const cells_per_dispatch: u64 = 4_000_000_000;

const Range = struct {
    start: usize,
    end: usize,

    fn bytes(self: Range, off: Mapped) u64 {
        return off.u64At(self.end) - off.u64At(self.start);
    }
};

fn claim(next: *std.atomic.Value(usize), n: usize) ?Range {
    const start = next.fetchAdd(chunk_ids, .monotonic);
    if (start >= n) return null;
    return .{ .start = start, .end = @min(n, start + chunk_ids) };
}

fn hasSelected(mask: []const u8, db_mask: u8, off: Mapped, r: Range) bool {
    if (db_mask == 0) return false;
    for (r.start..r.end) |id| {
        if (mask[id] & db_mask != 0 and off.u64At(id + 1) > off.u64At(id)) return true;
    }
    return false;
}

/// Claim chunks until one contains at least one selected non-empty sequence;
/// immediately mark empty chunks as done without allocating or wrapping buffers.
fn claimNonEmpty(next: *std.atomic.Value(usize), done: *std.atomic.Value(usize), n: usize, mask: []const u8, db_mask: u8, off: Mapped) ?Range {
    while (claim(next, n)) |r| {
        if (hasSelected(mask, db_mask, off, r)) return r;
        _ = done.fetchAdd(r.end - r.start, .monotonic);
    }
    return null;
}

fn ensure(buf: *[]align(std.heap.page_size_min) u8, bytes: u64) !void {
    if (bytes > std.math.maxInt(u32)) return error.ChunkTooLarge;
    const need = std.mem.alignForward(usize, @max(bytes, 1), std.heap.pageSize());
    if (buf.len >= need) return;
    if (buf.len > 0) std.heap.page_allocator.free(buf.*);
    buf.* = &.{};
    buf.* = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), need);
}

const Reader = struct {
    io: Io,
    file: Io.File,
    off: Mapped,
    mask: []const u8,
    db_mask: u8,
    range: Range,
    buf: []u8,
    err: ?anyerror = null,

    fn run(self: *Reader) void {
        readSelected(self.io, self.file, self.off, self.mask, self.db_mask, self.range.start, self.range.end, self.off.u64At(self.range.start), self.buf) catch |e| {
            self.err = e;
        };
    }
};

const State = struct {
    gpa: std.mem.Allocator,
    io: Io,
    dev: *const metal.Device,
    queries: []GpuQuery,
    off: Mapped,
    mask: []const u8,
    db_mask: u8,
    max_p: f64,
    pass: []std.ArrayList(u32),
    log: *Io.Writer,
    starts: metal.Buffer,
    out: metal.Buffer,
    counter: metal.Buffer,
    /// Long-target dispatches write here, so that Metal's hazard tracking
    /// does not order them after the short-target dispatches and the two
    /// kinds can run side by side.
    out_long: metal.Buffer,
    counter_long: metal.Buffer,
    /// Chunk-local indices of the targets to score.
    sel: metal.Buffer,
    tjb_buf: ?metal.Buffer = null,
    tjb_len: usize = 0,
    result: Result = .{},

    fn deinit(self: *State) void {
        self.starts.deinit();
        self.out.deinit();
        self.counter.deinit();
        self.out_long.deinit();
        self.counter_long.deinit();
        self.sel.deinit();
        if (self.tjb_buf) |*t| t.deinit();
    }

    /// Score chunk `r`, whose residues are in `buf`, against every query.
    fn process(self: *State, r: Range, buf: []align(std.heap.page_size_min) u8) !void {
        const io = self.io;
        const start = r.start;
        const end = r.end;
        const count = end - start;
        const lo = self.off.u64At(start);
        var res = try self.dev.wrap(buf);
        defer res.deinit();

        // Only selected, non-empty targets are scored; unselected residues
        // were not read.
        const st: [*]u32 = @ptrCast(@alignCast(self.starts.contents()));
        const sel: [*]u32 = @ptrCast(@alignCast(self.sel.contents()));
        // Long targets first (see `long_target`), then the rest.
        var n_sel: usize = 0;
        var max_len: usize = 0;
        for (start..end + 1) |id| st[id - start] = @intCast(self.off.u64At(id) - lo);
        for (0..count) |i| {
            const len = st[i + 1] - st[i];
            if (len <= long_target or self.mask[start + i] & self.db_mask == 0) continue;
            sel[n_sel] = @intCast(i);
            n_sel += 1;
            max_len = @max(max_len, len);
        }
        const n_long = n_sel;
        for (0..count) |i| {
            const len = st[i + 1] - st[i];
            if (len == 0 or len > long_target or self.mask[start + i] & self.db_mask == 0) continue;
            sel[n_sel] = @intCast(i);
            n_sel += 1;
            max_len = @max(max_len, len);
        }
        if (max_len + 1 > self.tjb_len) {
            if (self.tjb_buf) |*t| t.deinit();
            self.tjb_buf = null;
            self.tjb_len = std.mem.alignForward(usize, max_len + 1, 1 << 16);
            self.tjb_buf = try self.dev.buffer(self.tjb_len);
            const t = self.tjb_buf.?.contents();
            for (0..self.tjb_len) |l| t[l] = msv.Profile.tjbFor(l);
        }

        for (self.queries, self.pass) |*q, *list| {
            const p = q.profile;
            while (q.min_xj.items.len <= max_len) {
                try q.min_xj.append(self.gpa, p.minPassingXj(q.min_xj.items.len, self.max_p));
            }
            const budget = @max(1, cells_per_dispatch / p.m);
            var params_list: [max_dispatches]Params = undefined;
            var dispatches: [max_dispatches]metal.Dispatch = undefined;
            var args_list: [max_dispatches][8]metal.Arg = undefined;
            var nd: usize = 0;
            var first: usize = 0;
            while (first < n_sel) {
                // Dispatches never mix long and short targets.
                const stop = if (first < n_long) n_long else n_sel;
                const k = if (first < n_long) q.forLong() else &q.short;
                var last = first;
                var acc: u64 = 0;
                while (last < stop and (acc < budget or last == first)) : (last += 1) acc += st[sel[last] + 1] - st[sel[last]];
                if (nd == max_dispatches) return error.ChunkTooLarge;
                params_list[nd] = .{
                    .first = @intCast(first),
                    .n = @intCast(last),
                    .stride = @intCast(k.cells * k.width),
                    .bias = p.bias,
                    .tbm = p.tbm,
                    .tec = p.tec,
                    .base = msv.base,
                    .overflow = 255 - @as(u32, p.bias),
                };
                args_list[nd] = .{
                    .{ .buffer = &res },
                    .{ .buffer = &self.starts },
                    .{ .buffer = &k.costs },
                    .{ .buffer = &self.tjb_buf.? },
                    .{ .buffer = if (first < n_long) &self.out_long else &self.out },
                    .{ .buffer_at = .{ .buf = if (first < n_long) &self.counter_long else &self.counter, .offset = nd * 4 } },
                    .{ .bytes = std.mem.asBytes(&params_list[nd]) },
                    .{ .buffer = &self.sel },
                };
                dispatches[nd] = .{ .pipeline = &k.pipeline, .args = &args_list[nd], .groups = 1024, .threads_per_group = 256 };
                nd += 1;
                first = last;
            }
            const g0 = Io.Clock.awake.now(io);
            // The window server's watchdog occasionally aborts a command
            // buffer ("Impacting Interactivity") even when it is short.
            // Every dispatch only overwrites its targets' scores, so the
            // whole chunk is simply run again.
            var attempt: usize = 0;
            while (true) : (attempt += 1) {
                @memset(self.counter.contents()[0 .. nd * 4], 0);
                @memset(self.counter_long.contents()[0 .. nd * 4], 0);
                metal.runAll(self.dev, dispatches[0..nd], self.log) catch |e| {
                    if (attempt + 1 < max_attempts) {
                        self.result.retries += 1;
                        continue;
                    }
                    return e;
                };
                break;
            }
            self.result.gpu_seconds += secondsBetween(g0, Io.Clock.awake.now(io));
            const xs: [*]const u16 = @ptrCast(@alignCast(self.out.contents()));
            const xs_long: [*]const u16 = @ptrCast(@alignCast(self.out_long.contents()));
            for (sel[0..n_sel], 0..) |i, si| {
                const xj = if (si < n_long) xs_long[i] else xs[i];
                if (xj == 0xFFFF or xj >= q.min_xj.items[st[i + 1] - st[i]]) try list.append(self.gpa, @intCast(start + i));
            }
        }
        for (sel[0..n_sel]) |i| self.result.residues += st[i + 1] - st[i];
        self.result.scored += n_sel;
        self.result.chunks += 1;
    }
};

fn readSelected(io: Io, file: Io.File, off: Mapped, mask: []const u8, db_mask: u8, start: usize, end: usize, lo: u64, buf: []u8) !void {
    const max_gap = 1 << 20;
    var run_a: ?u64 = null;
    var run_b: u64 = 0;
    for (start..end) |id| {
        if (mask[id] & db_mask == 0) continue;
        const a = off.u64At(id);
        const b = off.u64At(id + 1);
        if (run_a != null and a <= run_b + max_gap) {
            run_b = b;
            continue;
        }
        if (run_a) |ra| try readRange(io, file, ra, run_b, lo, buf);
        run_a = a;
        run_b = b;
    }
    if (run_a) |ra| try readRange(io, file, ra, run_b, lo, buf);
}

fn readRange(io: Io, file: Io.File, a: u64, b: u64, lo: u64, buf: []u8) !void {
    if (a == b) return;
    try @import("mapped.zig").readAllAt(io, file, buf[a - lo .. b - lo], a);
}

fn secondsBetween(a: Io.Timestamp, b: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(a.durationTo(b).toNanoseconds())) / 1e9;
}
