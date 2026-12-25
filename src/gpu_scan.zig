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
const builtin = @import("builtin");
const Io = std.Io;
const is_cuda = builtin.os.tag == .linux;
const metal = if (is_cuda) @import("cuda.zig") else @import("metal.zig");
const msv = @import("msv.zig");
const store_mod = @import("store.zig");
const viterbi = @import("viterbi.zig");
const zstd = @import("zstd.zig");
const Mapped = @import("mapped.zig").Mapped;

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

/// GPU sources: one SIMD-group/warp per target, and groups of W lanes per
/// target for short models. CELLS (and W) are defined per query.
const kernel_full = if (is_cuda) @embedFile("msv.cu") else @embedFile("msv.metal");
const kernel_grouped = if (is_cuda) @embedFile("msv_grouped.cu") else @embedFile("msv_grouped.metal");
const ssv_kernel_full = if (is_cuda) @embedFile("ssv.cu") else @embedFile("ssv.metal");
const ssv_kernel_grouped = if (is_cuda) @embedFile("ssv_grouped.cu") else @embedFile("ssv_grouped.metal");
const dpt_name = if (is_cuda) "unsigned int" else "ushort";

const Params = extern struct { first: u32, n: u32, stride: u32, bias: u32, tbm: u32, tec: u32, base: u32, overflow: u32 };
const SsvParams = extern struct { first: u32, n: u32, stride: u32, bias: u32, xb: u32, thresh: u32 };
const SsvWork = extern struct { start: u32, end: u32, target_idx: u32, rev: u32, strand_base: u32 };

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
        const n_codes = p.n_codes;
        const is_rna = p.alphabet_kind == .rna;
        const cells = (p.m + w - 1) / w;
        // Measured on small BFD: threadgroup costs and 16-bit DP values were
        // each about 8% faster than device costs and 32-bit values.
        const tg_costs: u8 = if (n_codes * cells * w <= 28 * 1024) 1 else 0;
        const tpl = if (is_rna)
            (if (w == simd_width) ssv_kernel_full else ssv_kernel_grouped)
        else
            (if (w == simd_width) kernel_full else kernel_grouped);
        const entry = if (is_rna) "ssv" else "msv";
        const src = try std.fmt.allocPrintSentinel(gpa, "#define W {d}\n#define CELLS {d}\n#define TG_COSTS {d}\n#define DPT {s}\n{s}", .{ w, cells, tg_costs, dpt_name, tpl }, 0);
        defer gpa.free(src);
        var pipeline = try dev.pipeline(src, entry, log);
        errdefer pipeline.deinit();
        const stride = cells * w;
        var costs = try dev.buffer(n_codes * stride);
        const c = costs.contents()[0 .. n_codes * stride];
        @memset(c, 255);
        for (0..n_codes) |x| @memcpy(c[x * stride ..][0..p.m], p.costs[x * p.mp ..][0..p.m]);
        if (comptime is_cuda) {
            try dev.upload(&costs, n_codes * stride);
            try dev.sync();
        }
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
    vit_profiles: ?[]const viterbi.VitProfile,
    store: *const store_mod.SeqStore,
    db_mask: u8,
    max_p: f64,
    vit_p: ?f64,
    vit_threads: usize,
    strand: msv.Strand,
    pass: []std.ArrayList(u32),
    /// Shared with CPU workers: for v0 raw stores, next unclaimed sequence id
    /// and finished sequence count; for v1 compressed stores, next chunk index
    /// and finished chunk count.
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
    const is_rna = store.alphabet_kind == .rna;
    for (profiles, queries) |*p, *q| {
        const w = groupWidth(p.m);
        var short = try Kernel.init(gpa, &dev, p, w, log);
        errdefer short.deinit();
        const long: ?Kernel = if (w == simd_width or is_rna) null else try Kernel.init(gpa, &dev, p, simd_width, log);
        q.* = .{ .profile = p, .short = short, .long = long };
        built += 1;
    }

    // For v1 stores, max chunk id count can exceed `chunk_ids` if configured large;
    // size Metal buffers accordingly.
    var max_chunk_ids: usize = if (is_rna) rna_chunk_ids else chunk_ids;
    if (store.seq_codec != .raw) {
        const n_chunks = store.chunkCount();
        for (0..n_chunks) |ci| max_chunk_ids = @max(max_chunk_ids, store.chunkAt(ci).id_count);
    }

    const out_bytes = if (is_rna) max_chunk_ids * 8 else max_chunk_ids * 2;
    var st: State = .{
        .gpa = gpa,
        .io = io,
        .dev = &dev,
        .queries = queries,
        .vit_profiles = vit_profiles,
        .store = store,
        .db_mask = db_mask,
        .max_p = max_p,
        .vit_p = vit_p,
        .vit_threads = vit_threads,
        .strand = strand,
        .pass = pass,
        .log = log,
        .starts = try dev.buffer((max_chunk_ids + 1) * 4),
        .out = try dev.buffer(out_bytes),
        .counter = try dev.buffer(max_dispatches * 4),
        .out_long = try dev.buffer(if (is_rna) 16 else out_bytes),
        .counter_long = try dev.buffer(max_dispatches * 4),
        .sel = try dev.buffer(max_chunk_ids * 4),
    };
    defer st.deinit();
    st.masks_tmp = try gpa.alloc(u8, max_chunk_ids);
    defer gpa.free(st.masks_tmp);

    // Double buffering: a helper thread reads (and decompresses for v1) the
    // next chunk while the GPU scores the current one.
    var bufs: [2][]align(std.heap.page_size_min) u8 = .{ &.{}, &.{} };
    var bufs_pinned: [2]bool = .{ false, false };
    defer for (bufs, bufs_pinned) |b, pin| {
        if (comptime is_cuda) if (pin and b.len > 0) dev.unregisterHost(b.ptr);
        if (b.len > 0) std.heap.page_allocator.free(b);
    };
    var comp_bufs: [2]std.ArrayList(u8) = .{ .empty, .empty };
    defer for (&comp_bufs) |*b| b.deinit(gpa);
    var exc_bufs: [2]std.ArrayList(u8) = .{ .empty, .empty };
    defer for (&exc_bufs) |*b| b.deinit(gpa);
    var dctxs: [2]zstd.DCtx = .{ zstd.DCtx.init(), zstd.DCtx.init() };
    defer for (&dctxs) |*d| d.deinit();

    var cur = claimNonEmpty(next, done, store, db_mask) orelse return st.result;
    {
        const t0 = Io.Clock.awake.now(io);
        try ensure(&bufs[0], cur.bytes, if (is_cuda) &dev else null, &bufs_pinned[0]);
        var r: Reader = .{
            .gpa = gpa,
            .io = io,
            .store = store,
            .db_mask = db_mask,
            .job = cur,
            .buf = bufs[0],
            .comp_buf = &comp_bufs[0],
            .exc_buf = &exc_bufs[0],
            .dctx = &dctxs[0],
        };
        r.run();
        if (r.err) |e| return e;
        st.result.read_seconds += secondsBetween(t0, Io.Clock.awake.now(io));
    }
    var idx: usize = 0;
    while (true) {
        const nxt = claimNonEmpty(next, done, store, db_mask);
        var reader: Reader = undefined;
        var thread: ?std.Thread = null;
        if (nxt) |nj| {
            try ensure(&bufs[idx ^ 1], nj.bytes, if (is_cuda) &dev else null, &bufs_pinned[idx ^ 1]);
            reader = .{
                .gpa = gpa,
                .io = io,
                .store = store,
                .db_mask = db_mask,
                .job = nj,
                .buf = bufs[idx ^ 1],
                .comp_buf = &comp_bufs[idx ^ 1],
                .exc_buf = &exc_bufs[idx ^ 1],
                .dctx = &dctxs[idx ^ 1],
            };
            thread = try std.Thread.spawn(.{}, Reader.run, .{&reader});
        }
        try st.process(cur, bufs[idx]);
        _ = done.fetchAdd(cur.done_units, .monotonic);
        if (thread) |t| {
            const w0 = Io.Clock.awake.now(io);
            t.join();
            st.result.read_wait_seconds += secondsBetween(w0, Io.Clock.awake.now(io));
            if (reader.err) |e| {
                try log.print("msv: GPU read of ids {d}..{d} failed: {t}\n", .{ reader.job.start, reader.job.end, e });
                return e;
            }
        }
        cur = nxt orelse break;
        idx ^= 1;
    }
    return st.result;
}

const chunk_ids: usize = 1 << 20;
const rna_chunk_ids: usize = 4096;
const max_dispatches = 4096;
/// Attempts per chunk and query before a GPU failure is fatal.
const max_attempts = 5;
/// DP cells per dispatch; keeps each command buffer short enough for the
/// macOS window server watchdog while avoiding submission overhead on fast GPUs.
/// Linux CUDA has no display watchdog, so avoid unnecessary dispatch splitting.
const cells_per_dispatch: u64 = if (is_cuda) (1 << 40) else 4_000_000_000;

const Job = struct {
    start: usize,
    end: usize,
    bytes: u64,
    chunk_idx: ?usize,
    done_units: usize,
};

/// Claim chunks until one contains at least one selected non-empty sequence;
/// immediately mark empty chunks as done without allocating or wrapping buffers.
fn claimNonEmpty(next: *std.atomic.Value(usize), done: *std.atomic.Value(usize), store: *const store_mod.SeqStore, db_mask: u8) ?Job {
    if (store.seq_codec == .raw) {
        const n = store.n_unique;
        const step = if (store.alphabet_kind == .rna) rna_chunk_ids else chunk_ids;
        while (true) {
            const start = next.fetchAdd(step, .monotonic);
            if (start >= n) return null;
            const end = @min(n, start + step);
            if (store.hasSelected(start, end, db_mask)) {
                const lo = store.seqInfo(start).start;
                const hi = if (end == n) store.seqInfo(end - 1).end else store.seqInfo(end).start;
                return .{ .start = start, .end = end, .bytes = hi - lo, .chunk_idx = null, .done_units = end - start };
            }
            _ = done.fetchAdd(end - start, .monotonic);
        }
    } else {
        const n_chunks = store.chunkCount();
        while (true) {
            const ci = next.fetchAdd(1, .monotonic);
            if (ci >= n_chunks) return null;
            const c = store.chunkAt(ci);
            const start: usize = c.id_start;
            const end: usize = start + c.id_count;
            if (store.hasSelected(start, end, db_mask)) {
                return .{ .start = start, .end = end, .bytes = c.raw_len, .chunk_idx = ci, .done_units = 1 };
            }
            _ = done.fetchAdd(1, .monotonic);
        }
    }
}

fn ensure(buf: *[]align(std.heap.page_size_min) u8, bytes: u64, dev: ?*const metal.Device, pinned: *bool) !void {
    if (bytes > std.math.maxInt(u32)) return error.ChunkTooLarge;
    const need = std.mem.alignForward(usize, @max(bytes, 1), std.heap.pageSize());
    if (buf.len >= need) return;
    if (comptime is_cuda) {
        if (pinned.* and buf.len > 0) {
            dev.?.unregisterHost(buf.ptr);
            pinned.* = false;
        }
    }
    if (buf.len > 0) std.heap.page_allocator.free(buf.*);
    buf.* = &.{};
    buf.* = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), need);
    if (comptime is_cuda) {
        pinned.* = dev.?.registerHost(buf.ptr, buf.len);
    }
}

const Reader = struct {
    gpa: std.mem.Allocator,
    io: Io,
    store: *const store_mod.SeqStore,
    db_mask: u8,
    job: Job,
    buf: []u8,
    comp_buf: *std.ArrayList(u8),
    exc_buf: *std.ArrayList(u8),
    dctx: *zstd.DCtx,
    err: ?anyerror = null,

    fn run(self: *Reader) void {
        if (self.job.chunk_idx) |ci| {
            self.store.readChunk(ci, self.buf[0..@intCast(self.job.bytes)], self.comp_buf, self.exc_buf, self.dctx, self.gpa) catch |e| {
                self.err = e;
            };
        } else {
            readSelected(self.io, self.store, self.db_mask, self.job.start, self.job.end, self.buf) catch |e| {
                self.err = e;
            };
        }
    }
};

const ssv_none: u32 = std.math.maxInt(u32);

const VitCand = struct {
    li: u32,
    w_fh: u32,
    c_fh: u32,
};

const VitWorker = struct {
    gpa: std.mem.Allocator,
    p: *const msv.Profile,
    vp: *const viterbi.VitProfile,
    buf: []const u8,
    st: [*]const u32,
    cands: []const VitCand,
    hits: []u8,
    ssv_thresh: u8,
    vit_p: f64,
    batch_size: usize,
    next: *std.atomic.Value(usize),
    err: ?anyerror = null,

    fn run(self: *VitWorker) void {
        self.loop() catch |e| {
            self.err = e;
        };
    }

    fn loop(self: *VitWorker) !void {
        const ssv_scratch = try self.gpa.alloc(u8, self.p.rowBytes());
        defer self.gpa.free(ssv_scratch);
        const vit_scratch = try self.gpa.alloc(i16, self.vp.batchScratchShorts());
        defer self.gpa.free(vit_scratch);
        var windows: std.ArrayList(viterbi.VitWindow) = .empty;
        defer windows.deinit(self.gpa);
        const local_hits = try self.gpa.alloc(bool, self.batch_size);
        defer self.gpa.free(local_hits);
        while (true) {
            const b_start = self.next.fetchAdd(self.batch_size, .monotonic);
            if (b_start >= self.cands.len) break;
            const b_end = @min(self.cands.len, b_start + self.batch_size);
            const batch_len = b_end - b_start;
            const batch_hits = local_hits[0..batch_len];
            @memset(batch_hits, false);

            windows.clearRetainingCapacity();
            for (self.cands[b_start..b_end], 0..) |c, bi| {
                if (c.w_fh == ssv_none) continue;
                const seq = self.buf[self.st[c.li]..self.st[c.li + 1]];
                if (viterbi.isSingleWindow(self.p, seq.len, c.w_fh)) {
                    try windows.append(self.gpa, .{ .seq = seq, .start = 0, .end = @intCast(seq.len), .tag = @intCast(bi), .rev = false });
                } else if (viterbi.passSsvWindows(self.p, self.vp, seq, false, self.ssv_thresh, self.vit_p, ssv_scratch, vit_scratch[0..self.vp.scratchShorts()], c.w_fh)) {
                    batch_hits[bi] = true;
                }
            }
            self.vp.evalWindowsBatch(windows.items, self.vit_p, vit_scratch, batch_hits);

            windows.clearRetainingCapacity();
            for (self.cands[b_start..b_end], 0..) |c, bi| {
                if (batch_hits[bi] or c.c_fh == ssv_none) continue;
                const seq = self.buf[self.st[c.li]..self.st[c.li + 1]];
                if (viterbi.isSingleWindow(self.p, seq.len, c.c_fh)) {
                    try windows.append(self.gpa, .{ .seq = seq, .start = 0, .end = @intCast(seq.len), .tag = @intCast(bi), .rev = true });
                } else if (viterbi.passSsvWindows(self.p, self.vp, seq, true, self.ssv_thresh, self.vit_p, ssv_scratch, vit_scratch[0..self.vp.scratchShorts()], c.c_fh)) {
                    batch_hits[bi] = true;
                }
            }
            self.vp.evalWindowsBatch(windows.items, self.vit_p, vit_scratch, batch_hits);

            for (batch_hits, 0..) |h, bi| {
                self.hits[b_start + bi] = if (h) 1 else 0;
            }
        }
    }
};

const State = struct {
    gpa: std.mem.Allocator,
    io: Io,
    dev: *const metal.Device,
    queries: []GpuQuery,
    vit_profiles: ?[]const viterbi.VitProfile,
    store: *const store_mod.SeqStore,
    db_mask: u8,
    max_p: f64,
    vit_p: ?f64,
    vit_threads: usize,
    strand: msv.Strand,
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
    res_dev: ?metal.Buffer = null,
    res_dev_cap: usize = 0,
    masks_tmp: []u8 = &.{},
    tjb_buf: ?metal.Buffer = null,
    tjb_len: usize = 0,
    ssv_work_short: ?metal.Buffer = null,
    ssv_work_short_cap: usize = 0,
    ssv_work_long: ?metal.Buffer = null,
    ssv_work_long_cap: usize = 0,
    ssv_short_tmp: std.ArrayList(SsvWork) = .empty,
    ssv_long_tmp: std.ArrayList(SsvWork) = .empty,
    vit_cands: std.ArrayList(VitCand) = .empty,
    vit_hits: std.ArrayList(u8) = .empty,
    result: Result = .{},

    fn deinit(self: *State) void {
        self.starts.deinit();
        self.out.deinit();
        self.counter.deinit();
        self.out_long.deinit();
        self.counter_long.deinit();
        self.sel.deinit();
        if (self.res_dev) |*b| b.deinit();
        if (self.tjb_buf) |*t| t.deinit();
        if (self.ssv_work_short) |*b| b.deinit();
        if (self.ssv_work_long) |*b| b.deinit();
        self.ssv_short_tmp.deinit(self.gpa);
        self.ssv_long_tmp.deinit(self.gpa);
        self.vit_cands.deinit(self.gpa);
        self.vit_hits.deinit(self.gpa);
    }

    fn ensureWorkBuf(self: *State, buf: *?metal.Buffer, cap: *usize, items: []const SsvWork) !void {
        if (items.len == 0) return;
        if (items.len > cap.*) {
            if (buf.*) |*b| b.deinit();
            buf.* = null;
            const new_cap = std.mem.alignForward(usize, items.len, 4096);
            buf.* = try self.dev.buffer(new_cap * @sizeOf(SsvWork));
            cap.* = new_cap;
        }
        const dst = buf.*.?.contents()[0 .. items.len * @sizeOf(SsvWork)];
        @memcpy(dst, std.mem.sliceAsBytes(items));
        if (comptime is_cuda) {
            try self.dev.upload(&buf.*.?, items.len * @sizeOf(SsvWork));
        }
    }

    fn ensureResDev(self: *State, bytes: usize) !*const metal.Buffer {
        const need = @max(bytes, 16);
        if (need > self.res_dev_cap) {
            if (self.res_dev) |*b| b.deinit();
            self.res_dev = null;
            const new_cap = std.mem.alignForward(usize, need, 1 << 20);
            self.res_dev = try self.dev.devBuffer(new_cap);
            self.res_dev_cap = new_cap;
        }
        return &self.res_dev.?;
    }

    /// Score chunk `job`, whose residues are in `buf`, against every query.
    fn process(self: *State, job: Job, buf: []align(std.heap.page_size_min) u8) !void {
        if (self.store.alphabet_kind == .rna) return self.processRna(job, buf);
        const io = self.io;
        const start = job.start;
        const end = job.end;
        const count = end - start;
        var res_owned: ?metal.Buffer = if (comptime is_cuda) null else try self.dev.wrap(buf);
        defer if (res_owned) |*r| r.deinit();
        const res_ptr: *const metal.Buffer = if (comptime is_cuda)
            try self.ensureResDev(@intCast(job.bytes))
        else
            &res_owned.?;

        // Only selected, non-empty targets are scored; unselected residues
        // were not read (for v0).
        const st: [*]u32 = @ptrCast(@alignCast(self.starts.contents()));
        const sel: [*]u32 = @ptrCast(@alignCast(self.sel.contents()));
        _ = self.store.fillRangeOffsets(start, end, st[0 .. count + 1], self.masks_tmp[0..count]);
        // Long targets first (see `long_target`), then the rest.
        var n_sel: usize = 0;
        var max_len: usize = 0;
        for (0..count) |i| {
            const len = st[i + 1] - st[i];
            if (len <= long_target or self.masks_tmp[i] & self.db_mask == 0) continue;
            sel[n_sel] = @intCast(i);
            n_sel += 1;
            max_len = @max(max_len, len);
        }
        const n_long = n_sel;
        for (0..count) |i| {
            const len = st[i + 1] - st[i];
            if (len == 0 or len > long_target or self.masks_tmp[i] & self.db_mask == 0) continue;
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
            if (comptime is_cuda) try self.dev.upload(&self.tjb_buf.?, self.tjb_len);
        }
        if (comptime is_cuda) {
            if (n_sel > 0) {
                try self.dev.uploadFrom(res_ptr, buf.ptr, @intCast(job.bytes));
                try self.dev.upload(&self.starts, (count + 1) * 4);
                try self.dev.upload(&self.sel, n_sel * 4);
            }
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
                    .{ .buffer = res_ptr },
                    .{ .buffer = &self.starts },
                    .{ .buffer = &k.costs },
                    .{ .buffer = &self.tjb_buf.? },
                    .{ .buffer = if (first < n_long) &self.out_long else &self.out },
                    .{ .buffer_at = .{ .buf = if (first < n_long) &self.counter_long else &self.counter, .offset = nd * 4 } },
                    .{ .bytes = std.mem.asBytes(&params_list[nd]) },
                    .{ .buffer = &self.sel },
                };
                const n_items = last - first;
                const targets_per_block = 256 / k.width;
                const groups = if (comptime is_cuda)
                    @min(@max(self.dev.sm_count * 12, 1024), @max(@as(usize, 1), (n_items + targets_per_block - 1) / targets_per_block))
                else
                    1024;
                dispatches[nd] = .{ .pipeline = &k.pipeline, .args = &args_list[nd], .groups = groups, .threads_per_group = 256 };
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
                if (comptime is_cuda) {
                    if (n_long < n_sel) try self.dev.memsetAsync(&self.counter, 0, nd * 4);
                    if (n_long > 0) try self.dev.memsetAsync(&self.counter_long, 0, nd * 4);
                } else {
                    @memset(self.counter.contents()[0 .. nd * 4], 0);
                    @memset(self.counter_long.contents()[0 .. nd * 4], 0);
                }
                metal.runAll(self.dev, dispatches[0..nd], self.log) catch |e| {
                    if (attempt + 1 < max_attempts) {
                        self.result.retries += 1;
                        continue;
                    }
                    return e;
                };
                if (comptime is_cuda) {
                    if (n_long < n_sel) try self.dev.downloadAsync(&self.out, count * 2);
                    if (n_long > 0) try self.dev.downloadAsync(&self.out_long, count * 2);
                    try self.dev.sync();
                }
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

    fn processRna(self: *State, job: Job, buf: []align(std.heap.page_size_min) u8) !void {
        const io = self.io;
        const start = job.start;
        const end = job.end;
        const count = end - start;
        var res_owned: ?metal.Buffer = if (comptime is_cuda) null else try self.dev.wrap(buf);
        defer if (res_owned) |*r| r.deinit();
        const res_ptr: *const metal.Buffer = if (comptime is_cuda)
            try self.ensureResDev(@intCast(job.bytes))
        else
            &res_owned.?;

        const st: [*]u32 = @ptrCast(@alignCast(self.starts.contents()));
        const sel: [*]u32 = @ptrCast(@alignCast(self.sel.contents()));
        _ = self.store.fillRangeOffsets(start, end, st[0 .. count + 1], self.masks_tmp[0..count]);

        var n_sel: usize = 0;
        for (0..count) |i| {
            const len = st[i + 1] - st[i];
            if (len == 0 or self.masks_tmp[i] & self.db_mask == 0) continue;
            sel[n_sel] = @intCast(i);
            n_sel += 1;
        }
        if (n_sel == 0) {
            self.result.chunks += 1;
            return;
        }
        if (comptime is_cuda) {
            try self.dev.uploadFrom(res_ptr, buf.ptr, @intCast(job.bytes));
        }

        const do_watson = self.strand == .both or self.strand == .watson;
        const do_crick = self.strand == .both or self.strand == .crick;

        for (self.queries, self.pass, 0..) |*q, *list, qi| {
            const p = q.profile;
            const thresh: u32 = p.ssvMinXe(self.max_p);
            const xb: u32 = p.ssvXb();
            const seg_len: usize = @max(@as(usize, 4096), 2 * p.m);
            const overlap: usize = if (p.m > 1) p.m - 1 else 0;
            const seg_step: usize = seg_len - overlap;

            self.ssv_short_tmp.clearRetainingCapacity();
            for (sel[0..n_sel]) |li| {
                const a: usize = st[li];
                const b: usize = st[li + 1];
                const len = b - a;
                var off: usize = 0;
                while (off < len) {
                    const seg_end = @min(len, off + seg_len);
                    const sa: u32 = @intCast(a + off);
                    const sb: u32 = @intCast(a + seg_end);
                    if (do_watson) try self.ssv_short_tmp.append(self.gpa, .{
                        .start = sa,
                        .end = sb,
                        .target_idx = li,
                        .rev = 0,
                        .strand_base = @intCast(off),
                    });
                    if (do_crick) try self.ssv_short_tmp.append(self.gpa, .{
                        .start = sa,
                        .end = sb,
                        .target_idx = li,
                        .rev = 1,
                        .strand_base = @intCast(len - seg_end),
                    });
                    if (seg_end == len) break;
                    off += seg_step;
                }
            }

            try self.ensureWorkBuf(&self.ssv_work_short, &self.ssv_work_short_cap, self.ssv_short_tmp.items);
            const wbuf = self.ssv_work_short orelse continue;
            const items = self.ssv_short_tmp.items;
            const k = &q.short;

            const budget = @max(1, cells_per_dispatch / p.m);
            var params_list: [max_dispatches]SsvParams = undefined;
            var dispatches: [max_dispatches]metal.Dispatch = undefined;
            var args_list: [max_dispatches][6]metal.Arg = undefined;
            var nd: usize = 0;
            var first: usize = 0;
            while (first < items.len) {
                var last = first;
                var acc: u64 = 0;
                while (last < items.len and (acc < budget or last == first)) : (last += 1) {
                    acc += items[last].end - items[last].start;
                }
                if (nd == max_dispatches) return error.ChunkTooLarge;
                params_list[nd] = .{
                    .first = @intCast(first),
                    .n = @intCast(last),
                    .stride = @intCast(k.cells * k.width),
                    .bias = p.bias,
                    .xb = xb,
                    .thresh = thresh,
                };
                args_list[nd] = .{
                    .{ .buffer = res_ptr },
                    .{ .buffer = &wbuf },
                    .{ .buffer = &k.costs },
                    .{ .buffer = &self.out },
                    .{ .buffer_at = .{ .buf = &self.counter, .offset = nd * 4 } },
                    .{ .bytes = std.mem.asBytes(&params_list[nd]) },
                };
                const n_items = last - first;
                const targets_per_block = 256 / k.width;
                const groups = if (comptime is_cuda)
                    @min(@max(self.dev.sm_count * 12, 1024), @max(@as(usize, 1), (n_items + targets_per_block - 1) / targets_per_block))
                else
                    1024;
                dispatches[nd] = .{ .pipeline = &k.pipeline, .args = &args_list[nd], .groups = groups, .threads_per_group = 256 };
                nd += 1;
                first = last;
            }

            const g0 = Io.Clock.awake.now(io);
            var attempt: usize = 0;
            while (true) : (attempt += 1) {
                if (comptime is_cuda) {
                    try self.dev.memsetAsync(&self.counter, 0, nd * 4);
                    try self.dev.memsetAsync(&self.out, 0xFF, count * 8);
                } else {
                    @memset(self.counter.contents()[0 .. nd * 4], 0);
                    @memset(self.out.contents()[0 .. count * 8], 0xFF);
                }
                metal.runAll(self.dev, dispatches[0..nd], self.log) catch |e| {
                    if (attempt + 1 < max_attempts) {
                        self.result.retries += 1;
                        continue;
                    }
                    return e;
                };
                if (comptime is_cuda) {
                    try self.dev.download(&self.out, count * 8);
                }
                break;
            }
            self.result.gpu_seconds += secondsBetween(g0, Io.Clock.awake.now(io));
            const fh_out: [*]const u32 = @ptrCast(@alignCast(self.out.contents()));
            if (self.vit_profiles) |vps| {
                if (self.vit_p) |vp_cutoff| {
                    self.vit_cands.clearRetainingCapacity();
                    for (sel[0..n_sel]) |li| {
                        const w_fh = fh_out[li * 2];
                        const c_fh = fh_out[li * 2 + 1];
                        if (w_fh != ssv_none or c_fh != ssv_none) {
                            try self.vit_cands.append(self.gpa, .{ .li = li, .w_fh = w_fh, .c_fh = c_fh });
                        }
                    }
                    const n_cand = self.vit_cands.items.len;
                    if (n_cand > 0) {
                        try self.vit_hits.resize(self.gpa, n_cand);
                        const n_wt = if (n_cand < 64 or self.vit_threads <= 1) 1 else @min(self.vit_threads, n_cand);
                        const batch_size: usize = if (n_wt == 1) @min(@as(usize, 64), n_cand) else @min(@as(usize, 32), @max(@as(usize, 1), n_cand / (n_wt * 2)));
                        if (n_wt == 1) {
                            var next_idx: std.atomic.Value(usize) = .init(0);
                            var w: VitWorker = .{
                                .gpa = self.gpa,
                                .p = p,
                                .vp = &vps[qi],
                                .buf = buf,
                                .st = st,
                                .cands = self.vit_cands.items,
                                .hits = self.vit_hits.items,
                                .ssv_thresh = @intCast(thresh),
                                .vit_p = vp_cutoff,
                                .batch_size = batch_size,
                                .next = &next_idx,
                            };
                            w.run();
                            if (w.err) |e| return e;
                        } else {
                            var next_idx: std.atomic.Value(usize) = .init(0);
                            const workers = try self.gpa.alloc(VitWorker, n_wt);
                            defer self.gpa.free(workers);
                            const handles = try self.gpa.alloc(std.Thread, n_wt);
                            defer self.gpa.free(handles);
                            for (workers, handles) |*w, *h| {
                                w.* = .{
                                    .gpa = self.gpa,
                                    .p = p,
                                    .vp = &vps[qi],
                                    .buf = buf,
                                    .st = st,
                                    .cands = self.vit_cands.items,
                                    .hits = self.vit_hits.items,
                                    .ssv_thresh = @intCast(thresh),
                                    .vit_p = vp_cutoff,
                                    .batch_size = batch_size,
                                    .next = &next_idx,
                                };
                                h.* = try std.Thread.spawn(.{}, VitWorker.run, .{w});
                            }
                            for (handles) |h| h.join();
                            for (workers) |w| if (w.err) |e| return e;
                        }
                        for (self.vit_cands.items, self.vit_hits.items) |c, h| {
                            if (h != 0) try list.append(self.gpa, @intCast(start + c.li));
                        }
                    }
                    continue;
                }
            }
            for (sel[0..n_sel]) |li| {
                if (fh_out[li * 2] != ssv_none or fh_out[li * 2 + 1] != ssv_none) {
                    try list.append(self.gpa, @intCast(start + li));
                }
            }
        }
        for (sel[0..n_sel]) |li| self.result.residues += st[li + 1] - st[li];
        self.result.scored += n_sel;
        self.result.chunks += 1;
    }
};

fn readSelected(io: Io, store: *const store_mod.SeqStore, db_mask: u8, start: usize, end: usize, buf: []u8) !void {
    const file = store.res_file.?;
    const lo = store.seqInfo(start).start;
    const max_gap = 1 << 20;
    var run_a: ?u64 = null;
    var run_b: u64 = 0;
    for (start..end) |id| {
        const info = store.seqInfo(id);
        if (info.mask & db_mask == 0) continue;
        const a = info.start;
        const b = info.end;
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
