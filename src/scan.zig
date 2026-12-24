//! Multi-query, multithreaded MSV scan over the unique sequences of a zafdb.
//!
//! Every unique sequence is read once and scored against all queries while
//! it is in cache. For each query the ids of sequences whose MSV P-value is
//! at most `max_p` are written, sorted, to `<out>/<query>.pass` (u32 LE).

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const hmm_mod = @import("hmm.zig");
const msv = @import("msv.zig");
const store_mod = @import("store.zig");
const viterbi = @import("viterbi.zig");
const zstd = @import("zstd.zig");
const Mapped = @import("mapped.zig").Mapped;

const has_metal = builtin.os.tag == .macos or (builtin.os.tag == .linux and builtin.link_libc);
const gpu_scan = if (has_metal) @import("gpu_scan.zig") else struct {
    pub const Result = struct {
        residues: u64 = 0,
        scored: u64 = 0,
        gpu_seconds: f64 = 0,
        read_seconds: f64 = 0,
        read_wait_seconds: f64 = 0,
        chunks: u64 = 0,
        retries: u64 = 0,
    };
};

pub const Options = struct {
    db_dir: []const u8,
    out_dir: []const u8,
    hmm_paths: []const []const u8,
    max_p: ?f64 = null,
    /// RNA Stage 2 Viterbi P-value cutoff (default: 0.006 for RNA, 0 to disable).
    vit_p: ?f64 = null,
    strand: msv.Strand = .both,
    threads: usize = 0,
    /// Only score sequences present in at least one of these databases.
    db_mask: u8 = 0xFF,
    chunk: usize = 1 << 16,
    input_io: InputIo = .read,
    /// Also score on the GPU (Metal). GPU and CPU workers claim chunks
    /// from the same id counter.
    gpu: bool = false,
    /// CPU worker threads alongside the GPU (one core drives the GPU).
    cpu_with_gpu: usize = 0,
};

/// Runs the GPU scan on its own thread, sharing the chunk counter.
const GpuRunner = struct {
    gpa: std.mem.Allocator,
    io: Io,
    shared: *Shared,
    pass: []std.ArrayList(u32),
    log_buf: Io.Writer.Allocating,
    result: gpu_scan.Result = .{},
    err: ?anyerror = null,

    fn run(self: *GpuRunner) void {
        if (!has_metal) {
            self.err = error.GpuNotSupported;
            self.shared.failed.store(true, .release);
            return;
        }
        const sh = self.shared;
        // Buffer GPU setup/error logs in memory and emit them through the
        // caller's log writer after joining, avoiding races on stderr.
        self.result = gpu_scan.scan(
            self.gpa,
            self.io,
            sh.profiles,
            sh.vit_profiles,
            sh.store,
            sh.opts.db_mask,
            sh.max_p,
            sh.vit_p,
            sh.vit_threads,
            sh.opts.strand,
            self.pass,
            &sh.next,
            &sh.done_units,
            &self.log_buf.writer,
        ) catch |e| {
            self.err = e;
            // A chunk the GPU claimed is lost, so the scan cannot complete.
            sh.failed.store(true, .release);
            return;
        };
    }
};

/// How workers obtain residues. `mmap` faults pages in on demand, which
/// becomes storage-bound once seq.res exceeds the page cache; `read` issues
/// one large positional read per chunk into a worker-owned buffer.
pub const InputIo = enum { read, mmap };

const Shared = struct {
    profiles: []const msv.Profile,
    vit_profiles: ?[]const viterbi.VitProfile,
    io: Io,
    store: *const store_mod.SeqStore,
    total_units: usize,
    max_p: f64,
    vit_p: ?f64,
    vit_threads: usize,
    effective_chunk: usize,
    opts: *const Options,
    next: std.atomic.Value(usize) = .init(0),
    done_units: std.atomic.Value(usize) = .init(0),
    /// Set when a worker or the GPU runner fails; the main thread stops waiting.
    failed: std.atomic.Value(bool) = .init(false),
};

const Worker = struct {
    gpa: std.mem.Allocator,
    shared: *Shared,
    pass: []std.ArrayList(u32),
    scratch: []u8,
    vit_scratch: []i16 = &.{},
    buf: std.ArrayList(u8) = .empty,
    comp_buf: std.ArrayList(u8) = .empty,
    exc_buf: std.ArrayList(u8) = .empty,
    starts: std.ArrayList(u32) = .empty,
    masks: std.ArrayList(u8) = .empty,
    ssv_hits: std.ArrayList(bool) = .empty,
    ssv_first_hit: std.ArrayList(u32) = .empty,
    vit_windows: std.ArrayList(viterbi.VitWindow) = .empty,
    dctx: zstd.DCtx = .{ .ptr = null, .lib = null },
    io_ns: u64 = 0,
    compute_ns: u64 = 0,
    residues: u64 = 0,
    scored: u64 = 0,
    err: ?anyerror = null,

    /// Score ids start..end of `block` against one profile, keeping
    /// `n_slots` targets in flight.
    fn scoreBlock(self: *Worker, p: *const msv.Profile, qi: usize, list: *std.ArrayList(u32), block: []const u8, start: usize, count: usize) !void {
        if (p.alphabet_kind == .rna) return self.scoreBlockSsv(p, qi, list, block, start, count);
        const sh = self.shared;
        var slots: [n_slots]msv.Profile.Slot = undefined;
        for (&slots, 0..) |*sl, i| sl.* = .initScratch(self.scratch[i * 2 * p.mp ..][0 .. 2 * p.mp], p.mp);
        var active: [n_slots]bool = @splat(false);
        var next_local: usize = 0;
        var live: usize = 0;
        for (&slots, &active) |*sl, *a| {
            if (self.nextTarget(&next_local, count, start, block)) |t| {
                p.begin(sl, t.seq, t.id);
                a.* = true;
                live += 1;
            }
        }
        while (live > 0) {
            inline for (0..n_slots) |si| {
                if (active[si]) {
                    const sl = &slots[si];
                    p.step(sl);
                    if (sl.done()) {
                        if (p.pvalue(p.finish(sl), sl.seq.len) <= sh.max_p) try list.append(self.gpa, sl.tag);
                        if (self.nextTarget(&next_local, count, start, block)) |t| {
                            p.begin(sl, t.seq, t.id);
                        } else {
                            active[si] = false;
                            live -= 1;
                        }
                    }
                }
            }
        }
    }

    fn scoreBlockSsv(self: *Worker, p: *const msv.Profile, qi: usize, list: *std.ArrayList(u32), block: []const u8, start: usize, count: usize) !void {
        const sh = self.shared;
        const thresh = p.ssvMinXe(sh.max_p);
        try self.ssv_hits.resize(self.gpa, count);
        @memset(self.ssv_hits.items, false);
        const vp_opt: ?*const viterbi.VitProfile = if (sh.vit_profiles) |vps| &vps[qi] else null;
        const vit_p_opt = sh.vit_p;
        if (vp_opt != null and vit_p_opt != null) {
            const vp = vp_opt.?;
            const vit_p = vit_p_opt.?;
            try self.ssv_first_hit.resize(self.gpa, count);
            const none: u32 = std.math.maxInt(u32);
            if (sh.opts.strand == .both or sh.opts.strand == .watson) {
                @memset(self.ssv_first_hit.items, none);
                self.scoreSsvPassFirstHit(p, block, count, false, thresh, false);
                self.vit_windows.clearRetainingCapacity();
                for (self.ssv_first_hit.items, 0..) |fh, i| {
                    if (fh == none) continue;
                    const seq = block[self.starts.items[i]..self.starts.items[i + 1]];
                    if (viterbi.isSingleWindow(p, seq.len, fh)) {
                        try self.vit_windows.append(self.gpa, .{ .seq = seq, .start = 0, .end = @intCast(seq.len), .tag = @intCast(i), .rev = false });
                    } else if (viterbi.passSsvWindows(p, vp, seq, false, thresh, vit_p, self.scratch[0..p.rowBytes()], self.vit_scratch[0..vp.scratchShorts()], fh)) {
                        self.ssv_hits.items[i] = true;
                    }
                }
                vp.evalWindowsBatch(self.vit_windows.items, vit_p, self.vit_scratch[0..vp.batchScratchShorts()], self.ssv_hits.items);
            }
            if (sh.opts.strand == .both or sh.opts.strand == .crick) {
                @memset(self.ssv_first_hit.items, none);
                self.scoreSsvPassFirstHit(p, block, count, true, thresh, sh.opts.strand == .both);
                self.vit_windows.clearRetainingCapacity();
                for (self.ssv_first_hit.items, 0..) |fh, i| {
                    if (fh == none) continue;
                    const seq = block[self.starts.items[i]..self.starts.items[i + 1]];
                    if (viterbi.isSingleWindow(p, seq.len, fh)) {
                        try self.vit_windows.append(self.gpa, .{ .seq = seq, .start = 0, .end = @intCast(seq.len), .tag = @intCast(i), .rev = true });
                    } else if (viterbi.passSsvWindows(p, vp, seq, true, thresh, vit_p, self.scratch[0..p.rowBytes()], self.vit_scratch[0..vp.scratchShorts()], fh)) {
                        self.ssv_hits.items[i] = true;
                    }
                }
                vp.evalWindowsBatch(self.vit_windows.items, vit_p, self.vit_scratch[0..vp.batchScratchShorts()], self.ssv_hits.items);
            }
        } else {
            if (sh.opts.strand == .both or sh.opts.strand == .watson) {
                self.scoreSsvPass(p, block, count, false, thresh, false);
            }
            if (sh.opts.strand == .both or sh.opts.strand == .crick) {
                self.scoreSsvPass(p, block, count, true, thresh, sh.opts.strand == .both);
            }
        }
        for (self.ssv_hits.items, 0..) |hit, i| {
            if (hit) try list.append(self.gpa, @intCast(start + i));
        }
    }

    fn scoreSsvPassFirstHit(self: *Worker, p: *const msv.Profile, block: []const u8, count: usize, rev: bool, thresh: u8, skip_hits: bool) void {
        var slots: [n_slots]msv.Profile.SsvSlot = undefined;
        for (&slots, 0..) |*sl, i| sl.* = .initScratch(self.scratch[i * 2 * p.mp ..][0 .. 2 * p.mp], p.mp);
        var active: [n_slots]bool = @splat(false);
        var next_local: usize = 0;
        var live: usize = 0;
        for (&slots, &active) |*sl, *a| {
            if (self.nextSsvTarget(&next_local, count, block, skip_hits)) |t| {
                p.beginSsv(sl, t.seq, rev, thresh, t.id);
                a.* = true;
                live += 1;
            }
        }
        while (live > 0) {
            inline for (0..n_slots) |si| {
                if (active[si]) {
                    const sl = &slots[si];
                    p.stepSsv(sl);
                    if (sl.done()) {
                        if (sl.hit) {
                            const strand_pos = if (sl.rev) sl.seq.len - 1 - sl.pos else sl.pos - 1;
                            self.ssv_first_hit.items[sl.tag] = @intCast(strand_pos);
                        }
                        if (self.nextSsvTarget(&next_local, count, block, skip_hits)) |t| {
                            p.beginSsv(sl, t.seq, rev, thresh, t.id);
                        } else {
                            active[si] = false;
                            live -= 1;
                        }
                    }
                }
            }
        }
    }

    fn scoreSsvPass(self: *Worker, p: *const msv.Profile, block: []const u8, count: usize, rev: bool, thresh: u8, skip_hits: bool) void {
        var slots: [n_slots]msv.Profile.SsvSlot = undefined;
        for (&slots, 0..) |*sl, i| sl.* = .initScratch(self.scratch[i * 2 * p.mp ..][0 .. 2 * p.mp], p.mp);
        var active: [n_slots]bool = @splat(false);
        var next_local: usize = 0;
        var live: usize = 0;
        for (&slots, &active) |*sl, *a| {
            if (self.nextSsvTarget(&next_local, count, block, skip_hits)) |t| {
                p.beginSsv(sl, t.seq, rev, thresh, t.id);
                a.* = true;
                live += 1;
            }
        }
        while (live > 0) {
            inline for (0..n_slots) |si| {
                if (active[si]) {
                    const sl = &slots[si];
                    p.stepSsv(sl);
                    if (sl.done()) {
                        if (sl.hit) self.ssv_hits.items[sl.tag] = true;
                        if (self.nextSsvTarget(&next_local, count, block, skip_hits)) |t| {
                            p.beginSsv(sl, t.seq, rev, thresh, t.id);
                        } else {
                            active[si] = false;
                            live -= 1;
                        }
                    }
                }
            }
        }
    }

    fn nextSsvTarget(self: *Worker, next_local: *usize, count: usize, block: []const u8, skip_hits: bool) ?Target {
        const sh = self.shared;
        while (next_local.* < count) {
            const i = next_local.*;
            next_local.* += 1;
            if (skip_hits and self.ssv_hits.items[i]) continue;
            if (self.masks.items[i] & sh.opts.db_mask == 0) continue;
            const a = self.starts.items[i];
            const b = self.starts.items[i + 1];
            if (a == b) continue;
            return .{ .seq = block[a..b], .id = @intCast(i) };
        }
        return null;
    }

    /// Fill the parts of `buf` (residues lo.. of ids start..end) that hold
    /// selected sequences (v0 raw store).
    fn readSelected(self: *Worker, count: usize, lo: u64) !void {
        const sh = self.shared;
        const max_gap = 1 << 20;
        var run_a: ?u64 = null;
        var run_b: u64 = 0;
        for (0..count) |i| {
            if (self.masks.items[i] & sh.opts.db_mask == 0) continue;
            const a = lo + self.starts.items[i];
            const b = lo + self.starts.items[i + 1];
            if (run_a != null and a <= run_b + max_gap) {
                run_b = b;
                continue;
            }
            if (run_a) |ra| try self.readRange(ra, run_b, lo);
            run_a = a;
            run_b = b;
        }
        if (run_a) |ra| try self.readRange(ra, run_b, lo);
    }

    fn readRange(self: *Worker, a: u64, b: u64, lo: u64) !void {
        if (a == b) return;
        const sh = self.shared;
        try @import("mapped.zig").readAllAt(sh.io, sh.store.res_file.?, self.buf.items[a - lo .. b - lo], a);
    }

    const Target = struct { seq: []const u8, id: u32 };

    fn nextTarget(self: *Worker, next_local: *usize, count: usize, start: usize, block: []const u8) ?Target {
        const sh = self.shared;
        while (next_local.* < count) {
            const i = next_local.*;
            next_local.* += 1;
            if (self.masks.items[i] & sh.opts.db_mask == 0) continue;
            const a = self.starts.items[i];
            const b = self.starts.items[i + 1];
            if (a == b) continue;
            return .{ .seq = block[a..b], .id = @intCast(start + i) };
        }
        return null;
    }

    fn run(self: *Worker) void {
        self.dctx = zstd.DCtx.init();
        defer self.dctx.deinit();
        self.loop() catch |e| {
            self.err = e;
            self.shared.failed.store(true, .release);
        };
    }

    fn loop(self: *Worker) !void {
        const sh = self.shared;
        const store = sh.store;
        if (store.seq_codec == .raw) {
            const n = store.n_unique;
            while (true) {
                const start = sh.next.fetchAdd(sh.effective_chunk, .monotonic);
                if (start >= n) break;
                const end = @min(n, start + sh.effective_chunk);
                const count = end - start;
                if (!store.hasSelected(start, end, sh.opts.db_mask)) {
                    _ = sh.done_units.fetchAdd(count, .monotonic);
                    continue;
                }
                const t0 = Io.Clock.awake.now(sh.io);
                try self.starts.resize(self.gpa, count + 1);
                try self.masks.resize(self.gpa, count);
                const lo = store.fillRangeOffsets(start, end, self.starts.items, self.masks.items);
                const raw_len = self.starts.items[count];
                const block: []const u8 = switch (sh.opts.input_io) {
                    .mmap => store.res_mmap.bytes[@intCast(lo)..@intCast(lo + raw_len)],
                    .read => blk: {
                        try self.buf.resize(self.gpa, raw_len);
                        try self.readSelected(count, lo);
                        break :blk self.buf.items;
                    },
                };
                const t1 = Io.Clock.awake.now(sh.io);
                for (0..count) |i| {
                    if (self.masks.items[i] & sh.opts.db_mask == 0) continue;
                    const len = self.starts.items[i + 1] - self.starts.items[i];
                    if (len == 0) continue;
                    self.residues += len;
                    self.scored += 1;
                }
                for (sh.profiles, self.pass, 0..) |*p, *list, qi| {
                    try self.scoreBlock(p, qi, list, block, start, count);
                }
                const t2 = Io.Clock.awake.now(sh.io);
                self.io_ns += @intCast(t0.durationTo(t1).toNanoseconds());
                self.compute_ns += @intCast(t1.durationTo(t2).toNanoseconds());
                _ = sh.done_units.fetchAdd(count, .monotonic);
            }
        } else {
            const n_chunks = store.chunkCount();
            while (true) {
                const ci = sh.next.fetchAdd(1, .monotonic);
                if (ci >= n_chunks) break;
                const c = store.chunkAt(ci);
                const start: usize = c.id_start;
                const count: usize = c.id_count;
                const end = start + count;
                if (!store.hasSelected(start, end, sh.opts.db_mask)) {
                    _ = sh.done_units.fetchAdd(1, .monotonic);
                    continue;
                }
                const t0 = Io.Clock.awake.now(sh.io);
                try self.starts.resize(self.gpa, count + 1);
                try self.masks.resize(self.gpa, count);
                _ = store.fillRangeOffsets(start, end, self.starts.items, self.masks.items);
                try self.buf.resize(self.gpa, @intCast(c.raw_len));
                try store.readChunk(ci, self.buf.items, &self.comp_buf, &self.exc_buf, &self.dctx, self.gpa);
                const t1 = Io.Clock.awake.now(sh.io);
                for (0..count) |i| {
                    if (self.masks.items[i] & sh.opts.db_mask == 0) continue;
                    const len = self.starts.items[i + 1] - self.starts.items[i];
                    if (len == 0) continue;
                    self.residues += len;
                    self.scored += 1;
                }
                for (sh.profiles, self.pass, 0..) |*p, *list, qi| {
                    try self.scoreBlock(p, qi, list, self.buf.items, start, count);
                }
                const t2 = Io.Clock.awake.now(sh.io);
                self.io_ns += @intCast(t0.durationTo(t1).toNanoseconds());
                self.compute_ns += @intCast(t1.durationTo(t2).toNanoseconds());
                _ = sh.done_units.fetchAdd(1, .monotonic);
            }
        }
    }
};

const n_slots = 6;

fn lessU32(_: void, a: u32, b: u32) bool {
    return a < b;
}

const QuerySummary = struct {
    name: []const u8,
    length: usize,
    passed: usize,
};

const MsvSummary = struct {
    seconds: f64,
    threads: usize,
    gpu: bool,
    max_p: f64,
    vit_p: ?f64,
    input_io: []const u8,
    worker_io_seconds: f64,
    worker_compute_seconds: f64,
    sequences_scored: u64,
    residues_scored: u64,
    queries: []const QuerySummary,
};

pub fn run(gpa: std.mem.Allocator, io: Io, opts: Options, log: *Io.Writer) !void {
    if (opts.gpu and !has_metal) return error.GpuNotSupported;
    const cwd = Io.Dir.cwd();
    var store = try store_mod.SeqStore.open(gpa, io, opts.db_dir, opts.input_io == .mmap);
    defer store.close(gpa);
    const n = store.n_unique;
    const total_units = if (store.seq_codec == .raw) n else store.chunkCount();

    const max_p: f64 = opts.max_p orelse switch (store.alphabet_kind) {
        .amino => 0.001,
        .rna => 0.025,
    };
    const vit_p_opt: ?f64 = if (store.alphabet_kind == .rna) blk: {
        const vp = opts.vit_p orelse 0.006;
        break :blk if (vp > 0) vp else null;
    } else null;
    const effective_chunk: usize = if (store.alphabet_kind == .rna) @min(opts.chunk, 4096) else opts.chunk;

    var hmms = try gpa.alloc(hmm_mod.Hmm, opts.hmm_paths.len);
    defer gpa.free(hmms);
    var profiles = try gpa.alloc(msv.Profile, opts.hmm_paths.len);
    defer gpa.free(profiles);
    var hmms_loaded: usize = 0;
    defer for (hmms[0..hmms_loaded], profiles[0..hmms_loaded]) |*h, *p| {
        p.deinit(gpa);
        h.deinit(gpa);
    };
    var max_mp: usize = 0;
    for (opts.hmm_paths, 0..) |path, i| {
        const text = try cwd.readFileAlloc(io, path, gpa, .limited(256 << 20));
        defer gpa.free(text);
        var h = try hmm_mod.parse(gpa, text);
        errdefer h.deinit(gpa);
        if (h.alphabet_kind != store.alphabet_kind) return error.AlphabetMismatch;
        hmms[i] = h;
        profiles[i] = try msv.Profile.init(gpa, &hmms[i]);
        hmms_loaded += 1;
        max_mp = @max(max_mp, n_slots * profiles[i].rowBytes());
    }

    var vit_profiles_storage: []viterbi.VitProfile = &.{};
    var vits_loaded: usize = 0;
    var max_vit_shorts: usize = 0;
    if (vit_p_opt != null) {
        vit_profiles_storage = try gpa.alloc(viterbi.VitProfile, hmms.len);
        for (hmms, vit_profiles_storage) |*h, *vp| {
            vp.* = try viterbi.VitProfile.init(gpa, h);
            vits_loaded += 1;
            max_vit_shorts = @max(max_vit_shorts, vp.batchScratchShorts());
        }
    }
    defer {
        for (vit_profiles_storage[0..vits_loaded]) |*vp| vp.deinit(gpa);
        if (vit_profiles_storage.len > 0) gpa.free(vit_profiles_storage);
    }
    const vit_profiles: ?[]const viterbi.VitProfile = if (vit_p_opt != null) vit_profiles_storage else null;

    const n_threads = if (opts.threads > 0) opts.threads else try std.Thread.getCpuCount();
    const vit_threads = if (opts.cpu_with_gpu == 0) @max(1, n_threads -| 1) else @min(8, n_threads);
    var shared: Shared = .{
        .profiles = profiles,
        .vit_profiles = vit_profiles,
        .io = io,
        .store = &store,
        .total_units = total_units,
        .max_p = max_p,
        .vit_p = vit_p_opt,
        .vit_threads = vit_threads,
        .effective_chunk = effective_chunk,
        .opts = &opts,
    };
    const workers = try gpa.alloc(Worker, n_threads);
    defer gpa.free(workers);
    for (workers) |*w| {
        w.* = .{
            .gpa = gpa,
            .shared = &shared,
            .pass = try gpa.alloc(std.ArrayList(u32), profiles.len),
            .scratch = try gpa.alloc(u8, max_mp),
            .vit_scratch = if (max_vit_shorts > 0) try gpa.alloc(i16, max_vit_shorts) else &.{},
        };
        for (w.pass) |*l| l.* = .empty;
    }
    defer for (workers) |*w| {
        for (w.pass) |*l| l.deinit(gpa);
        gpa.free(w.pass);
        w.buf.deinit(gpa);
        w.comp_buf.deinit(gpa);
        w.exc_buf.deinit(gpa);
        w.starts.deinit(gpa);
        w.masks.deinit(gpa);
        w.ssv_hits.deinit(gpa);
        w.ssv_first_hit.deinit(gpa);
        w.vit_windows.deinit(gpa);
        gpa.free(w.scratch);
        if (w.vit_scratch.len > 0) gpa.free(w.vit_scratch);
    };

    if (vit_p_opt) |vp| {
        try log.print("msv: {d} queries, {d} sequences ({t}, {t}/{t}), {d} threads, max_p={e}, vit_p={e}\n", .{ profiles.len, n, store.alphabet_kind, store.seq_order, store.seq_codec, n_threads, max_p, vp });
    } else {
        try log.print("msv: {d} queries, {d} sequences ({t}, {t}/{t}), {d} threads, max_p={e}\n", .{ profiles.len, n, store.alphabet_kind, store.seq_order, store.seq_codec, n_threads, max_p });
    }
    try log.flush();
    const t0 = Io.Clock.awake.now(io);
    const threads = try gpa.alloc(std.Thread, n_threads);
    defer gpa.free(threads);
    var gpu: GpuRunner = .{ .gpa = gpa, .io = io, .shared = &shared, .pass = undefined, .log_buf = .init(gpa) };
    defer gpu.log_buf.deinit();
    var gpu_thread: ?std.Thread = null;
    if (opts.gpu) {
        gpu.pass = try gpa.alloc(std.ArrayList(u32), profiles.len);
        for (gpu.pass) |*l| l.* = .empty;
        gpu_thread = try std.Thread.spawn(.{}, GpuRunner.run, .{&gpu});
    }
    defer if (opts.gpu) {
        for (gpu.pass) |*l| l.deinit(gpa);
        gpa.free(gpu.pass);
    };
    const cpu_threads = if (opts.gpu) @min(opts.cpu_with_gpu, n_threads) else n_threads;
    for (workers[0..cpu_threads], threads[0..cpu_threads]) |*w, *t| t.* = try std.Thread.spawn(.{}, Worker.run, .{w});

    // Progress until all chunks are claimed and finished.
    var last_report: usize = 0;
    const step = @max(1, total_units / 20);
    while (shared.done_units.load(.monotonic) < total_units and !shared.failed.load(.acquire)) {
        try io.sleep(.fromMilliseconds(100), .awake);
        const done = shared.done_units.load(.monotonic);
        if (done - last_report >= step or done == total_units) {
            last_report = done;
            const s = secondsSince(io, t0);
            try log.print("msv: {d:.1}% {d:.0} s\n", .{ 100 * @as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(@max(1, total_units))), s });
            try log.flush();
        }
    }
    for (threads[0..cpu_threads]) |t| t.join();
    if (gpu_thread) |t| t.join();
    if (gpu.log_buf.written().len > 0) {
        try log.writeAll(gpu.log_buf.written());
        try log.flush();
    }
    const elapsed = secondsSince(io, t0);
    for (workers) |w| if (w.err) |e| return e;
    if (gpu.err) |e| return e;
    if (opts.gpu) {
        try log.print("msv: GPU took {d} chunks ({d} sequences), first read {d:.1} s, waited for reads {d:.1} s, kernel {d:.1} s, {d} retries\n", .{ gpu.result.chunks, gpu.result.scored, gpu.result.read_seconds, gpu.result.read_wait_seconds, gpu.result.gpu_seconds, gpu.result.retries });
    }

    var out = cwd.openDir(io, opts.out_dir, .{}) catch |e| switch (e) {
        error.FileNotFound => blk: {
            try cwd.createDirPath(io, opts.out_dir);
            break :blk try cwd.openDir(io, opts.out_dir, .{});
        },
        else => return e,
    };
    defer out.close(io);

    var residues: u64 = 0;
    var scored: u64 = 0;
    var io_ns: u64 = 0;
    var compute_ns: u64 = 0;
    for (workers) |w| {
        residues += w.residues;
        scored += w.scored;
        io_ns += w.io_ns;
        compute_ns += w.compute_ns;
    }
    residues += gpu.result.residues;
    scored += gpu.result.scored;
    const io_s = @as(f64, @floatFromInt(io_ns)) / 1e9;
    const compute_s = @as(f64, @floatFromInt(compute_ns)) / 1e9;
    var total_cells: f64 = 0;
    const query_summaries = try gpa.alloc(QuerySummary, profiles.len);
    defer gpa.free(query_summaries);
    for (profiles, query_summaries, 0..) |*p, *qs, qi| {
        var merged: std.ArrayList(u32) = .empty;
        defer merged.deinit(gpa);
        for (workers) |w| try merged.appendSlice(gpa, w.pass[qi].items);
        if (opts.gpu) try merged.appendSlice(gpa, gpu.pass[qi].items);
        std.mem.sortUnstable(u32, merged.items, {}, lessU32);
        var name_buf: [256]u8 = undefined;
        const fname = try std.fmt.bufPrint(&name_buf, "{s}.pass", .{p.name});
        const f = try out.createFile(io, fname, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, std.mem.sliceAsBytes(merged.items));
        total_cells += @as(f64, @floatFromInt(residues)) * @as(f64, @floatFromInt(p.m));
        qs.* = .{ .name = p.name, .length = p.m, .passed = merged.items.len };
        try log.print("msv: {s} (M={d}) passed={d}\n", .{ p.name, p.m, merged.items.len });
    }
    var summary: std.ArrayList(u8) = .empty;
    defer summary.deinit(gpa);
    var sw: Io.Writer.Allocating = .fromArrayList(gpa, &summary);
    try std.json.Stringify.value(MsvSummary{
        .seconds = elapsed,
        .threads = n_threads,
        .gpu = opts.gpu,
        .max_p = max_p,
        .vit_p = vit_p_opt,
        .input_io = @tagName(opts.input_io),
        .worker_io_seconds = io_s,
        .worker_compute_seconds = compute_s,
        .sequences_scored = scored,
        .residues_scored = residues,
        .queries = query_summaries,
    }, .{ .whitespace = .indent_2 }, &sw.writer);
    try sw.writer.writeByte('\n');
    summary = sw.toArrayList();
    const sf = try out.createFile(io, "msv.json", .{});
    defer sf.close(io);
    try sf.writeStreamingAll(io, summary.items);
    const compute_rate = if (compute_s > 0) total_cells / compute_s / 1e9 else 0;
    try log.print("msv: done in {d:.1} s, {d:.1} Gcells/s total; worker time io={d:.0} s compute={d:.0} s, {d:.2} Gcells/s per compute-second\n", .{ elapsed, total_cells / @max(elapsed, 1e-9) / 1e9, io_s, compute_s, compute_rate });
    try log.flush();
}

fn secondsSince(io: Io, t0: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) / 1e9;
}

test "build, dump, msv (CPU and GPU), and extract agree end-to-end" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const build_db = @import("build_db.zig");
    const dump_mod = @import("dump.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    // Write two small FASTA databases with one shared sequence and a hit to our query.
    const query = "MKTAYIAKQRQISFVKSHFSRQLEERLGLI";
    const fa1 = try std.fmt.allocPrint(gpa, "{s}/db1.fa", .{root});
    defer gpa.free(fa1);
    const fa2 = try std.fmt.allocPrint(gpa, "{s}/db2.fa", .{root});
    defer gpa.free(fa2);
    {
        const f = try tmp.dir.createFile(io, "db1.fa", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, ">hit1 desc\n" ++ query ++ "AAAA\n>decoy1\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n");
    }
    {
        const f = try tmp.dir.createFile(io, "db2.fa", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, ">shared\n" ++ query ++ "AAAA\n>decoy2\nWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW\n");
    }

    const store = try std.fmt.allocPrint(gpa, "{s}/store", .{root});
    defer gpa.free(store);
    var discard_buf: [256]u8 = undefined;
    var discard = Io.Writer.Discarding.init(&discard_buf);
    try build_db.build(gpa, gpa, io, .{
        .out_dir = store,
        .inputs = &.{ .{ .name = "db1", .path = fa1 }, .{ .name = "db2", .path = fa2 } },
        .capacity_log2 = 8,
    }, &discard.writer);

    // Roundtrip dump check for db1.
    var dump_out: Io.Writer.Allocating = .init(gpa);
    defer dump_out.deinit();
    const n_dumped = try dump_mod.dump(gpa, io, store, "db1", &dump_out.writer);
    try std.testing.expectEqual(@as(u64, 2), n_dumped);
    try std.testing.expectEqualStrings(">hit1 desc\n" ++ query ++ "AAAA\n>decoy1\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n", dump_out.written());

    // Build a minimal valid HMMER3 amino model matching `query`.
    const hmm_path = try std.fmt.allocPrint(gpa, "{s}/q.hmm", .{root});
    defer gpa.free(hmm_path);
    {
        var hmm_text: Io.Writer.Allocating = .init(gpa);
        defer hmm_text.deinit();
        const w = &hmm_text.writer;
        try w.writeAll("HMMER3/f [3.4 | Aug 2023]\nNAME  qtest\nLENG  30\nALPH  amino\nSTATS LOCAL MSV       -8.0000  0.70000\nHMM          A C D E F G H I K L M N P Q R S T V W Y\n            m->m m->i m->d i->m i->i d->m d->d\n");
        const alphabet = @import("alphabet.zig");
        for (query, 0..) |ch, k| {
            const target_code = alphabet.map[ch];
            try w.print("{d:>6}", .{k + 1});
            for (0..20) |x| {
                const neg_log: f64 = if (x == target_code) -@log(@as(f64, 0.81)) else -@log(@as(f64, 0.01));
                try w.print(" {d:.5}", .{neg_log});
            }
            try w.writeAll(" 1 a - - -\n");
            for (0..20) |_| try w.writeAll(" 2.99573");
            try w.writeAll("\n 0 0 0 0 0 0 0\n");
        }
        try w.writeAll("//\n");
        const hf = try tmp.dir.createFile(io, "q.hmm", .{});
        defer hf.close(io);
        try hf.writeStreamingAll(io, hmm_text.written());
    }

    const out_cpu = try std.fmt.allocPrint(gpa, "{s}/out_cpu", .{root});
    defer gpa.free(out_cpu);
    try run(gpa, io, .{
        .db_dir = store,
        .out_dir = out_cpu,
        .hmm_paths = &.{hmm_path},
        .max_p = 1e-3,
        .threads = 2,
    }, &discard.writer);

    const cpu_pass_path = try std.fmt.allocPrint(gpa, "{s}/qtest.pass", .{out_cpu});
    defer gpa.free(cpu_pass_path);
    const cpu_pass = try Io.Dir.cwd().readFileAlloc(io, cpu_pass_path, gpa, .limited(1 << 20));
    defer gpa.free(cpu_pass);
    try std.testing.expectEqual(@as(usize, 4), cpu_pass.len); // exactly 1 hit (id 0)
    try std.testing.expectEqual(@as(u32, 0), std.mem.readInt(u32, cpu_pass[0..4], .little));

    // Verify extract returns only the passing record.
    var set = try dump_mod.loadPass(gpa, io, cpu_pass_path, 3);
    defer set.deinit(gpa);
    var ext_out: Io.Writer.Allocating = .init(gpa);
    defer ext_out.deinit();
    const n_ext = try dump_mod.extract(gpa, io, store, "db2", &set, 2, &ext_out.writer);
    try std.testing.expectEqual(@as(u64, 1), n_ext);
    try std.testing.expectEqualStrings(">shared\n" ++ query ++ "AAAA\n", ext_out.written());

    // On macOS (Metal) or Linux (CUDA), verify GPU scan produces the exact same pass bytes as CPU scan.
    if (has_metal) {
        const out_gpu = try std.fmt.allocPrint(gpa, "{s}/out_gpu", .{root});
        defer gpa.free(out_gpu);
        var gpu_ok = true;
        run(gpa, io, .{
            .db_dir = store,
            .out_dir = out_gpu,
            .hmm_paths = &.{hmm_path},
            .max_p = 1e-3,
            .gpu = true,
            .cpu_with_gpu = 0,
        }, &discard.writer) catch |err| switch (err) {
            error.NoMetalDevice => gpu_ok = false,
            else => return err,
        };
        if (gpu_ok) {
            const gpu_pass_path = try std.fmt.allocPrint(gpa, "{s}/qtest.pass", .{out_gpu});
            defer gpa.free(gpu_pass_path);
            const gpu_pass = try Io.Dir.cwd().readFileAlloc(io, gpu_pass_path, gpa, .limited(1 << 20));
            defer gpa.free(gpu_pass);
            try std.testing.expectEqualSlices(u8, cpu_pass, gpu_pass);
        }
    }

    // Verify compact -> v1 (base20 + mask_len, and zstd + mask_len if libzstd present)
    // preserves dump, extract, and CPU/GPU MSV pass sets identically.
    if (zstd.hasCompressor()) {
        const compact_mod = @import("compact.zig");
        for ([_]struct { order: store_mod.SeqOrder, codec: store_mod.SeqCodec }{
            .{ .order = .mask_len, .codec = .zstd },
            .{ .order = .mask_len, .codec = .base20 },
            .{ .order = .source, .codec = .zstd },
        }) |cfg| {
            const v1_dir = try std.fmt.allocPrint(gpa, "{s}/v1_{t}_{t}", .{ root, cfg.order, cfg.codec });
            defer gpa.free(v1_dir);
            try compact_mod.compact(gpa, io, .{
                .src_dir = store,
                .dst_dir = v1_dir,
                .seq_order = cfg.order,
                .seq_codec = cfg.codec,
                .chunk_bytes = 64,
                .hdr_block_recs = 1,
                .threads = 2,
            }, &discard.writer);

            var v1_dump: Io.Writer.Allocating = .init(gpa);
            defer v1_dump.deinit();
            try std.testing.expectEqual(@as(u64, 2), try dump_mod.dump(gpa, io, v1_dir, "db1", &v1_dump.writer));
            try std.testing.expectEqualStrings(">hit1 desc\n" ++ query ++ "AAAA\n>decoy1\nACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n", v1_dump.written());

            const out_v1_cpu = try std.fmt.allocPrint(gpa, "{s}/out_cpu_{t}_{t}", .{ root, cfg.order, cfg.codec });
            defer gpa.free(out_v1_cpu);
            try run(gpa, io, .{ .db_dir = v1_dir, .out_dir = out_v1_cpu, .hmm_paths = &.{hmm_path}, .max_p = 1e-3, .threads = 2 }, &discard.writer);
            const v1_pass_path = try std.fmt.allocPrint(gpa, "{s}/qtest.pass", .{out_v1_cpu});
            defer gpa.free(v1_pass_path);
            var v1_set = try dump_mod.loadPass(gpa, io, v1_pass_path, 3);
            defer v1_set.deinit(gpa);
            var v1_ext: Io.Writer.Allocating = .init(gpa);
            defer v1_ext.deinit();
            try std.testing.expectEqual(@as(u64, 1), try dump_mod.extract(gpa, io, v1_dir, "db2", &v1_set, 2, &v1_ext.writer));
            try std.testing.expectEqualStrings(">shared\n" ++ query ++ "AAAA\n", v1_ext.written());

            if (has_metal) {
                const out_v1_gpu = try std.fmt.allocPrint(gpa, "{s}/out_gpu_{t}_{t}", .{ root, cfg.order, cfg.codec });
                defer gpa.free(out_v1_gpu);
                var gpu_ok = true;
                run(gpa, io, .{ .db_dir = v1_dir, .out_dir = out_v1_gpu, .hmm_paths = &.{hmm_path}, .max_p = 1e-3, .gpu = true, .cpu_with_gpu = 0 }, &discard.writer) catch |err| switch (err) {
                    error.NoMetalDevice => gpu_ok = false,
                    else => return err,
                };
                if (gpu_ok) {
                    const v1_cpu_p = try Io.Dir.cwd().readFileAlloc(io, v1_pass_path, gpa, .limited(1 << 20));
                    defer gpa.free(v1_cpu_p);
                    const v1_gpu_path = try std.fmt.allocPrint(gpa, "{s}/qtest.pass", .{out_v1_gpu});
                    defer gpa.free(v1_gpu_path);
                    const v1_gpu_p = try Io.Dir.cwd().readFileAlloc(io, v1_gpu_path, gpa, .limited(1 << 20));
                    defer gpa.free(v1_gpu_p);
                    try std.testing.expectEqualSlices(u8, v1_cpu_p, v1_gpu_p);
                }
            }
        }
    }
}

test "RNA build, dump, SSV (CPU and GPU, both strands), compact, and extract agree end-to-end" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const build_db = @import("build_db.zig");
    const dump_mod = @import("dump.zig");
    const alphabet = @import("alphabet.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    const query = "AACUCCGGAAUGUUCCCAGGUACAAUCCUGGCCAAUUUGGGCCAAACCGGUUGGCA";
    // DNA T-version and reverse-complement of query.
    var dna_q: [query.len]u8 = undefined;
    var rc_q: [query.len]u8 = undefined;
    for (query, 0..) |ch, i| {
        dna_q[i] = if (ch == 'U') 'T' else ch;
        rc_q[query.len - 1 - i] = alphabet.Kind.rna.decode(alphabet.rna_complement[alphabet.rna_map[ch]]);
    }
    const fa1_body = try std.fmt.allocPrint(gpa, ">fwd_dna\n{s}\n>rev_comp\n{s}\n>syn_test\nacgtuXI-.\n>decoy\nAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n", .{ dna_q, rc_q });
    defer gpa.free(fa1_body);
    {
        const f = try tmp.dir.createFile(io, "rna1.fa", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, fa1_body);
    }
    const fa1 = try std.fmt.allocPrint(gpa, "{s}/rna1.fa", .{root});
    defer gpa.free(fa1);
    const store = try std.fmt.allocPrint(gpa, "{s}/rna_store", .{root});
    defer gpa.free(store);

    var discard_buf: [256]u8 = undefined;
    var discard = Io.Writer.Discarding.init(&discard_buf);
    try build_db.build(gpa, gpa, io, .{
        .out_dir = store,
        .alphabet_kind = .rna,
        .inputs = &.{.{ .name = "rfam", .path = fa1 }},
        .capacity_log2 = 8,
    }, &discard.writer);

    var dump_out: Io.Writer.Allocating = .init(gpa);
    defer dump_out.deinit();
    try std.testing.expectEqual(@as(u64, 4), try dump_mod.dump(gpa, io, store, "rfam", &dump_out.writer));
    const expected_dump = try std.fmt.allocPrint(gpa, ">fwd_dna\n{s}\n>rev_comp\n{s}\n>syn_test\nACGUUNA--\n>decoy\nAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n", .{ query, rc_q });
    defer gpa.free(expected_dump);
    try std.testing.expectEqualStrings(expected_dump, dump_out.written());

    // Build a minimal valid HMMER3 RNA model matching `query`.
    const hmm_path = try std.fmt.allocPrint(gpa, "{s}/rna.hmm", .{root});
    defer gpa.free(hmm_path);
    {
        var hmm_text: Io.Writer.Allocating = .init(gpa);
        defer hmm_text.deinit();
        const w = &hmm_text.writer;
        try w.print("HMMER3/f [3.4 | Aug 2023]\nNAME  rnatest\nLENG  {d}\nMAXL  139\nALPH  RNA\nSTATS LOCAL MSV       -9.1329  0.76810\nSTATS LOCAL VITERBI  -10.7748  0.76810\nHMM          A C G U\n            m->m m->i m->d i->m i->i d->m d->d\n  COMPO   1.38629 1.38629 1.38629 1.38629\n          1.38629 1.38629 1.38629 1.38629\n          0.06454 3.46574 3.46574 1.38629 0.28768 1.38629 0.28768\n", .{query.len});
        for (query, 0..) |ch, k| {
            const target_code = alphabet.rna_map[ch];
            try w.print("{d:>6}", .{k + 1});
            for (0..4) |x| {
                const neg_log: f64 = if (x == target_code) -@log(@as(f64, 0.61)) else -@log(@as(f64, 0.13));
                try w.print(" {d:.5}", .{neg_log});
            }
            if (k + 1 < query.len) {
                try w.writeAll(" - a - - -\n 1.38629 1.38629 1.38629 1.38629\n 0.06454 3.46574 3.46574 1.38629 0.28768 1.38629 0.28768\n");
            } else {
                try w.writeAll(" - a - - -\n 1.38629 1.38629 1.38629 1.38629\n 0 * * 1.38629 0.28768 * *\n");
            }
        }
        try w.writeAll("//\n");
        const hf = try tmp.dir.createFile(io, "rna.hmm", .{});
        defer hf.close(io);
        try hf.writeStreamingAll(io, hmm_text.written());
    }

    for ([_]struct { strand: msv.Strand, vit_p: f64, expected_len: usize, expected_id: u32 }{
        .{ .strand = .both, .vit_p = 0.01, .expected_len = 8, .expected_id = 0 },
        .{ .strand = .watson, .vit_p = 0.01, .expected_len = 4, .expected_id = 0 },
        .{ .strand = .crick, .vit_p = 0.01, .expected_len = 4, .expected_id = 1 },
        .{ .strand = .both, .vit_p = 0, .expected_len = 8, .expected_id = 0 },
    }) |tc| {
        const out_cpu = try std.fmt.allocPrint(gpa, "{s}/rna_cpu_{t}_{d}", .{ root, tc.strand, @as(u32, @intFromFloat(tc.vit_p * 1000)) });
        defer gpa.free(out_cpu);
        try run(gpa, io, .{ .db_dir = store, .out_dir = out_cpu, .hmm_paths = &.{hmm_path}, .max_p = 1e-3, .vit_p = tc.vit_p, .strand = tc.strand, .threads = 2 }, &discard.writer);
        const cpu_pass_path = try std.fmt.allocPrint(gpa, "{s}/rnatest.pass", .{out_cpu});
        defer gpa.free(cpu_pass_path);
        const cpu_pass = try Io.Dir.cwd().readFileAlloc(io, cpu_pass_path, gpa, .limited(1 << 20));
        defer gpa.free(cpu_pass);
        try std.testing.expectEqual(tc.expected_len, cpu_pass.len);
        try std.testing.expectEqual(tc.expected_id, std.mem.readInt(u32, cpu_pass[0..4], .little));

        if (has_metal) {
            const out_gpu = try std.fmt.allocPrint(gpa, "{s}/rna_gpu_{t}_{d}", .{ root, tc.strand, @as(u32, @intFromFloat(tc.vit_p * 1000)) });
            defer gpa.free(out_gpu);
            var gpu_ok = true;
            run(gpa, io, .{ .db_dir = store, .out_dir = out_gpu, .hmm_paths = &.{hmm_path}, .max_p = 1e-3, .vit_p = tc.vit_p, .strand = tc.strand, .gpu = true, .cpu_with_gpu = 0 }, &discard.writer) catch |err| switch (err) {
                error.NoMetalDevice => gpu_ok = false,
                else => return err,
            };
            if (gpu_ok) {
                const gpu_pass_path = try std.fmt.allocPrint(gpa, "{s}/rnatest.pass", .{out_gpu});
                defer gpa.free(gpu_pass_path);
                const gpu_pass = try Io.Dir.cwd().readFileAlloc(io, gpu_pass_path, gpa, .limited(1 << 20));
                defer gpa.free(gpu_pass);
                try std.testing.expectEqualSlices(u8, cpu_pass, gpu_pass);
            }
        }
    }

    if (zstd.hasCompressor()) {
        const compact_mod = @import("compact.zig");
        const v1_dir = try std.fmt.allocPrint(gpa, "{s}/rna_v1", .{root});
        defer gpa.free(v1_dir);
        try compact_mod.compact(gpa, io, .{
            .src_dir = store,
            .dst_dir = v1_dir,
            .seq_order = .mask_len,
            .seq_codec = .zstd,
            .chunk_bytes = 64,
            .hdr_block_recs = 2,
            .threads = 2,
        }, &discard.writer);
        var v1_dump: Io.Writer.Allocating = .init(gpa);
        defer v1_dump.deinit();
        try std.testing.expectEqual(@as(u64, 4), try dump_mod.dump(gpa, io, v1_dir, "rfam", &v1_dump.writer));
        try std.testing.expectEqualStrings(expected_dump, v1_dump.written());

        const out_v1_cpu = try std.fmt.allocPrint(gpa, "{s}/rna_v1_cpu", .{root});
        defer gpa.free(out_v1_cpu);
        try run(gpa, io, .{ .db_dir = v1_dir, .out_dir = out_v1_cpu, .hmm_paths = &.{hmm_path}, .max_p = 1e-3, .strand = .both, .threads = 2 }, &discard.writer);
        const v1_pass_path = try std.fmt.allocPrint(gpa, "{s}/rnatest.pass", .{out_v1_cpu});
        defer gpa.free(v1_pass_path);
        const v1_cpu_p = try Io.Dir.cwd().readFileAlloc(io, v1_pass_path, gpa, .limited(1 << 20));
        defer gpa.free(v1_cpu_p);
        try std.testing.expectEqual(@as(usize, 8), v1_cpu_p.len);

        if (has_metal) {
            const out_v1_gpu = try std.fmt.allocPrint(gpa, "{s}/rna_v1_gpu", .{root});
            defer gpa.free(out_v1_gpu);
            var gpu_ok = true;
            run(gpa, io, .{ .db_dir = v1_dir, .out_dir = out_v1_gpu, .hmm_paths = &.{hmm_path}, .max_p = 1e-3, .strand = .both, .gpu = true, .cpu_with_gpu = 0 }, &discard.writer) catch |err| switch (err) {
                error.NoMetalDevice => gpu_ok = false,
                else => return err,
            };
            if (gpu_ok) {
                const v1_gpu_path = try std.fmt.allocPrint(gpa, "{s}/rnatest.pass", .{out_v1_gpu});
                defer gpa.free(v1_gpu_path);
                const v1_gpu_p = try Io.Dir.cwd().readFileAlloc(io, v1_gpu_path, gpa, .limited(1 << 20));
                defer gpa.free(v1_gpu_p);
                try std.testing.expectEqualSlices(u8, v1_cpu_p, v1_gpu_p);
            }
        }
    }
}
