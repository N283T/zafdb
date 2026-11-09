//! Multi-query, multithreaded MSV scan over the unique sequences of a zafdb.
//!
//! Every unique sequence is read once and scored against all queries while
//! it is in cache. For each query the ids of sequences whose MSV P-value is
//! at most `max_p` are written, sorted, to `<out>/<query>.pass` (u32 LE).

const std = @import("std");
const Io = std.Io;
const hmm_mod = @import("hmm.zig");
const msv = @import("msv.zig");
const Mapped = @import("mapped.zig").Mapped;
const gpu_scan = @import("gpu_scan.zig");

pub const Options = struct {
    db_dir: []const u8,
    out_dir: []const u8,
    hmm_paths: []const []const u8,
    max_p: f64 = 0.001,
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
    log: *Io.Writer,
    result: gpu_scan.Result = .{},
    err: ?anyerror = null,

    fn run(self: *GpuRunner) void {
        const sh = self.shared;
        // The GPU path logs only at setup; give it a private writer so that
        // it does not race with the progress output of the main thread.
        var buf: [4096]u8 = undefined;
        var w = Io.File.stderr().writerStreaming(self.io, &buf);
        self.result = gpu_scan.scan(self.gpa, self.io, sh.profiles, sh.res_file, sh.off, sh.mask, sh.opts.db_mask, sh.opts.max_p, self.pass, &sh.next, &sh.done_seqs, &w.interface) catch |e| {
            self.err = e;
            w.interface.flush() catch {};
            // A chunk the GPU claimed is lost, so the scan cannot complete.
            sh.failed.store(true, .release);
            return;
        };
        w.interface.flush() catch {};
    }
};

/// How workers obtain residues. `mmap` faults pages in on demand, which
/// becomes storage-bound once seq.res exceeds the page cache; `read` issues
/// one large positional read per chunk into a worker-owned buffer.
pub const InputIo = enum { read, mmap };

const Shared = struct {
    profiles: []const msv.Profile,
    io: Io,
    res: []const u8,
    res_file: Io.File,
    off: Mapped,
    mask: []const u8,
    n: usize,
    opts: *const Options,
    next: std.atomic.Value(usize) = .init(0),
    done_seqs: std.atomic.Value(usize) = .init(0),
    /// Set when a worker or the GPU runner fails; the main thread stops waiting.
    failed: std.atomic.Value(bool) = .init(false),
};

const Worker = struct {
    gpa: std.mem.Allocator,
    shared: *Shared,
    pass: []std.ArrayList(u32),
    scratch: []u8,
    buf: std.ArrayList(u8) = .empty,
    io_ns: u64 = 0,
    compute_ns: u64 = 0,
    residues: u64 = 0,
    scored: u64 = 0,
    err: ?anyerror = null,

    /// Score ids start..end of `block` against one profile, keeping
    /// `n_slots` targets in flight.
    fn scoreBlock(self: *Worker, p: *const msv.Profile, list: *std.ArrayList(u32), block: []const u8, lo: u64, start: usize, end: usize) !void {
        const sh = self.shared;
        var slots: [n_slots]msv.Profile.Slot = undefined;
        for (&slots, 0..) |*sl, i| sl.* = .initScratch(self.scratch[i * 2 * p.mp ..][0 .. 2 * p.mp], p.mp);
        var active: [n_slots]bool = @splat(false);
        var next = start;
        var live: usize = 0;
        for (&slots, &active) |*sl, *a| {
            if (self.nextTarget(&next, end, block, lo)) |t| {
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
                        if (p.pvalue(p.finish(sl), sl.seq.len) <= sh.opts.max_p) try list.append(self.gpa, sl.tag);
                        if (self.nextTarget(&next, end, block, lo)) |t| {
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

    /// Fill the parts of `buf` (residues lo.. of ids start..end) that hold
    /// selected sequences. Runs of selected sequences closer than `max_gap`
    /// bytes are read together; with every database selected this is one
    /// read for the whole chunk. Unselected parts are left unread.
    fn readSelected(self: *Worker, start: usize, end: usize, lo: u64) !void {
        const sh = self.shared;
        const max_gap = 1 << 20;
        var run_a: ?u64 = null;
        var run_b: u64 = 0;
        for (start..end) |id| {
            if (sh.mask[id] & sh.opts.db_mask == 0) continue;
            const a = sh.off.u64At(id);
            const b = sh.off.u64At(id + 1);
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
        try @import("mapped.zig").readAllAt(sh.io, sh.res_file, self.buf.items[a - lo .. b - lo], a);
    }

    const Target = struct { seq: []const u8, id: u32 };

    fn nextTarget(self: *Worker, next: *usize, end: usize, block: []const u8, lo: u64) ?Target {
        const sh = self.shared;
        while (next.* < end) {
            const id = next.*;
            next.* += 1;
            if (sh.mask[id] & sh.opts.db_mask == 0) continue;
            const a = sh.off.u64At(id) - lo;
            const b = sh.off.u64At(id + 1) - lo;
            if (a == b) continue;
            return .{ .seq = block[a..b], .id = @intCast(id) };
        }
        return null;
    }

    fn run(self: *Worker) void {
        self.loop() catch |e| {
            self.err = e;
            self.shared.failed.store(true, .release);
        };
    }

    fn loop(self: *Worker) !void {
        const sh = self.shared;
        while (true) {
            const start = sh.next.fetchAdd(sh.opts.chunk, .monotonic);
            if (start >= sh.n) break;
            const end = @min(sh.n, start + sh.opts.chunk);
            const lo = sh.off.u64At(start);
            const hi = sh.off.u64At(end);
            const t0 = Io.Clock.awake.now(sh.io);
            const block: []const u8 = switch (sh.opts.input_io) {
                .mmap => sh.res[lo..hi],
                .read => blk: {
                    try self.buf.resize(self.gpa, hi - lo);
                    try self.readSelected(start, end, lo);
                    break :blk self.buf.items;
                },
            };
            const t1 = Io.Clock.awake.now(sh.io);
            for (start..end) |id| {
                if (sh.mask[id] & sh.opts.db_mask == 0) continue;
                const n = sh.off.u64At(id + 1) - sh.off.u64At(id);
                if (n == 0) continue;
                self.residues += n;
                self.scored += 1;
            }
            for (sh.profiles, self.pass) |*p, *list| {
                try self.scoreBlock(p, list, block, lo, start, end);
            }
            const t2 = Io.Clock.awake.now(sh.io);
            self.io_ns += @intCast(t0.durationTo(t1).toNanoseconds());
            self.compute_ns += @intCast(t1.durationTo(t2).toNanoseconds());
            _ = sh.done_seqs.fetchAdd(end - start, .monotonic);
        }
    }
};

const n_slots = 6;

fn lessU32(_: void, a: u32, b: u32) bool {
    return a < b;
}

pub fn run(gpa: std.mem.Allocator, io: Io, opts: Options, log: *Io.Writer) !void {
    const cwd = Io.Dir.cwd();
    var db = try cwd.openDir(io, opts.db_dir, .{});
    defer db.close(io);
    const off = try Mapped.open(io, db, "seq.off");
    defer off.close();
    const res: Mapped = if (opts.input_io == .mmap) try Mapped.open(io, db, "seq.res") else .{ .bytes = &.{} };
    defer res.close();
    const res_file = try db.openFile(io, "seq.res", .{});
    defer res_file.close(io);
    const mask = try Mapped.open(io, db, "seq.mask");
    defer mask.close();
    const n = mask.bytes.len;
    if (off.bytes.len != (n + 1) * 8) return error.InconsistentDatabase;

    var hmms = try gpa.alloc(hmm_mod.Hmm, opts.hmm_paths.len);
    defer gpa.free(hmms);
    var profiles = try gpa.alloc(msv.Profile, opts.hmm_paths.len);
    defer gpa.free(profiles);
    var max_mp: usize = 0;
    for (opts.hmm_paths, 0..) |path, i| {
        const text = try cwd.readFileAlloc(io, path, gpa, .limited(256 << 20));
        defer gpa.free(text);
        hmms[i] = try hmm_mod.parse(gpa, text);
        profiles[i] = try msv.Profile.init(gpa, &hmms[i]);
        max_mp = @max(max_mp, n_slots * profiles[i].rowBytes());
    }
    defer for (hmms, profiles) |*h, *p| {
        p.deinit(gpa);
        h.deinit(gpa);
    };

    const n_threads = if (opts.threads > 0) opts.threads else try std.Thread.getCpuCount();
    var shared: Shared = .{ .profiles = profiles, .io = io, .res = res.bytes, .res_file = res_file, .off = off, .mask = mask.bytes, .n = n, .opts = &opts };
    const workers = try gpa.alloc(Worker, n_threads);
    defer gpa.free(workers);
    for (workers) |*w| {
        w.* = .{ .gpa = gpa, .shared = &shared, .pass = try gpa.alloc(std.ArrayList(u32), profiles.len), .scratch = try gpa.alloc(u8, max_mp) };
        for (w.pass) |*l| l.* = .empty;
    }
    defer for (workers) |*w| {
        for (w.pass) |*l| l.deinit(gpa);
        gpa.free(w.pass);
        w.buf.deinit(gpa);
        gpa.free(w.scratch);
    };

    try log.print("msv: {d} queries, {d} sequences, {d} threads, max_p={e}\n", .{ profiles.len, n, n_threads, opts.max_p });
    try log.flush();
    const t0 = Io.Clock.awake.now(io);
    const threads = try gpa.alloc(std.Thread, n_threads);
    defer gpa.free(threads);
    var gpu: GpuRunner = .{ .gpa = gpa, .io = io, .shared = &shared, .pass = undefined, .log = log };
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
    while (shared.done_seqs.load(.monotonic) < n and !shared.failed.load(.acquire)) {
        try io.sleep(.fromMilliseconds(100), .awake);
        const done = shared.done_seqs.load(.monotonic);
        if (done - last_report >= n / 20 or done == n) {
            last_report = done;
            const s = secondsSince(io, t0);
            try log.print("msv: {d:.1}% {d:.0} s\n", .{ 100 * @as(f64, @floatFromInt(done)) / @as(f64, @floatFromInt(n)), s });
            try log.flush();
        }
    }
    for (threads[0..cpu_threads]) |t| t.join();
    if (gpu_thread) |t| t.join();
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
    var summary: std.ArrayList(u8) = .empty;
    defer summary.deinit(gpa);
    var sw: Io.Writer.Allocating = .fromArrayList(gpa, &summary);
    const s = &sw.writer;
    try s.print("{{\n  \"seconds\": {d:.3},\n  \"threads\": {d},\n  \"max_p\": {e},\n  \"input_io\": \"{t}\",\n  \"worker_io_seconds\": {d:.3},\n  \"worker_compute_seconds\": {d:.3},\n  \"sequences_scored\": {d},\n  \"residues_scored\": {d},\n  \"queries\": [\n", .{ elapsed, n_threads, opts.max_p, opts.input_io, io_s, compute_s, scored, residues });
    for (profiles, 0..) |*p, qi| {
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
        try s.print("    {{\"name\": \"{s}\", \"length\": {d}, \"passed\": {d}}}{s}\n", .{ p.name, p.m, merged.items.len, if (qi + 1 < profiles.len) "," else "" });
        try log.print("msv: {s} (M={d}) passed={d}\n", .{ p.name, p.m, merged.items.len });
    }
    try s.writeAll("  ]\n}\n");
    summary = sw.toArrayList();
    const sf = try out.createFile(io, "msv.json", .{});
    defer sf.close(io);
    try sf.writeStreamingAll(io, summary.items);
    try log.print("msv: done in {d:.1} s, {d:.1} Gcells/s total; worker time io={d:.0} s compute={d:.0} s, {d:.2} Gcells/s per compute-second\n", .{ elapsed, total_cells / elapsed / 1e9, io_s, compute_s, total_cells / compute_s / 1e9 });
    try log.flush();
}

fn secondsSince(io: Io, t0: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) / 1e9;
}
