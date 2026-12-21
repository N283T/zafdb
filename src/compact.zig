//! Compact a zafdb v0 store into a searchable compressed zafdb v1 store.
//!
//! Supports:
//!   --seq-order mask_len|source   (default: mask_len — eliminates seq.off & seq.mask)
//!   --seq-codec zstd|base20       (default: zstd — L1 beats L3/L6/L12 on AA bytes)
//!   --seq-level N                 (default: 1)
//!   --hdr-level N                 (default: 3)
//!   --chunk-bytes N               (default: 64 MiB uncompressed per chunk)
//!   --hdr-block-recs N            (default: 4096 headers per compressed block)
//!   --threads N                   (default: all CPUs)

const std = @import("std");
const Io = std.Io;
const Mapped = @import("mapped.zig").Mapped;
const codec = @import("codec.zig");
const store_mod = @import("store.zig");
const zstd = @import("zstd.zig");

pub const WithinRunSort = enum { none, mid };

pub const Options = struct {
    src_dir: []const u8,
    dst_dir: []const u8,
    seq_order: store_mod.SeqOrder = .mask_len,
    within_run_sort: WithinRunSort = .mid,
    seq_codec: store_mod.SeqCodec = .zstd,
    seq_level: i32 = 1,
    hdr_level: i32 = 6,
    chunk_bytes: usize = 64 << 20,
    hdr_block_recs: u32 = 16384,
    threads: usize = 0,
};

const n_buckets: usize = 128;

const LengthKey = struct {
    mask: u8,
    len: u32,
};

fn lessLengthRun(_: void, a: store_mod.LengthRun, b: store_mod.LengthRun) bool {
    return a.len < b.len;
}

const RawChunk = struct {
    id_start: u32,
    id_count: u32,
    raw_len: u64,
    data: []u8, // owned by worker/batch
};

const EncodedChunk = struct {
    desc: store_mod.ChunkDesc,
    comp: []u8,
    exc: []u8,
    err: ?anyerror = null,
};

const SeqEncodeJob = struct {
    gpa: std.mem.Allocator,
    seq_codec: store_mod.SeqCodec,
    level: i32,
    raw: RawChunk,
    out: EncodedChunk = undefined,

    fn run(self: *SeqEncodeJob) void {
        self.encode() catch |e| {
            self.out.err = e;
        };
    }

    fn encode(self: *SeqEncodeJob) !void {
        const raw = self.raw;
        switch (self.seq_codec) {
            .raw => unreachable,
            .zstd => {
                var cctx = try zstd.CCtx.init();
                defer cctx.deinit();
                const bound = zstd.compressBound(raw.data.len);
                const buf = try self.gpa.alloc(u8, bound);
                errdefer self.gpa.free(buf);
                const comp = try cctx.compress(buf, raw.data, self.level);
                const exact = try self.gpa.realloc(buf, comp.len);
                self.out = .{
                    .desc = .{
                        .id_start = raw.id_start,
                        .id_count = raw.id_count,
                        .comp_off = 0,
                        .comp_len = exact.len,
                        .raw_len = raw.raw_len,
                        .exc_off = 0,
                        .exc_len = 0,
                    },
                    .comp = exact,
                    .exc = &.{},
                };
            },
            .base20 => {
                const packed_len = codec.base20PackedBytes(raw.data.len);
                const packed_buf = try self.gpa.alloc(u8, packed_len);
                errdefer self.gpa.free(packed_buf);
                var exc: std.ArrayList(u8) = .empty;
                errdefer exc.deinit(self.gpa);
                try codec.base20Encode(self.gpa, raw.data, packed_buf, &exc);
                const exc_slice = try exc.toOwnedSlice(self.gpa);
                self.out = .{
                    .desc = .{
                        .id_start = raw.id_start,
                        .id_count = raw.id_count,
                        .comp_off = 0,
                        .comp_len = packed_buf.len,
                        .raw_len = raw.raw_len,
                        .exc_off = 0,
                        .exc_len = exc_slice.len,
                    },
                    .comp = packed_buf,
                    .exc = exc_slice,
                };
            },
        }
    }
};

const HdrEncodeJob = struct {
    gpa: std.mem.Allocator,
    hdr_codec: store_mod.HdrCodec,
    level: i32,
    hdr_bytes: []const u8,
    offs: []const u64,
    comp: []u8 = &.{},
    raw_len: u32 = 0,
    err: ?anyerror = null,

    fn run(self: *HdrEncodeJob) void {
        self.encode() catch |e| {
            self.err = e;
        };
    }

    fn encode(self: *HdrEncodeJob) !void {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(self.gpa);
        const count = self.offs.len - 1;
        switch (self.hdr_codec) {
            .raw => unreachable,
            .zstd => {
                try codec.encodeHeaderBlock(self.gpa, self.hdr_bytes, self.offs, &raw);
            },
            .mgyp => {
                const base = self.offs[0];
                const recs = try self.gpa.alloc(codec.MgypRecord, count);
                defer self.gpa.free(recs);
                for (0..count) |i| {
                    const h = self.hdr_bytes[self.offs[i] - base .. self.offs[i + 1] - base];
                    recs[i] = codec.parseMgyp(h) orelse return error.NotMgypHeader;
                }
                try codec.encodeMgypBlock(self.gpa, recs, &raw);
            },
        }
        self.raw_len = @intCast(raw.items.len);
        var cctx = try zstd.CCtx.init();
        defer cctx.deinit();
        const bound = zstd.compressBound(raw.items.len);
        const buf = try self.gpa.alloc(u8, bound);
        errdefer self.gpa.free(buf);
        const comp = try cctx.compress(buf, raw.items, self.level);
        self.comp = try self.gpa.realloc(buf, comp.len);
    }
};

fn secondsSince(io: Io, t0: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).toNanoseconds())) / 1e9;
}

/// Bucket index for a sequence of given `(mask, len)` so every bucket fits
/// comfortably in RAM and keeps identical `(mask, len)` runs adjacent.
fn bucketFor(mask_rank: usize, len: u32, max_len_per_mask: []const u32, n_mask_groups: usize) usize {
    _ = max_len_per_mask;
    const per_mask = @max(1, n_buckets / @max(1, n_mask_groups));
    // Log-ish spread: short sequences (0..512) are dense; longer ones sparser.
    const sub: usize = if (len < 1024)
        @min(per_mask - 1, (@as(usize, len) * per_mask) / 1024)
    else
        per_mask - 1;
    return mask_rank * per_mask + sub;
}

const BucketWriter = struct {
    file: Io.File,
    writer: Io.File.Writer,
    buf: []u8,
    bytes: u64 = 0,
};

fn writeIntLe(w: *Io.Writer, comptime T: type, v: T) !void {
    try w.writeInt(T, v, .little);
}

pub fn compact(gpa: std.mem.Allocator, io: Io, opts: Options, log: *Io.Writer) !void {
    if (opts.seq_codec == .zstd and !zstd.hasCompressor()) return error.ZstdUnavailable;
    if (!zstd.hasCompressor()) return error.ZstdUnavailable; // headers always use zstd in v1

    const n_threads = if (opts.threads > 0) opts.threads else try std.Thread.getCpuCount();
    const cwd = Io.Dir.cwd();
    const t_all = Io.Clock.awake.now(io);

    // Open source v0 store.
    var src_store = try store_mod.SeqStore.open(gpa, io, opts.src_dir, false);
    defer src_store.close(gpa);
    if (src_store.meta().version != 0 or src_store.seq_order != .source or src_store.seq_codec != .raw) {
        return error.SourceMustBeV0;
    }
    if (opts.seq_codec == .base20 and src_store.alphabet_kind != .amino) {
        return error.UnsupportedCodec;
    }
    const n_unique = src_store.n_unique;
    try log.print("compact: {s} -> {s} (order={t}, codec={t}, seq_level={d}, hdr_level={d}, chunk={d} MiB, threads={d})\n", .{
        opts.src_dir,
        opts.dst_dir,
        opts.seq_order,
        opts.seq_codec,
        opts.seq_level,
        opts.hdr_level,
        opts.chunk_bytes >> 20,
        n_threads,
    });
    try log.flush();

    try cwd.createDirPath(io, opts.dst_dir);
    var dst_dir = try cwd.openDir(io, opts.dst_dir, .{});
    defer dst_dir.close(io);

    // -----------------------------------------------------------------------
    // Step 1: Compact sequences (either mask_len-sorted or source order)
    // -----------------------------------------------------------------------
    var old_to_new: []u32 = &.{};
    defer if (old_to_new.len > 0) gpa.free(old_to_new);

    var mask_groups: std.ArrayList(store_mod.MaskGroupInfo) = .empty;
    defer {
        if (opts.seq_order == .mask_len) {
            for (mask_groups.items) |g| gpa.free(g.databases);
        }
        mask_groups.deinit(gpa);
    }

    var total_seq_comp: u64 = 0;
    var total_exc: u64 = 0;
    var total_chunks: usize = 0;

    const res_out_name = if (opts.seq_codec == .zstd) "seq.res.zst" else "seq.res.b20";
    var res_out_file = try dst_dir.createFile(io, res_out_name, .{});
    defer res_out_file.close(io);
    const res_out_buf = try gpa.alloc(u8, 4 << 20);
    defer gpa.free(res_out_buf);
    var res_out_w = res_out_file.writer(io, res_out_buf);

    var exc_out_file: ?Io.File = null;
    var exc_out_buf: []u8 = &.{};
    var exc_out_w: Io.File.Writer = undefined;
    if (opts.seq_codec == .base20) {
        exc_out_file = try dst_dir.createFile(io, "seq.exc", .{});
        exc_out_buf = try gpa.alloc(u8, 1 << 20);
        exc_out_w = exc_out_file.?.writer(io, exc_out_buf);
    }
    defer {
        if (exc_out_file) |f| f.close(io);
        if (exc_out_buf.len > 0) gpa.free(exc_out_buf);
    }

    var chunks_file = try dst_dir.createFile(io, "seq.chunks", .{});
    defer chunks_file.close(io);
    const chunks_buf = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(chunks_buf);
    var chunks_w = chunks_file.writer(io, chunks_buf);

    const t_seq = Io.Clock.awake.now(io);
    if (opts.seq_order == .source) {
        // Copy seq.off and seq.mask as-is; stream seq.res sequentially in chunks.
        try copyFile(io, src_store.dir, "seq.off", dst_dir, "seq.off");
        try copyFile(io, src_store.dir, "seq.mask", dst_dir, "seq.mask");
        for (src_store.meta().mask_groups) |g| try mask_groups.append(gpa, g);

        const src_res = src_store.res_file.?;
        var pending: std.ArrayList(RawChunk) = .empty;
        defer pending.deinit(gpa);
        var id: usize = 0;
        while (id < n_unique) {
            const start_id = id;
            const lo = src_store.off.u64At(start_id);
            var end_id = start_id;
            while (end_id < n_unique) {
                const next_hi = src_store.off.u64At(end_id + 1);
                if (end_id > start_id and next_hi - lo > opts.chunk_bytes) break;
                end_id += 1;
            }
            const raw_len: usize = @intCast(src_store.off.u64At(end_id) - lo);
            const data = try gpa.alloc(u8, raw_len);
            errdefer gpa.free(data);
            if (raw_len > 0) try @import("mapped.zig").readAllAt(io, src_res, data, lo);
            try pending.append(gpa, .{ .id_start = @intCast(start_id), .id_count = @intCast(end_id - start_id), .raw_len = raw_len, .data = data });
            id = end_id;

            if (pending.items.len == n_threads or id == n_unique) {
                const stats = try flushSeqBatch(gpa, opts.seq_codec, opts.seq_level, pending.items, &res_out_w.interface, if (opts.seq_codec == .base20) &exc_out_w.interface else null, &chunks_w.interface, &total_seq_comp, &total_exc);
                total_chunks += stats;
                pending.clearRetainingCapacity();
            }
        }
    } else {
        // mask_len order:
        // 1) Scan (seq.mask, seq.off) to discover mask groups and exact (mask, len) counts.
        var mask_present: [256]bool = @splat(false);
        var mask_seqs: [256]u64 = @splat(0);
        var mask_res: [256]u64 = @splat(0);
        var mask_max_len: [256]u32 = @splat(0);
        var mask_len_counts: [256]std.AutoHashMapUnmanaged(u32, u32) = @splat(.empty);
        defer for (&mask_len_counts) |*hm| hm.deinit(gpa);

        for (0..n_unique) |id| {
            const m = src_store.mask.bytes[id];
            const len: u32 = @intCast(src_store.off.u64At(id + 1) - src_store.off.u64At(id));
            mask_present[m] = true;
            mask_seqs[m] += 1;
            mask_res[m] += len;
            mask_max_len[m] = @max(mask_max_len[m], len);
            const gop = try mask_len_counts[m].getOrPut(gpa, len);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
        }

        // 2) Build exact sorted `seq.runs` and base new_id offset per (mask, len).
        var runs_file = try dst_dir.createFile(io, "seq.runs", .{});
        defer runs_file.close(io);
        const runs_buf = try gpa.alloc(u8, 1 << 20);
        defer gpa.free(runs_buf);
        var runs_w = runs_file.writer(io, runs_buf);

        var base_id_for: [256]std.AutoHashMapUnmanaged(u32, u32) = @splat(.empty);
        defer for (&base_id_for) |*hm| hm.deinit(gpa);

        var id_cursor: u64 = 0;
        var res_cursor: u64 = 0;
        var runs_cursor: u64 = 0;
        var mask_rank: [256]usize = @splat(0);
        var n_mask_groups: usize = 0;
        for (0..256) |m| {
            if (!mask_present[m]) continue;
            mask_rank[m] = n_mask_groups;
            n_mask_groups += 1;
        }

        // Collect all runs per mask into memory, sort by len, write seq.runs.
        var all_runs: std.ArrayList(store_mod.LengthRun) = .empty;
        defer all_runs.deinit(gpa);
        var group_masks: std.ArrayList(u8) = .empty;
        defer group_masks.deinit(gpa);

        for (0..256) |m| {
            if (!mask_present[m]) continue;
            var group_runs: std.ArrayList(store_mod.LengthRun) = .empty;
            defer group_runs.deinit(gpa);
            var it = mask_len_counts[m].iterator();
            while (it.next()) |e| try group_runs.append(gpa, .{ .len = e.key_ptr.*, .count = e.value_ptr.* });
            std.mem.sortUnstable(store_mod.LengthRun, group_runs.items, {}, lessLengthRun);

            var db_names: std.ArrayList([]const u8) = .empty;
            // Ownership stays with src_store.meta() for the lifetime of this function.
            for (src_store.meta().databases) |db| {
                if (m & db.bit != 0) try db_names.append(gpa, db.name);
            }
            const g_id_start = id_cursor;
            const g_res_start = res_cursor;
            const g_runs_start = runs_cursor;
            for (group_runs.items) |r| {
                try base_id_for[m].put(gpa, r.len, @intCast(id_cursor));
                try runs_w.interface.writeAll(std.mem.asBytes(&r));
                try all_runs.append(gpa, r);
                id_cursor += r.count;
                res_cursor += @as(u64, r.len) * @as(u64, r.count);
                runs_cursor += 1;
            }
            try mask_groups.append(gpa, .{
                .mask = @intCast(m),
                .databases = try db_names.toOwnedSlice(gpa),
                .sequences = mask_seqs[m],
                .residues = mask_res[m],
                .id_start = g_id_start,
                .res_start = g_res_start,
                .runs_start = g_runs_start,
                .runs_count = group_runs.items.len,
            });
            try group_masks.append(gpa, @intCast(m));
        }
        try runs_w.interface.flush();

        // 3) Compute initial `old_to_new` bucket assignment (if `within_run_sort == .mid`,
        //    we refine the permutation inside each (mask, len) run in RAM during step 5
        //    so homologous sequences sit adjacent for zstd!).
        try log.print("compact: sorting {d} sequences across {d} mask groups ({d} length runs, within_run={t})\n", .{ n_unique, n_mask_groups, all_runs.items.len, opts.within_run_sort });
        try log.flush();
        old_to_new = try gpa.alloc(u32, n_unique);
        for (0..n_unique) |id| {
            const m = src_store.mask.bytes[id];
            const len: u32 = @intCast(src_store.off.u64At(id + 1) - src_store.off.u64At(id));
            const slot = base_id_for[m].getPtr(len).?;
            old_to_new[id] = slot.*;
            slot.* += 1;
        }

        // 4) Scatter sequences sequentially from `seq.res` into mask-group temp files
        //    (partitioned by id range of each bucket so every bucket fits in RAM!).
        // Choose bucket boundaries per mask group (~512 MiB raw each).
        const target_bucket_bytes: u64 = 512 << 20;
        const BucketSpan = struct {
            id_start: u32,
            id_end: u32,
            res_start: u64,
            res_end: u64,
            mask: u8,
        };
        var spans: std.ArrayList(BucketSpan) = .empty;
        defer spans.deinit(gpa);
        var mask_first_span: [256]usize = @splat(0);
        var mask_span_count: [256]usize = @splat(0);

        for (mask_groups.items) |g| {
            mask_first_span[g.mask] = spans.items.len;
            const rs: usize = @intCast(g.runs_start);
            const rc: usize = @intCast(g.runs_count);
            var cur_id: u64 = g.id_start;
            var cur_res: u64 = g.res_start;
            var b_id_start: u64 = cur_id;
            var b_res_start: u64 = cur_res;
            for (all_runs.items[rs .. rs + rc]) |r| {
                const run_bytes = @as(u64, r.len) * @as(u64, r.count);
                if (cur_res > b_res_start and cur_res - b_res_start + run_bytes > target_bucket_bytes) {
                    try spans.append(gpa, .{
                        .id_start = @intCast(b_id_start),
                        .id_end = @intCast(cur_id),
                        .res_start = b_res_start,
                        .res_end = cur_res,
                        .mask = g.mask,
                    });
                    b_id_start = cur_id;
                    b_res_start = cur_res;
                }
                cur_id += r.count;
                cur_res += run_bytes;
            }
            if (cur_id > b_id_start) {
                try spans.append(gpa, .{
                    .id_start = @intCast(b_id_start),
                    .id_end = @intCast(cur_id),
                    .res_start = b_res_start,
                    .res_end = cur_res,
                    .mask = g.mask,
                });
            }
            mask_span_count[g.mask] = spans.items.len - mask_first_span[g.mask];
        }
        try log.print("compact: scattering into {d} temp buckets (~512 MiB each)\n", .{spans.items.len});
        try log.flush();

        // Create temporary directory next to destination.
        var tmp_path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const tmp_dir_name = try std.fmt.bufPrint(&tmp_path_buf, ".compact_tmp", .{});
        dst_dir.deleteTree(io, tmp_dir_name) catch {};
        try dst_dir.createDir(io, tmp_dir_name, .default_dir);
        defer dst_dir.deleteTree(io, tmp_dir_name) catch {};
        var tmp_dir = try dst_dir.openDir(io, tmp_dir_name, .{});
        defer tmp_dir.close(io);

        // Record bucket id ranges in a small lookup table: fast binary search per mask.
        const span_starts = try gpa.alloc(u32, spans.items.len);
        defer gpa.free(span_starts);
        for (spans.items, span_starts) |sp, *ss| ss.* = sp.id_start;

        // Open bucket writers (limit open FDs by scattering in one pass if <= 2048).
        // With target 512 MiB and 214.8 GB total, spans.len is ~430 (well under ulimit).
        const writers = try gpa.alloc(BucketWriter, spans.items.len);
        defer gpa.free(writers);
        const bw_buf_size = 64 << 10;
        var bw_opened: usize = 0;
        defer for (writers[0..bw_opened]) |*bw| {
            bw.file.close(io);
            gpa.free(bw.buf);
        };
        for (spans.items, writers, 0..) |_, *bw, bi| {
            var fn_buf: [32]u8 = undefined;
            const fname = try std.fmt.bufPrint(&fn_buf, "b.{d:0>4}", .{bi});
            const f = try tmp_dir.createFile(io, fname, .{});
            const b = try gpa.alloc(u8, bw_buf_size);
            bw.* = .{ .file = f, .writer = f.writer(io, b), .buf = b };
            bw_opened += 1;
        }

        // Sequential scan of src seq.res -> scatter (new_id: u32, len: u32, bytes[len]).
        // Even better: new_id already encodes len via seq.runs, or writing (rel_id: u32, len: u32, bytes) is super simple.
        const src_res = src_store.res_file.?;
        const read_batch_ids: usize = 1 << 16;
        const read_batch_bytes: u64 = 64 << 20;
        var rbuf: std.ArrayList(u8) = .empty;
        defer rbuf.deinit(gpa);
        var id: usize = 0;
        var next_report: u64 = 32 << 30;
        while (id < n_unique) {
            const lo = src_store.off.u64At(id);
            var end = id;
            while (end < n_unique and end - id < read_batch_ids) {
                const next_hi = src_store.off.u64At(end + 1);
                if (end > id and next_hi - lo > read_batch_bytes) break;
                end += 1;
            }
            const hi = src_store.off.u64At(end);
            const rlen: usize = @intCast(hi - lo);
            try rbuf.resize(gpa, rlen);
            if (rlen > 0) try @import("mapped.zig").readAllAt(io, src_res, rbuf.items, lo);
            for (id..end) |sid| {
                const m = src_store.mask.bytes[sid];
                const new_id = old_to_new[sid];
                const s_lo: usize = @intCast(src_store.off.u64At(sid) - lo);
                const s_hi: usize = @intCast(src_store.off.u64At(sid + 1) - lo);
                const slen: u32 = @intCast(s_hi - s_lo);
                // Binary search within mask's span slice.
                const fs = mask_first_span[m];
                const sc = mask_span_count[m];
                var b_lo: usize = fs;
                var b_hi: usize = fs + sc;
                while (b_lo + 1 < b_hi) {
                    const mid = (b_lo + b_hi) / 2;
                    if (span_starts[mid] <= new_id) b_lo = mid else b_hi = mid;
                }
                const bw = &writers[b_lo];
                const rel_id: u32 = new_id - spans.items[b_lo].id_start;
                try bw.writer.interface.writeInt(u32, rel_id, .little);
                try bw.writer.interface.writeInt(u32, @intCast(sid), .little);
                try bw.writer.interface.writeInt(u32, slen, .little);
                try bw.writer.interface.writeAll(rbuf.items[s_lo..s_hi]);
                bw.bytes += 12 + slen;
            }
            id = end;
            if (hi >= next_report) {
                next_report += 32 << 30;
                try log.print("compact: scattered {d:.1} GB in {d:.0} s\n", .{ @as(f64, @floatFromInt(hi)) / 1e9, secondsSince(io, t_seq) });
                try log.flush();
            }
        }
        for (writers) |*bw| try bw.writer.interface.flush();

        // 5) For each bucket, reconstruct exact sorted residue buffer in memory,
        //    chunk it, encode chunks in parallel, write sequentially, and delete bucket!
        var res_offsets = try gpa.alloc(u64, 1);
        defer gpa.free(res_offsets);
        _ = &res_offsets;
        var pending: std.ArrayList(RawChunk) = .empty;
        defer pending.deinit(gpa);

        // Precompute exact relative residue offset for every id inside each bucket via seq.runs.
        var run_cursor: usize = 0;
        var next_sp_report: usize = 50;
        for (spans.items, 0..) |sp, bi| {
            // Close & reopen bucket for read.
            writers[bi].file.close(io);
            var fn_buf: [32]u8 = undefined;
            const fname = try std.fmt.bufPrint(&fn_buf, "b.{d:0>4}", .{bi});
            const bf = try tmp_dir.openFile(io, fname, .{});
            const bsize: usize = @intCast((try bf.stat(io)).size);
            const raw_records = try gpa.alloc(u8, bsize);
            defer gpa.free(raw_records);
            if (bsize > 0) try @import("mapped.zig").readAllAt(io, bf, raw_records, 0);
            bf.close(io);
            tmp_dir.deleteFile(io, fname) catch {};
            // Replace closed fd with /dev/null placeholder? No, just track closed via size check.
            writers[bi].file = try dst_dir.openFile(io, "seq.runs", .{}); // valid handle for defer close

            const sp_count: usize = sp.id_end - sp.id_start;
            const sp_res_len: usize = @intCast(sp.res_end - sp.res_start);
            // Build relative residue offset table for this bucket from `all_runs`.
            const rel_offs = try gpa.alloc(u64, sp_count);
            defer gpa.free(rel_offs);
            var rel_res: u64 = 0;
            var rid: usize = 0;
            // Advance run_cursor to the run covering sp.id_start (spans are strictly monotonic).
            var g_id: u64 = 0;
            _ = &g_id;
            // Use mask_groups + runs scan from current span's mask.
            var mg: store_mod.MaskGroupInfo = undefined;
            for (mask_groups.items) |cand| {
                if (cand.mask == sp.mask) {
                    mg = cand;
                    break;
                }
            }
            if (run_cursor < mg.runs_start or run_cursor >= mg.runs_start + mg.runs_count) {
                run_cursor = @intCast(mg.runs_start);
            }
            // Compute start id of current run_cursor inside mg.
            // Better: track cur_run_id directly across spans!
            const ordered = try gpa.alloc(u8, sp_res_len);
            var pos: usize = 0;
            const lens = try gpa.alloc(u32, sp_count);
            defer gpa.free(lens);
            const rec_old_ids = try gpa.alloc(u32, sp_count);
            defer gpa.free(rec_old_ids);
            const rec_data_offs = try gpa.alloc(usize, sp_count);
            defer gpa.free(rec_data_offs);
            while (pos < raw_records.len) {
                const r_id = std.mem.readInt(u32, raw_records[pos..][0..4], .little);
                const orig_id = std.mem.readInt(u32, raw_records[pos + 4 ..][0..4], .little);
                const r_len = std.mem.readInt(u32, raw_records[pos + 8 ..][0..4], .little);
                lens[r_id] = r_len;
                rec_old_ids[r_id] = orig_id;
                rec_data_offs[r_id] = pos + 12;
                pos += 12 + r_len;
            }
            rel_res = 0;
            for (0..sp_count) |i| {
                rel_offs[i] = rel_res;
                rel_res += lens[i];
            }
            std.debug.assert(rel_res == sp_res_len);
            _ = &rid;

            if (opts.within_run_sort == .mid) {
                // Within each equal-length run (guaranteed contiguous inside this bucket),
                // sort sequences by their conserved middle slice (seq[L/2..]) + prefix
                // and update `old_to_new` accordingly. Preserves `seq.runs` identically!
                const SortItem = struct {
                    key: u128,
                    orig_id: u32,
                    data_off: usize,
                };
                const items = try gpa.alloc(SortItem, sp_count);
                defer gpa.free(items);
                var run_s: usize = 0;
                while (run_s < sp_count) {
                    const rlen = lens[run_s];
                    var run_e = run_s + 1;
                    while (run_e < sp_count and lens[run_e] == rlen) : (run_e += 1) {}
                    const run_cnt = run_e - run_s;
                    if (run_cnt == 1 or rlen == 0) {
                        const dst_off: usize = @intCast(rel_offs[run_s]);
                        if (rlen > 0) @memcpy(ordered[dst_off .. dst_off + rlen], raw_records[rec_data_offs[run_s]..][0..rlen]);
                    } else {
                        const mid_start = rlen / 2;
                        for (run_s..run_e) |idx| {
                            const seq = raw_records[rec_data_offs[idx]..][0..rlen];
                            // Pack 16 residues (12 from middle + 4 from start) into big-endian u128 key
                            // so integer `<` equals lexicographic order on middle + prefix!
                            var key: u128 = 0;
                            for (0..12) |k| {
                                const b: u8 = if (mid_start + k < rlen) seq[mid_start + k] else 0;
                                key = (key << 8) | b;
                            }
                            for (0..4) |k| {
                                const b: u8 = if (k < rlen) seq[k] else 0;
                                key = (key << 8) | b;
                            }
                            items[idx] = .{ .key = key, .orig_id = rec_old_ids[idx], .data_off = rec_data_offs[idx] };
                        }
                        const Ctx = struct {
                            raw: []const u8,
                            rlen: usize,
                            fn less(ctx: @This(), a: SortItem, b: SortItem) bool {
                                if (a.key != b.key) return a.key < b.key;
                                // Tie-break on full sequence from middle, then start, then orig_id.
                                const sa = ctx.raw[a.data_off..][0..ctx.rlen];
                                const sb = ctx.raw[b.data_off..][0..ctx.rlen];
                                const ord = std.mem.order(u8, sa[ctx.rlen / 2 ..], sb[ctx.rlen / 2 ..]);
                                if (ord != .eq) return ord == .lt;
                                const ord2 = std.mem.order(u8, sa[0 .. ctx.rlen / 2], sb[0 .. ctx.rlen / 2]);
                                if (ord2 != .eq) return ord2 == .lt;
                                return a.orig_id < b.orig_id;
                            }
                        };
                        std.mem.sortUnstable(SortItem, items[run_s..run_e], Ctx{ .raw = raw_records, .rlen = rlen }, Ctx.less);
                        for (run_s..run_e) |idx| {
                            const it = items[idx];
                            old_to_new[it.orig_id] = sp.id_start + @as(u32, @intCast(idx));
                            const dst_off: usize = @intCast(rel_offs[idx]);
                            @memcpy(ordered[dst_off .. dst_off + rlen], raw_records[it.data_off..][0..rlen]);
                        }
                    }
                    run_s = run_e;
                }
            } else {
                // Preserve original insertion order within each equal-length run.
                for (0..sp_count) |idx| {
                    const rlen = lens[idx];
                    const dst_off: usize = @intCast(rel_offs[idx]);
                    if (rlen > 0) @memcpy(ordered[dst_off .. dst_off + rlen], raw_records[rec_data_offs[idx]..][0..rlen]);
                }
            }

            // Slice `ordered` into chunks of ~`opts.chunk_bytes` and batch-encode in parallel.
            var local_id: usize = 0;
            while (local_id < sp_count) {
                const start_local = local_id;
                const lo_off: usize = @intCast(rel_offs[start_local]);
                var end_local = start_local;
                var cur_bytes: usize = 0;
                while (end_local < sp_count) {
                    const add = lens[end_local];
                    if (end_local > start_local and cur_bytes + add > opts.chunk_bytes) break;
                    cur_bytes += add;
                    end_local += 1;
                }
                const cdata = try gpa.alloc(u8, cur_bytes);
                @memcpy(cdata, ordered[lo_off .. lo_off + cur_bytes]);
                try pending.append(gpa, .{
                    .id_start = sp.id_start + @as(u32, @intCast(start_local)),
                    .id_count = @intCast(end_local - start_local),
                    .raw_len = cur_bytes,
                    .data = cdata,
                });
                local_id = end_local;

                if (pending.items.len == n_threads) {
                    total_chunks += try flushSeqBatch(gpa, opts.seq_codec, opts.seq_level, pending.items, &res_out_w.interface, if (opts.seq_codec == .base20) &exc_out_w.interface else null, &chunks_w.interface, &total_seq_comp, &total_exc);
                    pending.clearRetainingCapacity();
                }
            }
            gpa.free(ordered);

            if (bi + 1 >= next_sp_report or bi + 1 == spans.items.len) {
                next_sp_report += 50;
                try log.print("compact: encoded bucket {d}/{d} ({d:.2} GB seq, {d:.0} s)\n", .{
                    bi + 1,
                    spans.items.len,
                    @as(f64, @floatFromInt(total_seq_comp + total_exc)) / 1e9,
                    secondsSince(io, t_seq),
                });
                try log.flush();
            }
        }
        if (pending.items.len > 0) {
            total_chunks += try flushSeqBatch(gpa, opts.seq_codec, opts.seq_level, pending.items, &res_out_w.interface, if (opts.seq_codec == .base20) &exc_out_w.interface else null, &chunks_w.interface, &total_seq_comp, &total_exc);
            pending.clearRetainingCapacity();
        }
    }

    try res_out_w.interface.flush();
    if (exc_out_file != null) try exc_out_w.interface.flush();
    try chunks_w.interface.flush();
    const seq_s = secondsSince(io, t_seq);
    try log.print("compact: sequences done in {d:.1} s: {d} chunks, {d:.2} GB res + {d:.2} GB exc ({d:.3} b/r)\n", .{
        seq_s,
        total_chunks,
        @as(f64, @floatFromInt(total_seq_comp)) / 1e9,
        @as(f64, @floatFromInt(total_exc)) / 1e9,
        @as(f64, @floatFromInt(total_seq_comp + total_exc)) * 8.0 / @as(f64, @floatFromInt(src_store.meta().unique_residues)),
    });
    try log.flush();

    // -----------------------------------------------------------------------
    // Step 2: Remap db.<name>.ids and compress db.<name>.hdr into blocks
    // -----------------------------------------------------------------------
    const db_entries = try gpa.alloc(store_mod.DbEntry, src_store.meta().databases.len);
    defer gpa.free(db_entries);

    for (src_store.meta().databases, db_entries) |src_db, *dst_db| {
        const t_db = Io.Clock.awake.now(io);
        dst_db.* = src_db;
        var name_buf: [96]u8 = undefined;

        // ids
        const src_ids_name = try std.fmt.bufPrint(&name_buf, "db.{s}.ids", .{src_db.name});
        if (opts.seq_order == .source) {
            try copyFile(io, src_store.dir, src_ids_name, dst_dir, src_ids_name);
        } else {
            var src_ids = try src_store.dir.openFile(io, src_ids_name, .{});
            defer src_ids.close(io);
            var dst_ids = try dst_dir.createFile(io, src_ids_name, .{});
            defer dst_ids.close(io);
            const id_in_buf = try gpa.alloc(u8, 4 << 20);
            defer gpa.free(id_in_buf);
            const id_out_buf = try gpa.alloc(u8, 4 << 20);
            defer gpa.free(id_out_buf);
            var id_out_w = dst_ids.writer(io, id_out_buf);
            while (true) {
                const n = src_ids.readStreaming(io, &.{id_in_buf}) catch |e| switch (e) {
                    error.EndOfStream => break,
                    else => return e,
                };
                var i: usize = 0;
                while (i + 4 <= n) : (i += 4) {
                    const old_id = std.mem.readInt(u32, id_in_buf[i..][0..4], .little);
                    try id_out_w.interface.writeInt(u32, old_to_new[old_id], .little);
                }
            }
            try id_out_w.interface.flush();
        }

        // headers
        const hdr_name = try std.fmt.bufPrint(&name_buf, "db.{s}.hdr", .{src_db.name});
        const hdr_mmap = try Mapped.open(io, src_store.dir, hdr_name);
        defer hdr_mmap.close();
        var ho_buf: [96]u8 = undefined;
        const hdroff_name = try std.fmt.bufPrint(&ho_buf, "db.{s}.hdroff", .{src_db.name});
        const hdroff_mmap = try Mapped.open(io, src_store.dir, hdroff_name);
        defer hdroff_mmap.close();
        const n_recs: usize = @intCast(src_db.records);

        // Auto-detect mgyp codec (only if EVERY single header matches strictly!).
        var is_mgyp = n_recs > 0;
        for (0..n_recs) |r| {
            const a = hdroff_mmap.u64At(r);
            const b = hdroff_mmap.u64At(r + 1);
            if (codec.parseMgyp(hdr_mmap.bytes[a..b]) == null) {
                is_mgyp = false;
                break;
            }
        }
        const chosen_hdr_codec: store_mod.HdrCodec = if (is_mgyp) .mgyp else .zstd;

        var hz_name_buf: [96]u8 = undefined;
        const hz_name = try std.fmt.bufPrint(&hz_name_buf, "db.{s}.hdr.zst", .{src_db.name});
        var hz_file = try dst_dir.createFile(io, hz_name, .{});
        defer hz_file.close(io);
        const hz_buf = try gpa.alloc(u8, 4 << 20);
        defer gpa.free(hz_buf);
        var hz_w = hz_file.writer(io, hz_buf);

        var hi_name_buf: [96]u8 = undefined;
        const hi_name = try std.fmt.bufPrint(&hi_name_buf, "db.{s}.hdr.idx", .{src_db.name});
        var hi_file = try dst_dir.createFile(io, hi_name, .{});
        defer hi_file.close(io);
        const hi_buf = try gpa.alloc(u8, 1 << 20);
        defer gpa.free(hi_buf);
        var hi_w = hi_file.writer(io, hi_buf);

        const block_recs: usize = opts.hdr_block_recs;
        const n_blocks = (n_recs + block_recs - 1) / block_recs;
        var hdr_comp_bytes: u64 = 0;

        var b: usize = 0;
        const jobs = try gpa.alloc(HdrEncodeJob, n_threads);
        defer gpa.free(jobs);
        const handles = try gpa.alloc(std.Thread, n_threads);
        defer gpa.free(handles);
        const offs_tmp = try gpa.alloc([]u64, n_threads);
        defer gpa.free(offs_tmp);
        for (offs_tmp) |*o| o.* = try gpa.alloc(u64, block_recs + 1);
        defer for (offs_tmp) |o| gpa.free(o);

        while (b < n_blocks) {
            const batch = @min(n_threads, n_blocks - b);
            for (0..batch) |j| {
                const r0 = (b + j) * block_recs;
                const r1 = @min(n_recs, r0 + block_recs);
                const cnt = r1 - r0;
                for (0..cnt + 1) |k| offs_tmp[j][k] = hdroff_mmap.u64At(r0 + k);
                const byte_lo = offs_tmp[j][0];
                const byte_hi = offs_tmp[j][cnt];
                jobs[j] = .{
                    .gpa = gpa,
                    .hdr_codec = chosen_hdr_codec,
                    .level = opts.hdr_level,
                    .hdr_bytes = hdr_mmap.bytes[byte_lo..byte_hi],
                    .offs = offs_tmp[j][0 .. cnt + 1],
                };
                handles[j] = try std.Thread.spawn(.{}, HdrEncodeJob.run, .{&jobs[j]});
            }
            for (handles[0..batch]) |h| h.join();
            for (jobs[0..batch]) |*job| {
                if (job.err) |e| return e;
                const desc: store_mod.HdrBlockDesc = .{ .off = hdr_comp_bytes, .raw_len = job.raw_len };
                try hi_w.interface.writeAll(std.mem.asBytes(&desc));
                try hz_w.interface.writeAll(job.comp);
                hdr_comp_bytes += job.comp.len;
                gpa.free(job.comp);
            }
            b += batch;
        }
        // Write sentinel entry so block b's compressed length is idx[b+1].off - idx[b].off.
        const sentinel: store_mod.HdrBlockDesc = .{ .off = hdr_comp_bytes, .raw_len = 0 };
        try hi_w.interface.writeAll(std.mem.asBytes(&sentinel));
        try hz_w.interface.flush();
        try hi_w.interface.flush();

        dst_db.hdr_codec = chosen_hdr_codec;
        dst_db.hdr_blocks = n_blocks;
        try log.print("compact: [{s}] headers ({t}): {d:.2} GB -> {d:.2} GB ({d:.1}%) in {d:.1} s\n", .{
            src_db.name,
            chosen_hdr_codec,
            @as(f64, @floatFromInt(src_db.header_bytes)) / 1e9,
            @as(f64, @floatFromInt(hdr_comp_bytes)) / 1e9,
            100.0 * @as(f64, @floatFromInt(hdr_comp_bytes)) / @as(f64, @floatFromInt(@max(1, src_db.header_bytes))),
            secondsSince(io, t_db),
        });
        try log.flush();
    }

    // Write v1 meta.json.
    const out_meta: store_mod.StoreMeta = .{
        .version = 1,
        .alphabet = src_store.meta().alphabet,
        .unique_sequences = n_unique,
        .unique_residues = src_store.meta().unique_residues,
        .scanned_residues_separate = src_store.meta().scanned_residues_separate,
        .build_seconds = secondsSince(io, t_all),
        .seq_order = opts.seq_order,
        .seq_codec = opts.seq_codec,
        .seq_level = opts.seq_level,
        .hdr_block_recs = opts.hdr_block_recs,
        .hdr_level = opts.hdr_level,
        .databases = db_entries,
        .mask_groups = mask_groups.items,
    };
    const mf = try dst_dir.createFile(io, "meta.json", .{});
    defer mf.close(io);
    const m_buf = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(m_buf);
    var mw = mf.writer(io, m_buf);
    try std.json.Stringify.value(out_meta, .{ .whitespace = .indent_2 }, &mw.interface);
    try mw.interface.writeByte('\n');
    try mw.interface.flush();

    try log.print("compact: complete in {d:.1} s\n", .{secondsSince(io, t_all)});
    try log.flush();
}

fn flushSeqBatch(
    gpa: std.mem.Allocator,
    seq_codec: store_mod.SeqCodec,
    level: i32,
    raws: []RawChunk,
    res_w: *Io.Writer,
    exc_w: ?*Io.Writer,
    chunks_w: *Io.Writer,
    total_comp: *u64,
    total_exc: *u64,
) !usize {
    const jobs = try gpa.alloc(SeqEncodeJob, raws.len);
    defer gpa.free(jobs);
    const handles = try gpa.alloc(std.Thread, raws.len);
    defer gpa.free(handles);
    for (raws, jobs, handles) |r, *j, *h| {
        j.* = .{ .gpa = gpa, .seq_codec = seq_codec, .level = level, .raw = r };
        h.* = try std.Thread.spawn(.{}, SeqEncodeJob.run, .{j});
    }
    for (handles) |h| h.join();
    for (jobs) |*j| {
        gpa.free(j.raw.data);
        if (j.out.err) |e| return e;
        var desc = j.out.desc;
        desc.comp_off = total_comp.*;
        desc.exc_off = total_exc.*;
        try res_w.writeAll(j.out.comp);
        total_comp.* += j.out.comp.len;
        gpa.free(j.out.comp);
        if (exc_w) |ew| {
            if (j.out.exc.len > 0) try ew.writeAll(j.out.exc);
            total_exc.* += j.out.exc.len;
        }
        if (j.out.exc.len > 0) gpa.free(j.out.exc);
        try chunks_w.writeAll(std.mem.asBytes(&desc));
    }
    return raws.len;
}

fn copyFile(io: Io, src_dir: Io.Dir, src_name: []const u8, dst_dir: Io.Dir, dst_name: []const u8) !void {
    var sf = try src_dir.openFile(io, src_name, .{});
    defer sf.close(io);
    var df = try dst_dir.createFile(io, dst_name, .{});
    defer df.close(io);
    var buf: [1 << 20]u8 = undefined;
    var w = df.writer(io, &buf);
    var rbuf: [1 << 20]u8 = undefined;
    while (true) {
        const n = sf.readStreaming(io, &.{&rbuf}) catch |e| switch (e) {
            error.EndOfStream => break,
            else => return e,
        };
        try w.interface.writeAll(rbuf[0..n]);
    }
    try w.interface.flush();
}
