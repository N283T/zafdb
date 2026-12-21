//! Reconstruct one database of a zafdb directory (v0 or v1) as FASTA
//! (one line per sequence). Used for verification (`dump`) and candidate
//! extraction (`extract`).

const std = @import("std");
const Io = std.Io;
const codec = @import("codec.zig");
const store_mod = @import("store.zig");
const zstd = @import("zstd.zig");
const Mapped = @import("mapped.zig").Mapped;
const readAllAt = @import("mapped.zig").readAllAt;

const SeqCache = struct {
    /// Map unique seq id -> index into `offs` (or `none`).
    id_to_idx: []u32,
    offs: []u64,
    data: []u8,
    use_page_alloc: bool,

    const none: u32 = std.math.maxInt(u32);

    fn slice(self: *const SeqCache, slot: u32) []const u8 {
        return self.data[@intCast(self.offs[slot])..@intCast(self.offs[slot + 1])];
    }

    fn deinit(self: *SeqCache, gpa: std.mem.Allocator) void {
        if (self.data.len > 0) {
            if (self.use_page_alloc) {
                std.heap.page_allocator.free(self.data);
            } else {
                gpa.free(self.data);
            }
        }
        gpa.free(self.offs);
        gpa.free(self.id_to_idx);
    }
};

const FetchWorker = struct {
    gpa: std.mem.Allocator,
    seq: *const store_mod.SeqStore,
    chunks: []const usize,
    next: *std.atomic.Value(usize),
    cache: *SeqCache,
    err: ?anyerror = null,

    fn run(self: *FetchWorker) void {
        self.loop() catch |e| {
            self.err = e;
        };
    }

    fn loop(self: *FetchWorker) !void {
        var dctx = zstd.DCtx.init();
        defer dctx.deinit();
        var comp_buf: std.ArrayList(u8) = .empty;
        defer comp_buf.deinit(self.gpa);
        var exc_buf: std.ArrayList(u8) = .empty;
        defer exc_buf.deinit(self.gpa);
        var raw_buf: std.ArrayList(u8) = .empty;
        defer raw_buf.deinit(self.gpa);
        var starts: std.ArrayList(u32) = .empty;
        defer starts.deinit(self.gpa);

        while (true) {
            const k = self.next.fetchAdd(1, .monotonic);
            if (k >= self.chunks.len) break;
            const ci = self.chunks[k];
            const c = self.seq.chunkAt(ci);
            const start: usize = c.id_start;
            const count: usize = c.id_count;
            try raw_buf.resize(self.gpa, @intCast(c.raw_len));
            try self.seq.readChunk(ci, raw_buf.items, &comp_buf, &exc_buf, &dctx, self.gpa);
            try starts.resize(self.gpa, count + 1);
            _ = self.seq.fillRangeOffsets(start, start + count, starts.items, null);
            for (0..count) |local| {
                const slot = self.cache.id_to_idx[start + local];
                if (slot == SeqCache.none) continue;
                const s = raw_buf.items[starts.items[local]..starts.items[local + 1]];
                if (s.len > 0) {
                    const dst_s: usize = @intCast(self.cache.offs[slot]);
                    const dst_e: usize = @intCast(self.cache.offs[slot + 1]);
                    std.debug.assert(dst_e - dst_s == s.len);
                    @memcpy(self.cache.data[dst_s..dst_e], s);
                }
            }
        }
    }
};

fn prefetchRangeSeqs(
    gpa: std.mem.Allocator,
    db: *const Db,
    r0: usize,
    r1: usize,
    filter: ?*const std.DynamicBitSetUnmanaged,
    threads: usize,
) !SeqCache {
    const n_unique = db.seq.n_unique;
    const id_to_idx = try gpa.alloc(u32, n_unique);
    var own_idx = true;
    errdefer if (own_idx) gpa.free(id_to_idx);
    @memset(id_to_idx, SeqCache.none);

    var n_needed: u32 = 0;
    for (r0..r1) |r| {
        const id = std.mem.readInt(u32, db.ids.bytes[r * 4 ..][0..4], .little);
        if (filter) |f| if (id >= f.bit_length or !f.isSet(id)) continue;
        if (id_to_idx[id] == SeqCache.none) {
            id_to_idx[id] = n_needed;
            n_needed += 1;
        }
    }

    const offs = try gpa.alloc(u64, @as(usize, n_needed) + 1);
    var own_offs = true;
    errdefer if (own_offs) gpa.free(offs);
    @memset(offs, 0);

    if (n_needed > 0) {
        if (db.seq.seq_order == .source) {
            for (0..n_unique) |id| {
                const slot = id_to_idx[id];
                if (slot != SeqCache.none) {
                    offs[@as(usize, slot) + 1] = db.seq.off.u64At(id + 1) - db.seq.off.u64At(id);
                }
            }
        } else {
            const n_runs = db.seq.runCount();
            for (0..n_runs) |ri| {
                const run = db.seq.runAt(ri);
                const id0: usize = @intCast(db.seq.run_id_starts[ri]);
                const id1: usize = @intCast(db.seq.run_id_starts[ri + 1]);
                for (id0..id1) |id| {
                    const slot = id_to_idx[id];
                    if (slot != SeqCache.none) {
                        offs[@as(usize, slot) + 1] = run.len;
                    }
                }
            }
        }
        var acc: u64 = 0;
        for (1..@as(usize, n_needed) + 1) |i| {
            acc += offs[i];
            offs[i] = acc;
        }
    }

    const total_bytes: usize = @intCast(offs[n_needed]);
    const use_page_alloc = total_bytes >= (64 << 20);
    const data: []u8 = if (total_bytes > 0)
        if (use_page_alloc) try std.heap.page_allocator.alloc(u8, total_bytes) else try gpa.alloc(u8, total_bytes)
    else
        &.{};
    var own_data = true;
    errdefer if (own_data and data.len > 0) {
        if (use_page_alloc) std.heap.page_allocator.free(data) else gpa.free(data);
    };

    var cache: SeqCache = .{
        .id_to_idx = id_to_idx,
        .offs = offs,
        .data = data,
        .use_page_alloc = use_page_alloc,
    };
    own_idx = false;
    own_offs = false;
    own_data = false;
    errdefer cache.deinit(gpa);

    if (n_needed == 0 or total_bytes == 0) return cache;

    const n_chunks = db.seq.chunkCount();
    var needed_chunks: std.ArrayList(usize) = .empty;
    defer needed_chunks.deinit(gpa);
    for (0..n_chunks) |ci| {
        const c = db.seq.chunkAt(ci);
        const s: usize = c.id_start;
        const e: usize = s + c.id_count;
        for (s..e) |id| {
            if (id_to_idx[id] != SeqCache.none) {
                try needed_chunks.append(gpa, ci);
                break;
            }
        }
    }

    const n_workers = @min(@max(1, threads), @max(1, needed_chunks.items.len));
    var next: std.atomic.Value(usize) = .init(0);
    const workers = try gpa.alloc(FetchWorker, n_workers);
    defer gpa.free(workers);
    const handles = try gpa.alloc(std.Thread, n_workers);
    defer gpa.free(handles);
    for (workers, handles) |*w, *h| {
        w.* = .{ .gpa = gpa, .seq = &db.seq, .chunks = needed_chunks.items, .next = &next, .cache = &cache };
        h.* = try std.Thread.spawn(.{}, FetchWorker.run, .{w});
    }
    for (handles) |h| h.join();
    for (workers) |w| if (w.err) |e| return e;
    return cache;
}

const Db = struct {
    seq: store_mod.SeqStore,
    ids: Mapped,
    n_records: usize,

    // v0 raw headers
    hdroff: Mapped = .{ .bytes = &.{} },
    hdr: Mapped = .{ .bytes = &.{} },

    // v1 compressed headers
    hdr_codec: store_mod.HdrCodec = .raw,
    hdr_block_recs: usize = 4096,
    hdr_idx: Mapped = .{ .bytes = &.{} },
    hdr_zst_file: ?Io.File = null,

    fn open(gpa: std.mem.Allocator, io: Io, dir_path: []const u8, name: []const u8) !Db {
        var seq = try store_mod.SeqStore.open(gpa, io, dir_path, true);
        errdefer seq.close(gpa);
        const entry = seq.dbEntry(name) orelse return error.UnknownDatabase;

        var name_buf: [96]u8 = undefined;
        const ids = try Mapped.open(io, seq.dir, try std.fmt.bufPrint(&name_buf, "db.{s}.ids", .{name}));
        errdefer ids.close();
        const n_records = ids.bytes.len / 4;

        var db: Db = .{
            .seq = seq,
            .ids = ids,
            .n_records = n_records,
            .hdr_codec = entry.hdr_codec,
            .hdr_block_recs = seq.meta().hdr_block_recs,
        };
        if (entry.hdr_codec == .raw) {
            db.hdroff = try Mapped.open(io, seq.dir, try std.fmt.bufPrint(&name_buf, "db.{s}.hdroff", .{name}));
            errdefer db.hdroff.close();
            db.hdr = try Mapped.open(io, seq.dir, try std.fmt.bufPrint(&name_buf, "db.{s}.hdr", .{name}));
            if (db.hdroff.bytes.len != (n_records + 1) * 8) return error.InconsistentDatabase;
        } else {
            db.hdr_idx = try Mapped.open(io, seq.dir, try std.fmt.bufPrint(&name_buf, "db.{s}.hdr.idx", .{name}));
            errdefer db.hdr_idx.close();
            db.hdr_zst_file = try seq.dir.openFile(io, try std.fmt.bufPrint(&name_buf, "db.{s}.hdr.zst", .{name}), .{});
        }
        return db;
    }

    fn close(self: *Db, gpa: std.mem.Allocator) void {
        self.ids.close();
        self.hdroff.close();
        self.hdr.close();
        self.hdr_idx.close();
        if (self.hdr_zst_file) |f| f.close(self.seq.io);
        self.seq.close(gpa);
    }

    fn hdrBlockDesc(self: *const Db, bi: usize) store_mod.HdrBlockDesc {
        const ptr: [*]align(1) const store_mod.HdrBlockDesc = @ptrCast(self.hdr_idx.bytes.ptr);
        return ptr[bi];
    }

    /// Write records `r0..r1` (optionally filtered by passing sequence ids) as FASTA.
    fn writeRange(
        self: *const Db,
        gpa: std.mem.Allocator,
        r0: usize,
        r1: usize,
        filter: ?*const std.DynamicBitSetUnmanaged,
        seq_cache: ?*const SeqCache,
        out: *Io.Writer,
    ) !u64 {
        var text: [4096]u8 = undefined;
        var written: u64 = 0;

        // Per-worker caches for v1 compressed blocks.
        var dctx = zstd.DCtx.init();
        defer dctx.deinit();

        var cached_hdr_block: ?usize = null;
        var hdr_comp_buf: std.ArrayList(u8) = .empty;
        defer hdr_comp_buf.deinit(gpa);
        var hdr_raw_buf: std.ArrayList(u8) = .empty;
        defer hdr_raw_buf.deinit(gpa);
        var hdr_strs: std.ArrayList([]const u8) = .empty;
        defer hdr_strs.deinit(gpa);
        var hdr_mgyp: std.ArrayList(codec.MgypRecord) = .empty;
        defer hdr_mgyp.deinit(gpa);

        var cached_seq_chunk: ?usize = null;
        var seq_comp_buf: std.ArrayList(u8) = .empty;
        defer seq_comp_buf.deinit(gpa);
        var seq_exc_buf: std.ArrayList(u8) = .empty;
        defer seq_exc_buf.deinit(gpa);
        var seq_raw_buf: std.ArrayList(u8) = .empty;
        defer seq_raw_buf.deinit(gpa);
        var cached_chunk_res_start: u64 = 0;

        for (r0..r1) |r| {
            const id = std.mem.readInt(u32, self.ids.bytes[r * 4 ..][0..4], .little);
            if (filter) |f| if (id >= f.bit_length or !f.isSet(id)) continue;

            try out.writeByte('>');
            if (self.hdr_codec == .raw) {
                try out.writeAll(self.hdr.bytes[self.hdroff.u64At(r)..self.hdroff.u64At(r + 1)]);
            } else {
                const bi = r / self.hdr_block_recs;
                const local = r % self.hdr_block_recs;
                if (cached_hdr_block != bi) {
                    const d0 = self.hdrBlockDesc(bi);
                    const d1 = self.hdrBlockDesc(bi + 1);
                    const clen: usize = @intCast(d1.off - d0.off);
                    try hdr_comp_buf.resize(gpa, clen);
                    try readAllAt(self.seq.io, self.hdr_zst_file.?, hdr_comp_buf.items, d0.off);
                    try hdr_raw_buf.resize(gpa, d0.raw_len);
                    try dctx.decompressExact(hdr_raw_buf.items, hdr_comp_buf.items);
                    const b_start = bi * self.hdr_block_recs;
                    const b_cnt = @min(self.n_records, b_start + self.hdr_block_recs) - b_start;
                    switch (self.hdr_codec) {
                        .raw => unreachable,
                        .zstd => try codec.decodeHeaderBlockInto(gpa, hdr_raw_buf.items, b_cnt, &hdr_strs),
                        .mgyp => {
                            try hdr_mgyp.resize(gpa, b_cnt);
                            try codec.decodeMgypBlock(hdr_raw_buf.items, hdr_mgyp.items);
                        },
                    }
                    cached_hdr_block = bi;
                }
                switch (self.hdr_codec) {
                    .raw => unreachable,
                    .zstd => try out.writeAll(hdr_strs.items[local]),
                    .mgyp => {
                        var mbuf: [21]u8 = undefined;
                        try out.writeAll(codec.formatMgyp(hdr_mgyp.items[local], &mbuf));
                    },
                }
            }
            try out.writeByte('\n');

            var codes: []const u8 = undefined;
            if (seq_cache) |sc| {
                const slot = sc.id_to_idx[id];
                codes = sc.slice(slot);
            } else if (self.seq.seq_codec == .raw) {
                const info = self.seq.seqInfo(id);
                codes = self.seq.res_mmap.bytes[@intCast(info.start)..@intCast(info.end)];
            } else {
                const ci = self.seq.findChunk(id);
                const c = self.seq.chunkAt(ci);
                if (cached_seq_chunk != ci) {
                    try seq_raw_buf.resize(gpa, @intCast(c.raw_len));
                    try self.seq.readChunk(ci, seq_raw_buf.items, &seq_comp_buf, &seq_exc_buf, &dctx, gpa);
                    cached_chunk_res_start = self.seq.seqInfo(c.id_start).start;
                    cached_seq_chunk = ci;
                }
                const info = self.seq.seqInfo(id);
                const rel_s: usize = @intCast(info.start - cached_chunk_res_start);
                const rel_e: usize = @intCast(info.end - cached_chunk_res_start);
                codes = seq_raw_buf.items[rel_s..rel_e];
            }

            while (codes.len > 0) {
                const n = @min(codes.len, text.len);
                for (codes[0..n], text[0..n]) |c, *t| t.* = self.seq.alphabet_kind.decode(c);
                try out.writeAll(text[0..n]);
                codes = codes[n..];
            }
            try out.writeByte('\n');
            written += 1;
        }
        return written;
    }
};

/// Write every record of database `name` in source order.
pub fn dump(gpa: std.mem.Allocator, io: Io, dir_path: []const u8, name: []const u8, out: *Io.Writer) !u64 {
    var db = try Db.open(gpa, io, dir_path, name);
    defer db.close(gpa);
    if (db.seq.seq_codec == .raw) {
        return db.writeRange(gpa, 0, db.n_records, null, null, out);
    }
    const db_entry = db.seq.dbEntry(name).?;
    const max_batch_bytes: u64 = 16 << 30;
    const recs_per_batch: usize = if (db_entry.residues <= max_batch_bytes)
        db.n_records
    else
        @max(1, @as(usize, @intCast((max_batch_bytes * @as(u128, db.n_records)) / db_entry.residues)));
    const threads = try std.Thread.getCpuCount();
    var total_written: u64 = 0;
    var r0: usize = 0;
    while (r0 < db.n_records) {
        const r1 = @min(db.n_records, r0 + recs_per_batch);
        var cache = try prefetchRangeSeqs(gpa, &db, r0, r1, null, threads);
        defer cache.deinit(gpa);
        total_written += try db.writeRange(gpa, r0, r1, null, &cache, out);
        r0 = r1;
    }
    return total_written;
}

const Part = struct {
    gpa: std.mem.Allocator,
    db: *const Db,
    filter: *const std.DynamicBitSetUnmanaged,
    seq_cache: ?*const SeqCache,
    r0: usize,
    r1: usize,
    out: Io.Writer.Allocating,
    written: u64 = 0,
    err: ?anyerror = null,

    fn run(self: *Part) void {
        self.written = self.db.writeRange(self.gpa, self.r0, self.r1, self.filter, self.seq_cache, &self.out.writer) catch |e| {
            self.err = e;
            return;
        };
    }
};

/// Write the records of database `name` whose sequence id is set in
/// `filter`, in source order.
pub fn extract(gpa: std.mem.Allocator, io: Io, dir_path: []const u8, name: []const u8, filter: *const std.DynamicBitSetUnmanaged, threads: usize, out: *Io.Writer) !u64 {
    var db = try Db.open(gpa, io, dir_path, name);
    defer db.close(gpa);

    var cache_opt: ?SeqCache = if (db.seq.seq_codec != .raw)
        try prefetchRangeSeqs(gpa, &db, 0, db.n_records, filter, threads)
    else
        null;
    defer if (cache_opt) |*c| c.deinit(gpa);
    const cache_ptr: ?*const SeqCache = if (cache_opt) |*c| c else null;

    const n_parts = @max(1, threads) * 4;
    const parts = try gpa.alloc(Part, n_parts);
    defer gpa.free(parts);
    for (parts, 0..) |*p, i| p.* = .{
        .gpa = gpa,
        .db = &db,
        .filter = filter,
        .seq_cache = cache_ptr,
        .r0 = db.n_records * i / n_parts,
        .r1 = db.n_records * (i + 1) / n_parts,
        .out = .init(gpa),
    };
    defer for (parts) |*p| p.out.deinit();

    var written: u64 = 0;
    var i: usize = 0;
    const batch = @max(1, threads);
    const handles = try gpa.alloc(std.Thread, batch);
    defer gpa.free(handles);
    while (i < n_parts) : (i += batch) {
        const end = @min(n_parts, i + batch);
        for (parts[i..end], handles[0 .. end - i]) |*p, *h| h.* = try std.Thread.spawn(.{}, Part.run, .{p});
        for (handles[0 .. end - i]) |h| h.join();
        for (parts[i..end]) |*p| {
            if (p.err) |e| return e;
            try out.writeAll(p.out.written());
            p.out.clearRetainingCapacity();
            written += p.written;
        }
    }
    return written;
}

/// Load a `.pass` file (sorted u32 ids) into a bitset over `n` sequences.
pub fn loadPass(gpa: std.mem.Allocator, io: Io, path: []const u8, n: usize) !std.DynamicBitSetUnmanaged {
    const bytes = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(bytes);
    var set = try std.DynamicBitSetUnmanaged.initEmpty(gpa, n);
    var i: usize = 0;
    while (i + 4 <= bytes.len) : (i += 4) {
        const id = std.mem.readInt(u32, bytes[i..][0..4], .little);
        if (id >= n) return error.InconsistentDatabase;
        set.set(id);
    }
    return set;
}
