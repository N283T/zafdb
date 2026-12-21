//! Shared metadata types, chunk descriptors, and unified reader for zafdb v0 and v1.

const std = @import("std");
const Io = std.Io;
const alphabet = @import("alphabet.zig");
const Mapped = @import("mapped.zig").Mapped;
const codec = @import("codec.zig");
const zstd = @import("zstd.zig");

pub const SeqOrder = enum { source, mask_len };
pub const SeqCodec = enum { raw, zstd, base20 };
pub const HdrCodec = enum { raw, zstd, mgyp };

/// Raw LE record in `seq.runs` (used when `seq_order == .mask_len`).
pub const LengthRun = extern struct {
    len: u32,
    count: u32,
};

/// Raw LE record in `seq.chunks` (used when `seq_codec != .raw`).
pub const ChunkDesc = extern struct {
    id_start: u32,
    id_count: u32,
    comp_off: u64,
    comp_len: u64,
    raw_len: u64,
    exc_off: u64,
    exc_len: u64,
};

/// Raw LE record in `db.<name>.hdr.idx` (used when `hdr_codec != .raw`).
pub const HdrBlockDesc = extern struct {
    off: u64,
    raw_len: u32,
    _pad: u32 = 0,
};

pub const MaskGroupInfo = struct {
    mask: u8,
    databases: []const []const u8 = &.{},
    sequences: u64,
    residues: u64,
    id_start: u64 = 0,
    res_start: u64 = 0,
    runs_start: u64 = 0,
    runs_count: u64 = 0,
};

pub const DbEntry = struct {
    name: []const u8,
    path: []const u8 = "",
    bit: u8,
    file_bytes: u64 = 0,
    records: u64 = 0,
    distinct_sequences: u64 = 0,
    residues: u64 = 0,
    header_bytes: u64 = 0,
    empty_records: u64 = 0,
    max_length: u32 = 0,
    new_unique: u64 = 0,
    shared_with_earlier: u64 = 0,
    duplicate_within: u64 = 0,
    ignored_bytes: u64 = 0,
    hdr_codec: HdrCodec = .raw,
    hdr_blocks: u64 = 0,
};

pub const StoreMeta = struct {
    format: []const u8 = "zafdb",
    version: u32 = 0,
    alphabet: []const u8 = "ACDEFGHIKLMNPQRSTVWY-BJZOUX*~",
    unique_sequences: u64 = 0,
    unique_residues: u64 = 0,
    scanned_residues_separate: u64 = 0,
    build_seconds: f64 = 0,
    seq_order: SeqOrder = .source,
    seq_codec: SeqCodec = .raw,
    seq_level: i32 = 0,
    hdr_block_recs: u32 = 4096,
    hdr_level: i32 = 0,
    databases: []const DbEntry = &.{},
    mask_groups: []const MaskGroupInfo = &.{},
};

/// In-memory view of a zafdb store's sequence metadata (v0 or v1).
pub const SeqStore = struct {
    parsed_meta: std.json.Parsed(StoreMeta),
    dir: Io.Dir,
    io: Io,
    n_unique: usize,
    alphabet_kind: alphabet.Kind = .amino,
    seq_order: SeqOrder,
    seq_codec: SeqCodec,

    // v0 / source order
    off: Mapped = .{ .bytes = &.{} },
    mask: Mapped = .{ .bytes = &.{} },

    // mask_len order
    runs: Mapped = .{ .bytes = &.{} },
    /// Prefix sum of cumulative id_start per chunk, plus `runs` expansion helper.
    run_id_starts: []u64 = &.{},
    run_res_starts: []u64 = &.{},
    run_masks: []u8 = &.{},

    // raw residue file
    res_file: ?Io.File = null,
    res_mmap: Mapped = .{ .bytes = &.{} },

    // compressed residue files (v1)
    chunks: Mapped = .{ .bytes = &.{} },
    res_comp_file: ?Io.File = null,
    exc_file: ?Io.File = null,

    pub fn open(gpa: std.mem.Allocator, io: Io, db_dir: []const u8, want_mmap: bool) !SeqStore {
        var dir = try Io.Dir.cwd().openDir(io, db_dir, .{});
        errdefer dir.close(io);

        const meta_text = try dir.readFileAlloc(io, "meta.json", gpa, .limited(16 << 20));
        defer gpa.free(meta_text);
        const parsed = try std.json.parseFromSlice(StoreMeta, gpa, meta_text, .{
            .ignore_unknown_fields = true,
            .allocate = .alloc_always,
        });
        errdefer parsed.deinit();

        const m = parsed.value;
        const alpha_kind = try alphabet.Kind.fromSymbols(m.alphabet);
        var st: SeqStore = .{
            .parsed_meta = parsed,
            .dir = dir,
            .io = io,
            .n_unique = @intCast(m.unique_sequences),
            .alphabet_kind = alpha_kind,
            .seq_order = m.seq_order,
            .seq_codec = m.seq_codec,
        };
        errdefer st.close(gpa);

        if (m.seq_order == .source) {
            st.off = try Mapped.open(io, dir, "seq.off");
            st.mask = try Mapped.open(io, dir, "seq.mask");
            st.n_unique = st.mask.bytes.len;
            if (st.off.bytes.len != (st.n_unique + 1) * 8) return error.InconsistentDatabase;
        } else {
            st.runs = try Mapped.open(io, dir, "seq.runs");
            const n_runs = st.runs.bytes.len / @sizeOf(LengthRun);
            st.run_id_starts = try gpa.alloc(u64, n_runs + 1);
            st.run_res_starts = try gpa.alloc(u64, n_runs + 1);
            st.run_masks = try gpa.alloc(u8, n_runs);
            var id_acc: u64 = 0;
            var res_acc: u64 = 0;
            for (m.mask_groups) |g| {
                const rs: usize = @intCast(g.runs_start);
                const rc: usize = @intCast(g.runs_count);
                if (rs + rc > n_runs) return error.InconsistentDatabase;
                for (rs..rs + rc) |ri| {
                    const run = st.runAt(ri);
                    st.run_id_starts[ri] = id_acc;
                    st.run_res_starts[ri] = res_acc;
                    st.run_masks[ri] = g.mask;
                    id_acc += run.count;
                    res_acc += @as(u64, run.len) * @as(u64, run.count);
                }
            }
            st.run_id_starts[n_runs] = id_acc;
            st.run_res_starts[n_runs] = res_acc;
            st.n_unique = @intCast(id_acc);
        }

        switch (m.seq_codec) {
            .raw => {
                if (want_mmap) st.res_mmap = try Mapped.open(io, dir, "seq.res");
                st.res_file = try dir.openFile(io, "seq.res", .{});
            },
            .zstd => {
                st.chunks = try Mapped.open(io, dir, "seq.chunks");
                st.res_comp_file = try dir.openFile(io, "seq.res.zst", .{});
            },
            .base20 => {
                st.chunks = try Mapped.open(io, dir, "seq.chunks");
                st.res_comp_file = try dir.openFile(io, "seq.res.b20", .{});
                st.exc_file = try dir.openFile(io, "seq.exc", .{});
            },
        }
        return st;
    }

    pub fn close(self: *SeqStore, gpa: std.mem.Allocator) void {
        self.off.close();
        self.mask.close();
        self.runs.close();
        if (self.run_id_starts.len > 0) gpa.free(self.run_id_starts);
        if (self.run_res_starts.len > 0) gpa.free(self.run_res_starts);
        if (self.run_masks.len > 0) gpa.free(self.run_masks);
        self.res_mmap.close();
        if (self.res_file) |f| f.close(self.io);
        self.chunks.close();
        if (self.res_comp_file) |f| f.close(self.io);
        if (self.exc_file) |f| f.close(self.io);
        self.parsed_meta.deinit();
        self.dir.close(self.io);
    }

    pub fn meta(self: *const SeqStore) *const StoreMeta {
        return &self.parsed_meta.value;
    }

    pub fn runCount(self: *const SeqStore) usize {
        return self.runs.bytes.len / @sizeOf(LengthRun);
    }

    pub fn runAt(self: *const SeqStore, i: usize) LengthRun {
        const ptr: [*]align(1) const LengthRun = @ptrCast(self.runs.bytes.ptr);
        return ptr[i];
    }

    pub fn chunkCount(self: *const SeqStore) usize {
        return self.chunks.bytes.len / @sizeOf(ChunkDesc);
    }

    pub fn chunkAt(self: *const SeqStore, i: usize) ChunkDesc {
        const ptr: [*]align(1) const ChunkDesc = @ptrCast(self.chunks.bytes.ptr);
        return ptr[i];
    }

    /// Binary search `seq.chunks` for the chunk containing `id`.
    pub fn findChunk(self: *const SeqStore, id: usize) usize {
        const n = self.chunkCount();
        var lo: usize = 0;
        var hi: usize = n;
        while (lo + 1 < hi) {
            const mid = (lo + hi) / 2;
            const c = self.chunkAt(mid);
            if (c.id_start <= id) lo = mid else hi = mid;
        }
        return lo;
    }

    /// Binary search `run_id_starts` for the run containing `id` (only for `mask_len`).
    pub fn findRun(self: *const SeqStore, id: usize) usize {
        const n = self.runCount();
        var lo: usize = 0;
        var hi: usize = n;
        while (lo + 1 < hi) {
            const mid = (lo + hi) / 2;
            if (self.run_id_starts[mid] <= id) lo = mid else hi = mid;
        }
        return lo;
    }

    /// Return the global residue offset `[start, end)` and mask for unique id `id`.
    pub fn seqInfo(self: *const SeqStore, id: usize) struct { start: u64, end: u64, mask: u8 } {
        if (self.seq_order == .source) {
            return .{
                .start = self.off.u64At(id),
                .end = self.off.u64At(id + 1),
                .mask = self.mask.bytes[id],
            };
        }
        const ri = self.findRun(id);
        const run = self.runAt(ri);
        const idx = @as(u64, id) - self.run_id_starts[ri];
        const s = self.run_res_starts[ri] + idx * run.len;
        return .{ .start = s, .end = s + run.len, .mask = self.run_masks[ri] };
    }

    /// Populate `starts[0..end-start+1]` with chunk-local residue offsets
    /// (relative to `lo = startOffset(start)`) and `masks` if provided.
    pub fn fillRangeOffsets(self: *const SeqStore, start: usize, end: usize, starts: []u32, masks: ?[]u8) u64 {
        if (self.seq_order == .source) {
            const lo = self.off.u64At(start);
            for (start..end + 1) |id| {
                starts[id - start] = @intCast(self.off.u64At(id) - lo);
            }
            if (masks) |ms| {
                @memcpy(ms[0 .. end - start], self.mask.bytes[start..end]);
            }
            return lo;
        }
        const n_runs = self.runCount();
        var ri = self.findRun(start);
        var id = start;
        const first_run = self.runAt(ri);
        const lo = self.run_res_starts[ri] + (@as(u64, start) - self.run_id_starts[ri]) * first_run.len;
        var cur_off: u32 = 0;
        starts[0] = 0;
        while (id < end and ri < n_runs) {
            const run = self.runAt(ri);
            const run_end: usize = @intCast(self.run_id_starts[ri + 1]);
            const stop = @min(end, run_end);
            const m = self.run_masks[ri];
            while (id < stop) : (id += 1) {
                cur_off += run.len;
                starts[id - start + 1] = cur_off;
                if (masks) |ms| ms[id - start] = m;
            }
            ri += 1;
        }
        return lo;
    }

    /// Check whether any id in `[start, end)` is selected by `db_mask` and non-empty.
    pub fn hasSelected(self: *const SeqStore, start: usize, end: usize, db_mask: u8) bool {
        if (db_mask == 0 or start >= end) return false;
        if (self.seq_order == .source) {
            for (start..end) |id| {
                if (self.mask.bytes[id] & db_mask != 0 and self.off.u64At(id + 1) > self.off.u64At(id)) return true;
            }
            return false;
        }
        for (self.meta().mask_groups) |g| {
            if (g.mask & db_mask == 0 or g.residues == 0) continue;
            const gs: usize = @intCast(g.id_start);
            const ge: usize = gs + @as(usize, @intCast(g.sequences));
            if (start < ge and end > gs) {
                // Confirm non-empty in the overlap (only length 0 runs could be empty).
                var ri: usize = @intCast(g.runs_start);
                const re: usize = ri + @as(usize, @intCast(g.runs_count));
                while (ri < re) : (ri += 1) {
                    const r = self.runAt(ri);
                    if (r.len == 0) continue;
                    const rs: usize = @intCast(self.run_id_starts[ri]);
                    const rnd: usize = @intCast(self.run_id_starts[ri + 1]);
                    if (start < rnd and end > rs) return true;
                }
            }
        }
        return false;
    }

    /// Decompress a v1 chunk `ci` into `raw_out` (size `chunk.raw_len`).
    pub fn readChunk(
        self: *const SeqStore,
        ci: usize,
        raw_out: []u8,
        comp_buf: *std.ArrayList(u8),
        exc_buf: *std.ArrayList(u8),
        dctx: *zstd.DCtx,
        gpa: std.mem.Allocator,
    ) !void {
        const c = self.chunkAt(ci);
        std.debug.assert(raw_out.len == c.raw_len);
        const readAllAt = @import("mapped.zig").readAllAt;
        switch (self.seq_codec) {
            .raw => unreachable,
            .zstd => {
                try comp_buf.resize(gpa, @intCast(c.comp_len));
                try readAllAt(self.io, self.res_comp_file.?, comp_buf.items, c.comp_off);
                try dctx.decompressExact(raw_out, comp_buf.items);
            },
            .base20 => {
                try comp_buf.resize(gpa, @intCast(c.comp_len));
                try readAllAt(self.io, self.res_comp_file.?, comp_buf.items, c.comp_off);
                try exc_buf.resize(gpa, @intCast(c.exc_len));
                if (c.exc_len > 0) try readAllAt(self.io, self.exc_file.?, exc_buf.items, c.exc_off);
                try codec.base20Decode(raw_out, comp_buf.items, exc_buf.items);
            },
        }
    }

    pub fn dbEntry(self: *const SeqStore, name: []const u8) ?*const DbEntry {
        for (self.meta().databases) |*d| {
            if (std.mem.eql(u8, d.name, name)) return d;
        }
        return null;
    }
};
