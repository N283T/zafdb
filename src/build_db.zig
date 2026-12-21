//! Merge protein FASTA databases into one zafdb directory (see docs/format.md).

const std = @import("std");
const Io = std.Io;
const alphabet = @import("alphabet.zig");
const fasta = @import("fasta.zig");
const SeqTable = @import("seqtable.zig").SeqTable;

pub const format_version = 0;
pub const max_databases = 8;

pub const Input = struct { name: []const u8, path: []const u8 };

pub const Options = struct {
    out_dir: []const u8,
    inputs: []const Input,
    alphabet_kind: alphabet.Kind = .amino,
    capacity_log2: u6 = 31,
    read_buffer_bytes: usize = 16 << 20,
    progress_every_bytes: u64 = 8 << 30,
};

const write_buffer_bytes = 1 << 20;

/// A file opened for writing with its own buffer.
const OutFile = struct {
    file: Io.File,
    writer: Io.File.Writer,
    buffer: []u8,
    bytes: u64 = 0,

    fn create(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, name: []const u8) !*OutFile {
        const self = try gpa.create(OutFile);
        errdefer gpa.destroy(self);
        self.buffer = try gpa.alloc(u8, write_buffer_bytes);
        errdefer gpa.free(self.buffer);
        self.file = try dir.createFile(io, name, .{ .exclusive = true });
        self.writer = self.file.writer(io, self.buffer);
        self.bytes = 0;
        return self;
    }

    fn w(self: *OutFile) *Io.Writer {
        return &self.writer.interface;
    }

    fn writeAll(self: *OutFile, bytes: []const u8) !void {
        try self.w().writeAll(bytes);
        self.bytes += bytes.len;
    }

    fn writeInt(self: *OutFile, comptime T: type, v: T) !void {
        try self.w().writeInt(T, v, .little);
        self.bytes += @sizeOf(T);
    }

    fn close(self: *OutFile, gpa: std.mem.Allocator, io: Io) !void {
        defer {
            self.file.close(io);
            gpa.free(self.buffer);
            gpa.destroy(self);
        }
        try self.w().flush();
    }

    fn abort(self: *OutFile, gpa: std.mem.Allocator, io: Io) void {
        self.file.close(io);
        gpa.free(self.buffer);
        gpa.destroy(self);
    }
};

pub const DbStats = struct {
    name: []const u8,
    path: []const u8,
    bit: u8,
    file_bytes: u64 = 0,
    records: u64 = 0,
    residues: u64 = 0,
    header_bytes: u64 = 0,
    empty_records: u64 = 0,
    max_length: u32 = 0,
    /// Records whose sequence was seen for the first time anywhere.
    new_unique: u64 = 0,
    /// Records whose sequence first appeared in an earlier database.
    shared_with_earlier: u64 = 0,
    /// Records whose sequence already appeared earlier in this database.
    duplicate_within: u64 = 0,
    distinct_sequences: u64 = 0,
    ignored_bytes: u64 = 0,
    residue_counts: [alphabet.max_codes]u64 = @splat(0),
    seconds: f64 = 0,
};

/// Receives records from the scanner for one database.
const DbSink = struct {
    table: *SeqTable,
    res: *OutFile,
    off: *OutFile,
    ids: *OutFile,
    hdr: *OutFile,
    hdroff: *OutFile,
    stats: *DbStats,
    bit: u8,

    pub fn headerPart(self: *DbSink, part: []const u8) !void {
        try self.hdr.writeAll(part);
    }

    pub fn endHeader(_: *DbSink) !void {}

    pub fn endRecord(self: *DbSink, seq: []const u8) !void {
        const r = try self.table.getOrInsert(seq);
        const m = &self.table.masks[r.id];
        if (r.new) {
            try self.res.writeAll(seq);
            try self.off.writeInt(u64, self.res.bytes);
            self.stats.new_unique += 1;
        } else if (m.* & self.bit != 0) {
            self.stats.duplicate_within += 1;
        } else {
            self.stats.shared_with_earlier += 1;
        }
        if (m.* & self.bit == 0) self.stats.distinct_sequences += 1;
        m.* |= self.bit;
        try self.ids.writeInt(u32, r.id);
        try self.hdroff.writeInt(u64, self.hdr.bytes);
        self.stats.records += 1;
        self.stats.residues += seq.len;
        if (seq.len == 0) self.stats.empty_records += 1;
        self.stats.max_length = @max(self.stats.max_length, @as(u32, @intCast(seq.len)));
    }
};

pub const BuildError = error{ TooManyDatabases, DuplicateName, InvalidName, InvalidInput };

fn seconds(io: Io, since: Io.Timestamp) f64 {
    const ns = since.durationTo(Io.Clock.awake.now(io)).toNanoseconds();
    return @as(f64, @floatFromInt(ns)) / 1e9;
}

fn validName(name: []const u8) bool {
    if (name.len == 0 or name.len > 64) return false;
    for (name) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    return true;
}

pub fn build(gpa: std.mem.Allocator, big: std.mem.Allocator, io: Io, opts: Options, log: *Io.Writer) !void {
    if (opts.inputs.len == 0 or opts.inputs.len > max_databases) return error.TooManyDatabases;
    for (opts.inputs, 0..) |a, i| {
        if (!validName(a.name)) return error.InvalidName;
        for (opts.inputs[0..i]) |b| if (std.mem.eql(u8, a.name, b.name)) return error.DuplicateName;
    }

    const cwd = Io.Dir.cwd();
    // Verify all inputs can be opened before creating out_dir or allocating
    // the large hash table.
    for (opts.inputs) |input| {
        const f = try cwd.openFile(io, input.path, .{});
        f.close(io);
    }

    try cwd.createDir(io, opts.out_dir, .default_dir);
    var dir = try cwd.openDir(io, opts.out_dir, .{});
    defer dir.close(io);

    var table = try SeqTable.init(big, opts.capacity_log2);
    defer table.deinit();

    const res = try OutFile.create(gpa, io, dir, "seq.res");
    var res_open = true;
    errdefer if (res_open) res.abort(gpa, io);
    const off = try OutFile.create(gpa, io, dir, "seq.off");
    var off_open = true;
    errdefer if (off_open) off.abort(gpa, io);
    try off.writeInt(u64, 0);

    const stats = try gpa.alloc(DbStats, opts.inputs.len);
    defer gpa.free(stats);
    const read_buf = try gpa.alloc(u8, opts.read_buffer_bytes);
    defer gpa.free(read_buf);

    const t_all = Io.Clock.awake.now(io);
    for (opts.inputs, stats, 0..) |input, *st, k| {
        st.* = .{ .name = input.name, .path = input.path, .bit = @as(u8, 1) << @intCast(k) };
        const t0 = Io.Clock.awake.now(io);
        var file = try cwd.openFile(io, input.path, .{});
        defer file.close(io);
        st.file_bytes = (try file.stat(io)).size;

        var name_buf: [96]u8 = undefined;
        const ids = try OutFile.create(gpa, io, dir, try std.fmt.bufPrint(&name_buf, "db.{s}.ids", .{input.name}));
        var ids_open = true;
        errdefer if (ids_open) ids.abort(gpa, io);
        const hdr = try OutFile.create(gpa, io, dir, try std.fmt.bufPrint(&name_buf, "db.{s}.hdr", .{input.name}));
        var hdr_open = true;
        errdefer if (hdr_open) hdr.abort(gpa, io);
        const hdroff = try OutFile.create(gpa, io, dir, try std.fmt.bufPrint(&name_buf, "db.{s}.hdroff", .{input.name}));
        var hdroff_open = true;
        errdefer if (hdroff_open) hdroff.abort(gpa, io);
        try hdroff.writeInt(u64, 0);

        var sink: DbSink = .{ .table = &table, .res = res, .off = off, .ids = ids, .hdr = hdr, .hdroff = hdroff, .stats = st, .bit = st.bit };
        var scanner = fasta.Scanner.initWithAlphabet(gpa, opts.alphabet_kind);
        defer scanner.deinit();

        try log.print("[{s}] {s} ({d:.1} GB)\n", .{ input.name, input.path, gb(st.file_bytes) });
        try log.flush();
        var next_report = opts.progress_every_bytes;
        while (true) {
            const n = file.readStreaming(io, &.{read_buf}) catch |err| switch (err) {
                error.EndOfStream => break,
                else => return err,
            };
            scanner.feed(read_buf[0..n], &sink) catch |err| {
                if (err == error.InvalidByte) {
                    try log.print("[{s}] invalid byte 0x{x:0>2} at offset {d} (record {d})\n", .{ input.name, scanner.bad_byte, scanner.bad_offset, scanner.records });
                    try log.flush();
                    return error.InvalidInput;
                }
                return err;
            };
            if (scanner.offset >= next_report) {
                next_report += opts.progress_every_bytes;
                const s = seconds(io, t0);
                try log.print("[{s}] {d:.1}/{d:.1} GB  {d:.2} GB/s  records={d} unique_total={d}\n", .{ input.name, gb(scanner.offset), gb(st.file_bytes), gb(scanner.offset) / s, st.records, table.ids() });
                try log.flush();
            }
        }
        try scanner.finish(&sink);
        if (scanner.offset != st.file_bytes) return error.InvalidInput;

        st.header_bytes = hdr.bytes;
        st.ignored_bytes = scanner.ignored_bytes;
        st.residue_counts = scanner.code_counts;
        ids_open = false;
        try ids.close(gpa, io);
        hdr_open = false;
        try hdr.close(gpa, io);
        hdroff_open = false;
        try hdroff.close(gpa, io);
        st.seconds = seconds(io, t0);
        try log.print("[{s}] done in {d:.0} s: records={d} new_unique={d} shared_with_earlier={d} duplicate_within={d}\n", .{ input.name, st.seconds, st.records, st.new_unique, st.shared_with_earlier, st.duplicate_within });
        try log.flush();
    }

    const unique_residues = res.bytes;
    res_open = false;
    try res.close(gpa, io);
    off_open = false;
    try off.close(gpa, io);
    {
        const mask_file = try OutFile.create(gpa, io, dir, "seq.mask");
        var mask_open = true;
        errdefer if (mask_open) mask_file.abort(gpa, io);
        try mask_file.writeAll(table.masks[0..table.ids()]);
        mask_open = false;
        try mask_file.close(gpa, io);
    }
    try writeMeta(gpa, io, dir, &table, stats, unique_residues, seconds(io, t_all), opts.capacity_log2, opts.alphabet_kind);
    try log.print("unique sequences={d} unique residues={d}\n", .{ table.ids(), unique_residues });
    try log.flush();
}

fn gb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / 1e9;
}

const MaskGroup = struct {
    mask: u8,
    databases: []const []const u8,
    sequences: u64,
    residues: u64,
};

const ResidueCount = struct { symbol: []const u8, count: u64 };

const DbMeta = struct {
    name: []const u8,
    path: []const u8,
    bit: u8,
    file_bytes: u64,
    records: u64,
    distinct_sequences: u64,
    residues: u64,
    header_bytes: u64,
    empty_records: u64,
    max_length: u32,
    new_unique: u64,
    shared_with_earlier: u64,
    duplicate_within: u64,
    ignored_bytes: u64,
    noncanonical_residues: []const ResidueCount,
    seconds: f64,
};

const Meta = struct {
    format: []const u8 = "zafdb",
    version: u32 = format_version,
    alphabet: []const u8 = alphabet.symbols,
    capacity_log2: u6,
    unique_sequences: u64,
    unique_residues: u64,
    /// Residues a per-database scan reads (sum over databases).
    scanned_residues_separate: u64,
    build_seconds: f64,
    databases: []const DbMeta,
    mask_groups: []const MaskGroup,
};

fn writeMeta(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, table: *const SeqTable, stats: []const DbStats, unique_residues: u64, total_seconds: f64, capacity_log2: u6, kind: alphabet.Kind) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var group_seqs: [256]u64 = @splat(0);
    var group_res: [256]u64 = @splat(0);
    for (table.masks[0..table.ids()], table.lens[0..table.ids()]) |m, len| {
        group_seqs[m] += 1;
        group_res[m] += len;
    }
    var groups: std.ArrayList(MaskGroup) = .empty;
    for (0..256) |m| {
        if (group_seqs[m] == 0) continue;
        var names: std.ArrayList([]const u8) = .empty;
        for (stats) |s| if (m & s.bit != 0) try names.append(arena, s.name);
        try groups.append(arena, .{ .mask = @intCast(m), .databases = names.items, .sequences = group_seqs[m], .residues = group_res[m] });
    }

    var scanned: u64 = 0;
    const dbs = try arena.alloc(DbMeta, stats.len);
    for (stats, dbs) |s, *d| {
        scanned += s.residues;
        const syms = kind.symbols();
        const k = kind.canonicalCount();
        var nc: std.ArrayList(ResidueCount) = .empty;
        for (s.residue_counts[0..syms.len], 0..) |count, code| {
            if (code < k or count == 0) continue;
            try nc.append(arena, .{ .symbol = syms[code .. code + 1], .count = count });
        }
        d.* = .{
            .name = s.name,
            .path = s.path,
            .bit = s.bit,
            .file_bytes = s.file_bytes,
            .records = s.records,
            .distinct_sequences = s.distinct_sequences,
            .residues = s.residues,
            .header_bytes = s.header_bytes,
            .empty_records = s.empty_records,
            .max_length = s.max_length,
            .new_unique = s.new_unique,
            .shared_with_earlier = s.shared_with_earlier,
            .duplicate_within = s.duplicate_within,
            .ignored_bytes = s.ignored_bytes,
            .noncanonical_residues = nc.items,
            .seconds = s.seconds,
        };
    }

    const meta: Meta = .{
        .alphabet = kind.symbols(),
        .capacity_log2 = capacity_log2,
        .unique_sequences = table.ids(),
        .unique_residues = unique_residues,
        .scanned_residues_separate = scanned,
        .build_seconds = total_seconds,
        .databases = dbs,
        .mask_groups = groups.items,
    };
    const out = try OutFile.create(gpa, io, dir, "meta.json");
    var out_open = true;
    errdefer if (out_open) out.abort(gpa, io);
    try std.json.Stringify.value(meta, .{ .whitespace = .indent_2 }, out.w());
    try out.writeAll("\n");
    out_open = false;
    try out.close(gpa, io);
}
