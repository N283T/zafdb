//! Read and inspect zafdb `meta.json` metadata.

const std = @import("std");
const Io = std.Io;

pub const DbEntry = struct {
    name: []const u8,
    path: []const u8 = "",
    bit: u8,
    file_bytes: u64 = 0,
    records: u64 = 0,
    distinct_sequences: u64 = 0,
    residues: u64 = 0,
    max_length: u32 = 0,
    new_unique: u64 = 0,
    shared_with_earlier: u64 = 0,
    duplicate_within: u64 = 0,
};

pub const StoreMeta = struct {
    format: []const u8 = "zafdb",
    version: u32 = 0,
    unique_sequences: u64 = 0,
    unique_residues: u64 = 0,
    scanned_residues_separate: u64 = 0,
    build_seconds: f64 = 0,
    databases: []const DbEntry = &.{},
};

pub fn load(gpa: std.mem.Allocator, io: Io, db_dir: []const u8) !std.json.Parsed(StoreMeta) {
    var dir = try Io.Dir.cwd().openDir(io, db_dir, .{});
    defer dir.close(io);
    const text = try dir.readFileAlloc(io, "meta.json", gpa, .limited(16 << 20));
    defer gpa.free(text);
    return std.json.parseFromSlice(StoreMeta, gpa, text, .{
        .ignore_unknown_fields = true,
        .allocate = .alloc_always,
    });
}

/// Parse `--dbs` as either an integer bitmask (decimal or `0x...`) or a
/// comma-separated list of database names resolved via `meta.json`.
pub fn resolveDbMask(gpa: std.mem.Allocator, io: Io, db_dir: []const u8, spec: []const u8) !u8 {
    if (spec.len == 0) return error.InvalidDbSpec;
    if (std.fmt.parseInt(u8, spec, 0)) |mask| {
        return mask;
    } else |_| {}

    var parsed = try load(gpa, io, db_dir);
    defer parsed.deinit();
    var mask: u8 = 0;
    var it = std.mem.splitScalar(u8, spec, ',');
    while (it.next()) |name| {
        if (name.len == 0) return error.InvalidDbSpec;
        var found: ?u8 = null;
        for (parsed.value.databases) |db| {
            if (std.mem.eql(u8, db.name, name)) {
                found = db.bit;
                break;
            }
        }
        const bit = found orelse return error.UnknownDatabase;
        mask |= bit;
    }
    return mask;
}

pub fn printInfo(gpa: std.mem.Allocator, io: Io, db_dir: []const u8, raw_json: bool, out: *Io.Writer) !void {
    if (raw_json) {
        var dir = try Io.Dir.cwd().openDir(io, db_dir, .{});
        defer dir.close(io);
        const text = try dir.readFileAlloc(io, "meta.json", gpa, .limited(16 << 20));
        defer gpa.free(text);
        try out.writeAll(text);
        return;
    }
    var parsed = try load(gpa, io, db_dir);
    defer parsed.deinit();
    const m = parsed.value;
    const saved_pct: f64 = if (m.scanned_residues_separate > 0)
        100.0 * (1.0 - @as(f64, @floatFromInt(m.unique_residues)) / @as(f64, @floatFromInt(m.scanned_residues_separate)))
    else
        0.0;
    try out.print(
        "zafdb v{d}: {s}\n" ++
            "unique sequences: {d}\n" ++
            "unique residues:  {d} ({d:.2} G; separate sum {d:.2} G, -{d:.1}%)\n" ++
            "databases ({d}):\n",
        .{
            m.version,
            db_dir,
            m.unique_sequences,
            m.unique_residues,
            @as(f64, @floatFromInt(m.unique_residues)) / 1e9,
            @as(f64, @floatFromInt(m.scanned_residues_separate)) / 1e9,
            saved_pct,
            m.databases.len,
        },
    );
    for (m.databases) |db| {
        try out.print(
            "  {s:<12} bit=0x{x:0>2}  records={d:<11} distinct={d:<11} residues={d:.2}G  max_len={d}\n",
            .{
                db.name,
                db.bit,
                db.records,
                db.distinct_sequences,
                @as(f64, @floatFromInt(db.residues)) / 1e9,
                db.max_length,
            },
        );
    }
}

test "resolveDbMask accepts integers and database names" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const sample_meta =
        \\{
        \\  "format": "zafdb",
        \\  "version": 0,
        \\  "unique_sequences": 10,
        \\  "unique_residues": 1000,
        \\  "scanned_residues_separate": 1200,
        \\  "databases": [
        \\    {"name": "uniprot", "bit": 1, "records": 5, "distinct_sequences": 5, "residues": 500, "max_length": 120},
        \\    {"name": "uniref90", "bit": 2, "records": 4, "distinct_sequences": 4, "residues": 400, "max_length": 110},
        \\    {"name": "mgnify", "bit": 4, "records": 3, "distinct_sequences": 3, "residues": 300, "max_length": 100}
        \\  ]
        \\}
    ;
    const f = try tmp.dir.createFile(io, "meta.json", .{});
    defer f.close(io);
    try f.writeStreamingAll(io, sample_meta);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..len];

    try std.testing.expectEqual(@as(u8, 0x0f), try resolveDbMask(gpa, io, dir_path, "15"));
    try std.testing.expectEqual(@as(u8, 0x05), try resolveDbMask(gpa, io, dir_path, "0x05"));
    try std.testing.expectEqual(@as(u8, 0x05), try resolveDbMask(gpa, io, dir_path, "uniprot,mgnify"));
    try std.testing.expectError(error.UnknownDatabase, resolveDbMask(gpa, io, dir_path, "uniprot,nope"));
    try std.testing.expectError(error.InvalidDbSpec, resolveDbMask(gpa, io, dir_path, ""));
}
