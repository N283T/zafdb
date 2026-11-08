//! zafdb: build and inspect merged binary protein databases for AF3 searches.

const std = @import("std");
const Io = std.Io;
const build_db = @import("build_db.zig");
const dump = @import("dump.zig");

const usage =
    \\zafdb - merged binary protein databases for AF3 MSA searches
    \\
    \\usage:
    \\  zafdb build --out DIR [--capacity-log2 N] NAME=FASTA [NAME=FASTA ...]
    \\  zafdb dump DIR NAME
    \\
    \\build:
    \\  Merge up to 8 protein FASTA files into DIR (must not exist). Identical
    \\  sequences are stored once; every record keeps its header and its
    \\  link to the shared sequence. See docs/format.md.
    \\  --capacity-log2 N  Hash table slots = 2^N, holds up to 0.75 * 2^N
    \\                     distinct sequences (default 31, about 24 GB of RAM)
    \\
    \\dump:
    \\  Write database NAME of DIR to stdout as FASTA, one line per sequence.
    \\
;

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(gpa);
    var it = std.process.Args.Iterator.init(init.minimal.args);
    _ = it.next();
    while (it.next()) |a| try args.append(gpa, a);

    var err_buf: [4096]u8 = undefined;
    var err_writer = Io.File.stderr().writerStreaming(io, &err_buf);
    const stderr = &err_writer.interface;

    if (args.items.len == 0 or std.mem.eql(u8, args.items[0], "-h") or std.mem.eql(u8, args.items[0], "--help")) {
        try stderr.writeAll(usage);
        try stderr.flush();
        return if (args.items.len == 0) 2 else 0;
    }

    const cmd = args.items[0];
    const rest = args.items[1..];
    if (std.mem.eql(u8, cmd, "build")) return runBuild(gpa, io, rest, stderr);
    if (std.mem.eql(u8, cmd, "dump")) {
        if (rest.len != 2) return usageError(stderr, "dump takes DIR and NAME");
        var out_buf: [1 << 20]u8 = undefined;
        var out_writer = Io.File.stdout().writerStreaming(io, &out_buf);
        try dump.dump(gpa, io, rest[0], rest[1], &out_writer.interface);
        try out_writer.interface.flush();
        return 0;
    }
    return usageError(stderr, "unknown command");
}

fn usageError(stderr: *Io.Writer, msg: []const u8) !u8 {
    try stderr.print("error: {s}\n\n{s}", .{ msg, usage });
    try stderr.flush();
    return 2;
}

fn runBuild(gpa: std.mem.Allocator, io: Io, args: []const []const u8, stderr: *Io.Writer) !u8 {
    var out_dir: ?[]const u8 = null;
    var capacity_log2: u6 = 31;
    var inputs: std.ArrayList(build_db.Input) = .empty;
    defer inputs.deinit(gpa);

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--out")) {
            i += 1;
            if (i == args.len) return usageError(stderr, "--out needs a value");
            out_dir = args[i];
        } else if (std.mem.eql(u8, a, "--capacity-log2")) {
            i += 1;
            if (i == args.len) return usageError(stderr, "--capacity-log2 needs a value");
            const v = std.fmt.parseInt(u6, args[i], 10) catch return usageError(stderr, "bad --capacity-log2");
            if (v < 4 or v > 34) return usageError(stderr, "--capacity-log2 must be in 4..34");
            capacity_log2 = v;
        } else if (std.mem.indexOfScalar(u8, a, '=')) |eq| {
            try inputs.append(gpa, .{ .name = a[0..eq], .path = a[eq + 1 ..] });
        } else return usageError(stderr, "expected NAME=FASTA");
    }
    const out = out_dir orelse return usageError(stderr, "--out is required");

    build_db.build(gpa, std.heap.page_allocator, io, .{
        .out_dir = out,
        .inputs = inputs.items,
        .capacity_log2 = capacity_log2,
    }, stderr) catch |err| {
        try stderr.print("error: build failed: {t}\n", .{err});
        try stderr.flush();
        return 1;
    };
    return 0;
}

test {
    _ = @import("alphabet.zig");
    _ = @import("fasta.zig");
    _ = @import("seqtable.zig");
}
