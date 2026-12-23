//! zafdb: build and inspect merged binary protein databases for AF3 searches.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const alphabet = @import("alphabet.zig");
const build_db = @import("build_db.zig");
const compact = @import("compact.zig");
const dump = @import("dump.zig");
const meta = @import("meta.zig");
const msv = @import("msv.zig");
const scan = @import("scan.zig");
const store_mod = @import("store.zig");

const usage =
    \\zafdb - merged binary protein and RNA databases for AF3 MSA searches
    \\
    \\usage:
    \\  zafdb [--passive-io] COMMAND ...
    \\  zafdb build --out DIR [--alphabet amino|rna] [--capacity-log2 N] NAME=FASTA [NAME=FASTA ...]
    \\  zafdb compact SRC_V0 DST_V1 [--seq-order mask_len|source] [--within-run mid|none] [--seq-codec zstd|base20] [--seq-level N] [--hdr-level N] [--chunk-bytes N] [--hdr-block-recs N] [--threads N]
    \\  zafdb info [--json] DIR
    \\  zafdb dump DIR NAME
    \\  zafdb msv --db DIR --out OUTDIR [--max-p P] [--vit-p P] [--strand both|watson|crick] [--threads N] [--dbs SPEC] [--input-io read|mmap] [--gpu] [--gpu-cpu-threads N] QUERY.hmm ...
    \\  zafdb extract DIR NAME PASSFILE
    \\
    \\--passive-io:
    \\  macOS: make this process's disk I/O passive (IOPOL_PASSIVE) so it does
    \\  not throttle lower-priority I/O such as an on-access file scanner's
    \\  (Microsoft Defender), which file opens wait for. No effect elsewhere.
    \\
    \\build:
    \\  Merge up to 8 FASTA files into DIR (must not exist). Identical
    \\  sequences are stored once; every record keeps its header and its
    \\  link to the shared sequence. See docs/format.md.
    \\  --alphabet A       amino (default) or rna (Easel eslRNA: T->U, X->N, I->A)
    \\  --capacity-log2 N  Hash table slots = 2^N, holds up to 0.75 * 2^N
    \\                     distinct sequences (default 31, about 24 GB of RAM)
    \\
    \\compact:
    \\  Convert a v0 store into a searchable compressed v1 store (requires libzstd
    \\  via $ZAFDB_LIBZSTD, standard paths, PATH zstd, or /nix/store).
    \\
    \\info:
    \\  Show database summary from DIR/meta.json (or raw JSON with --json).
    \\
    \\dump:
    \\  Write database NAME of DIR to stdout as FASTA, one line per sequence.
    \\
    \\msv:
    \\  Score every unique sequence against each query profile (HMMER3 text
    \\  format, e.g. from `hmmbuild --singlemx`) with an 8-bit MSV filter (amino)
    \\  or SSV filter (RNA). Writes OUTDIR/<query>.pass (sorted u32 ids) and msv.json.
    \\  --max-p P     P-value cutoff (default: 0.001 for amino, 0.025 for RNA)
    \\  --vit-p P     RNA Stage 2 16-bit Viterbi P-value cutoff (default: 0.006;
    \\                0 disables Stage 2; unused for amino)
    \\  --strand S    RNA strand to scan: both (default), watson, or crick
    \\  --threads N   Worker threads (default: all CPUs)
    \\  --dbs SPEC    Databases to score: comma-separated names (e.g. uniprot,uniref90)
    \\                or integer bitmask (decimal or 0x...)
    \\  --gpu         Also score on the GPU (Metal on macOS, CUDA on Linux); GPU and CPU workers
    \\                share the work
    \\  --gpu-cpu-threads N  CPU workers alongside the GPU (default: CPUs - 1;
    \\                0 for GPU only)
    \\  --input-io M  read (default): large positional reads per chunk;
    \\                mmap: page faults on demand (slow once seq.res exceeds
    \\                the page cache)
    \\
    \\extract:
    \\  Write the records of database NAME whose sequence is in PASSFILE as
    \\  FASTA to stdout, in source order.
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

    var argv = args.items;
    if (std.mem.eql(u8, argv[0], "--passive-io")) {
        usePassiveDiskIo();
        argv = argv[1..];
        if (argv.len == 0) return usageError(stderr, "missing command");
    }
    const cmd = argv[0];
    const rest = argv[1..];
    if (std.mem.eql(u8, cmd, "build")) return runBuild(gpa, io, rest, stderr);
    if (std.mem.eql(u8, cmd, "compact")) return runCompact(gpa, io, rest, stderr);
    if (std.mem.eql(u8, cmd, "info")) return runInfo(gpa, io, rest, stderr);
    if (std.mem.eql(u8, cmd, "dump")) {
        if (rest.len != 2) return usageError(stderr, "dump takes DIR and NAME");
        var out_buf: [1 << 20]u8 = undefined;
        var out_writer = Io.File.stdout().writerStreaming(io, &out_buf);
        _ = try dump.dump(gpa, io, rest[0], rest[1], &out_writer.interface);
        try out_writer.interface.flush();
        return 0;
    }
    if (std.mem.eql(u8, cmd, "extract")) {
        if (rest.len != 3) return usageError(stderr, "extract takes DIR, NAME and PASSFILE");
        const n: usize = blk: {
            var parsed = try meta.load(gpa, io, rest[0]);
            defer parsed.deinit();
            break :blk @intCast(parsed.value.unique_sequences);
        };
        var set = try dump.loadPass(gpa, io, rest[2], n);
        defer set.deinit(gpa);
        var out_buf: [1 << 20]u8 = undefined;
        var out_writer = Io.File.stdout().writerStreaming(io, &out_buf);
        const written = try dump.extract(gpa, io, rest[0], rest[1], &set, try std.Thread.getCpuCount(), &out_writer.interface);
        try out_writer.interface.flush();
        try stderr.print("extract: {d} records\n", .{written});
        try stderr.flush();
        return 0;
    }
    if (std.mem.eql(u8, cmd, "msv")) return runMsv(gpa, io, rest, stderr);
    return usageError(stderr, "unknown command");
}

fn runCompact(gpa: std.mem.Allocator, io: Io, args: []const []const u8, stderr: *Io.Writer) !u8 {
    var opts: compact.Options = .{ .src_dir = "", .dst_dir = "" };
    var pos: usize = 0;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.startsWith(u8, a, "--")) {
            i += 1;
            if (i == args.len) return usageError(stderr, "option needs a value");
            const v = args[i];
            if (std.mem.eql(u8, a, "--seq-order")) {
                opts.seq_order = std.meta.stringToEnum(store_mod.SeqOrder, v) orelse return usageError(stderr, "--seq-order must be mask_len or source");
            } else if (std.mem.eql(u8, a, "--within-run")) {
                opts.within_run_sort = std.meta.stringToEnum(compact.WithinRunSort, v) orelse return usageError(stderr, "--within-run must be mid or none");
            } else if (std.mem.eql(u8, a, "--seq-codec")) {
                opts.seq_codec = std.meta.stringToEnum(store_mod.SeqCodec, v) orelse return usageError(stderr, "--seq-codec must be zstd or base20");
                if (opts.seq_codec == .raw) return usageError(stderr, "--seq-codec must be zstd or base20");
            } else if (std.mem.eql(u8, a, "--seq-level")) {
                opts.seq_level = std.fmt.parseInt(i32, v, 10) catch return usageError(stderr, "bad --seq-level");
            } else if (std.mem.eql(u8, a, "--hdr-level")) {
                opts.hdr_level = std.fmt.parseInt(i32, v, 10) catch return usageError(stderr, "bad --hdr-level");
            } else if (std.mem.eql(u8, a, "--chunk-bytes")) {
                opts.chunk_bytes = std.fmt.parseInt(usize, v, 10) catch return usageError(stderr, "bad --chunk-bytes");
            } else if (std.mem.eql(u8, a, "--hdr-block-recs")) {
                opts.hdr_block_recs = std.fmt.parseInt(u32, v, 10) catch return usageError(stderr, "bad --hdr-block-recs");
            } else if (std.mem.eql(u8, a, "--threads")) {
                opts.threads = std.fmt.parseInt(usize, v, 10) catch return usageError(stderr, "bad --threads");
            } else {
                return usageError(stderr, "unknown compact option");
            }
        } else if (pos == 0) {
            opts.src_dir = a;
            pos += 1;
        } else if (pos == 1) {
            opts.dst_dir = a;
            pos += 1;
        } else {
            return usageError(stderr, "compact takes SRC_V0 DST_V1");
        }
    }
    if (pos != 2) return usageError(stderr, "compact takes SRC_V0 DST_V1");
    compact.compact(gpa, io, opts, stderr) catch |err| {
        try stderr.print("error: compact failed: {t}\n", .{err});
        try stderr.flush();
        return 1;
    };
    return 0;
}

fn runInfo(gpa: std.mem.Allocator, io: Io, args: []const []const u8, stderr: *Io.Writer) !u8 {
    var raw_json = false;
    var db_dir: ?[]const u8 = null;
    for (args) |a| {
        if (std.mem.eql(u8, a, "--json")) {
            raw_json = true;
        } else if (db_dir == null) {
            db_dir = a;
        } else {
            return usageError(stderr, "info takes [--json] DIR");
        }
    }
    const dir = db_dir orelse return usageError(stderr, "info takes [--json] DIR");
    var out_buf: [16384]u8 = undefined;
    var out_writer = Io.File.stdout().writerStreaming(io, &out_buf);
    meta.printInfo(gpa, io, dir, raw_json, &out_writer.interface) catch |err| {
        try stderr.print("error: info failed: {t}\n", .{err});
        try stderr.flush();
        return 1;
    };
    try out_writer.interface.flush();
    return 0;
}

fn runMsv(gpa: std.mem.Allocator, io: Io, args: []const []const u8, stderr: *Io.Writer) !u8 {
    var opts: scan.Options = .{ .db_dir = "", .out_dir = "", .hmm_paths = &.{} };
    var hmms: std.ArrayList([]const u8) = .empty;
    defer hmms.deinit(gpa);
    var dbs_spec: ?[]const u8 = null;
    var gpu_cpu_set = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const takes_value = std.mem.eql(u8, a, "--db") or std.mem.eql(u8, a, "--out") or std.mem.eql(u8, a, "--max-p") or
            std.mem.eql(u8, a, "--vit-p") or
            std.mem.eql(u8, a, "--strand") or
            std.mem.eql(u8, a, "--threads") or std.mem.eql(u8, a, "--dbs") or std.mem.eql(u8, a, "--input-io") or
            std.mem.eql(u8, a, "--gpu-cpu-threads");
        if (std.mem.eql(u8, a, "--gpu")) {
            opts.gpu = true;
            continue;
        }
        if (!takes_value) {
            try hmms.append(gpa, a);
            continue;
        }
        i += 1;
        if (i == args.len) return usageError(stderr, "option needs a value");
        const v = args[i];
        if (std.mem.eql(u8, a, "--db")) opts.db_dir = v else if (std.mem.eql(u8, a, "--out")) opts.out_dir = v else if (std.mem.eql(u8, a, "--max-p")) {
            opts.max_p = std.fmt.parseFloat(f64, v) catch return usageError(stderr, "bad --max-p");
        } else if (std.mem.eql(u8, a, "--vit-p")) {
            opts.vit_p = std.fmt.parseFloat(f64, v) catch return usageError(stderr, "bad --vit-p");
        } else if (std.mem.eql(u8, a, "--strand")) {
            opts.strand = std.meta.stringToEnum(msv.Strand, v) orelse return usageError(stderr, "--strand must be both, watson, or crick");
        } else if (std.mem.eql(u8, a, "--threads")) {
            opts.threads = std.fmt.parseInt(usize, v, 10) catch return usageError(stderr, "bad --threads");
        } else if (std.mem.eql(u8, a, "--gpu-cpu-threads")) {
            opts.cpu_with_gpu = std.fmt.parseInt(usize, v, 10) catch return usageError(stderr, "bad --gpu-cpu-threads");
            gpu_cpu_set = true;
        } else if (std.mem.eql(u8, a, "--input-io")) {
            opts.input_io = std.meta.stringToEnum(scan.InputIo, v) orelse return usageError(stderr, "--input-io must be read or mmap");
        } else {
            dbs_spec = v;
        }
    }
    if (opts.db_dir.len == 0 or opts.out_dir.len == 0 or hmms.items.len == 0) return usageError(stderr, "msv needs --db, --out and at least one query");
    if (dbs_spec) |spec| {
        opts.db_mask = meta.resolveDbMask(gpa, io, opts.db_dir, spec) catch |err| {
            try stderr.print("error: bad --dbs '{s}': {t}\n", .{ spec, err });
            try stderr.flush();
            return 2;
        };
    }
    opts.hmm_paths = hmms.items;
    if (opts.gpu and !gpu_cpu_set) {
        const cpus = if (opts.threads > 0) opts.threads else try std.Thread.getCpuCount();
        opts.cpu_with_gpu = cpus -| 1;
    }
    scan.run(gpa, io, opts, stderr) catch |err| {
        try stderr.print("error: msv failed: {t}\n", .{err});
        try stderr.flush();
        return 1;
    };
    return 0;
}

/// The macOS disk I/O policy calls of `<sys/resource.h>`.
const darwin_iopolicy = struct {
    const type_disk: c_int = 0; // IOPOL_TYPE_DISK
    const scope_process: c_int = 0; // IOPOL_SCOPE_PROCESS
    const passive: c_int = 2; // IOPOL_PASSIVE

    extern "c" fn setiopolicy_np(iotype: c_int, scope: c_int, policy: c_int) c_int;
    extern "c" fn getiopolicy_np(iotype: c_int, scope: c_int) c_int;
};

/// Keep this process's priority but stop it from throttling lower-priority
/// disk I/O on the same device. On-access scanners read at that tier and the
/// first open() of a file waits for their verdict, so a normal-tier process
/// can slow down the scan it is waiting on (zsasa paper, Supplementary
/// Note S2). A failure is ignored.
fn usePassiveDiskIo() void {
    if (builtin.os.tag == .macos) {
        _ = darwin_iopolicy.setiopolicy_np(darwin_iopolicy.type_disk, darwin_iopolicy.scope_process, darwin_iopolicy.passive);
    }
}

test "usePassiveDiskIo sets the passive policy on macOS" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    usePassiveDiskIo();
    try std.testing.expectEqual(darwin_iopolicy.passive, darwin_iopolicy.getiopolicy_np(darwin_iopolicy.type_disk, darwin_iopolicy.scope_process));
}

fn usageError(stderr: *Io.Writer, msg: []const u8) !u8 {
    try stderr.print("error: {s}\n\n{s}", .{ msg, usage });
    try stderr.flush();
    return 2;
}

fn runBuild(gpa: std.mem.Allocator, io: Io, args: []const []const u8, stderr: *Io.Writer) !u8 {
    var out_dir: ?[]const u8 = null;
    var alphabet_kind: alphabet.Kind = .amino;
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
        } else if (std.mem.eql(u8, a, "--alphabet")) {
            i += 1;
            if (i == args.len) return usageError(stderr, "--alphabet needs a value");
            alphabet_kind = std.meta.stringToEnum(alphabet.Kind, args[i]) orelse return usageError(stderr, "--alphabet must be amino or rna");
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
        .alphabet_kind = alphabet_kind,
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
    _ = @import("hmm.zig");
    _ = @import("msv.zig");
    _ = @import("viterbi.zig");
    _ = @import("codec.zig");
    _ = @import("zstd.zig");
    _ = @import("meta.zig");
    _ = @import("scan.zig");
    if (builtin.os.tag == .macos or (builtin.os.tag == .linux and builtin.link_libc)) _ = @import("gpu_scan.zig");
}
