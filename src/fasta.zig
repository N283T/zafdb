//! Streaming FASTA scanner that digitizes residues as it reads.
//!
//! Input arrives in arbitrary chunks; records, headers and lines may span
//! chunk boundaries. Results are delivered to a sink with three methods:
//! `headerPart([]const u8)` (called one or more times per header),
//! `endHeader()` and `endRecord([]const u8)` with the digitized sequence.

const std = @import("std");
const alphabet = @import("alphabet.zig");

pub const Error = error{ InvalidByte, OutOfMemory };

pub const Scanner = struct {
    gpa: std.mem.Allocator,
    kind: alphabet.Kind = .amino,
    state: State = .start,
    line_start: bool = true,
    seq: std.ArrayList(u8) = .empty,
    /// Bytes consumed before the current chunk.
    offset: u64 = 0,
    records: u64 = 0,
    /// Count of each residue code over all sequences.
    code_counts: [alphabet.max_codes]u64 = @splat(0),
    ignored_bytes: u64 = 0,
    /// Set when `feed` returns `error.InvalidByte`.
    bad_byte: u8 = 0,
    bad_offset: u64 = 0,

    const State = enum { start, header, seq };

    pub fn init(gpa: std.mem.Allocator) Scanner {
        return .{ .gpa = gpa, .kind = .amino };
    }

    pub fn initWithAlphabet(gpa: std.mem.Allocator, kind: alphabet.Kind) Scanner {
        return .{ .gpa = gpa, .kind = kind };
    }

    pub fn deinit(self: *Scanner) void {
        self.seq.deinit(self.gpa);
    }

    fn fail(self: *Scanner, byte: u8, pos: usize) Error {
        self.bad_byte = byte;
        self.bad_offset = self.offset + pos;
        return error.InvalidByte;
    }

    pub fn feed(self: *Scanner, chunk: []const u8, sink: anytype) !void {
        var i: usize = 0;
        while (i < chunk.len) {
            switch (self.state) {
                .start => {
                    switch (chunk[i]) {
                        '>' => self.state = .header,
                        '\n', ' ', '\t', '\r' => {},
                        else => |c| return self.fail(c, i),
                    }
                    i += 1;
                },
                .header => {
                    const nl = std.mem.indexOfScalarPos(u8, chunk, i, '\n') orelse chunk.len;
                    const part = chunk[i..nl];
                    if (std.mem.indexOfScalar(u8, part, '\r')) |p| return self.fail('\r', i + p);
                    if (part.len > 0) try sink.headerPart(part);
                    if (nl < chunk.len) {
                        try sink.endHeader();
                        self.state = .seq;
                        self.line_start = true;
                        i = nl + 1;
                    } else i = nl;
                },
                .seq => {
                    if (self.line_start and chunk[i] == '>') {
                        try self.endRecord(sink);
                        self.state = .header;
                        i += 1;
                        continue;
                    }
                    const nl = std.mem.indexOfScalarPos(u8, chunk, i, '\n') orelse chunk.len;
                    try self.digitize(chunk[i..nl], i);
                    if (nl < chunk.len) {
                        self.line_start = true;
                        i = nl + 1;
                    } else {
                        self.line_start = false;
                        i = nl;
                    }
                },
            }
        }
        self.offset += chunk.len;
    }

    fn digitize(self: *Scanner, line: []const u8, base: usize) Error!void {
        try self.seq.ensureUnusedCapacity(self.gpa, line.len);
        const out = self.seq.unusedCapacitySlice();
        const map = self.kind.mapTable();
        const n_syms = self.kind.symbols().len;
        var n: usize = 0;
        for (line, 0..) |c, k| {
            const code = map[c];
            if (code < n_syms) {
                out[n] = code;
                n += 1;
                self.code_counts[code] += 1;
            } else if (code == alphabet.ignored) {
                self.ignored_bytes += 1;
            } else return self.fail(c, base + k);
        }
        self.seq.items.len += n;
    }

    fn endRecord(self: *Scanner, sink: anytype) !void {
        try sink.endRecord(self.seq.items);
        self.seq.clearRetainingCapacity();
        self.records += 1;
    }

    /// Flush the last record at end of input.
    pub fn finish(self: *Scanner, sink: anytype) !void {
        switch (self.state) {
            .start => {},
            .header => {
                try sink.endHeader();
                try self.endRecord(sink);
            },
            .seq => try self.endRecord(sink),
        }
        self.state = .start;
    }
};

const TestSink = struct {
    gpa: std.mem.Allocator,
    headers: std.ArrayList([]u8) = .empty,
    seqs: std.ArrayList([]u8) = .empty,
    cur: std.ArrayList(u8) = .empty,

    fn headerPart(self: *TestSink, part: []const u8) !void {
        try self.cur.appendSlice(self.gpa, part);
    }
    fn endHeader(self: *TestSink) !void {
        try self.headers.append(self.gpa, try self.cur.toOwnedSlice(self.gpa));
    }
    fn endRecord(self: *TestSink, seq: []const u8) !void {
        const text = try self.gpa.alloc(u8, seq.len);
        for (seq, text) |code, *t| t.* = alphabet.decode(code);
        try self.seqs.append(self.gpa, text);
    }
    fn deinit(self: *TestSink) void {
        for (self.headers.items) |h| self.gpa.free(h);
        for (self.seqs.items) |s| self.gpa.free(s);
        self.headers.deinit(self.gpa);
        self.seqs.deinit(self.gpa);
        self.cur.deinit(self.gpa);
    }
};

fn scanInChunks(input: []const u8, chunk_len: usize, sink: *TestSink) !void {
    var scanner = Scanner.init(std.testing.allocator);
    defer scanner.deinit();
    var i: usize = 0;
    while (i < input.len) : (i += chunk_len) {
        try scanner.feed(input[i..@min(input.len, i + chunk_len)], sink);
    }
    try scanner.finish(sink);
}

test "records survive every chunk boundary" {
    const input = "\n>sp|P1|A one\nACDEF\nghik\n>x\n\n>y desc\nM*X-.\n12 L\n>z";
    for (1..input.len + 1) |chunk_len| {
        var sink: TestSink = .{ .gpa = std.testing.allocator };
        defer sink.deinit();
        try scanInChunks(input, chunk_len, &sink);
        try std.testing.expectEqual(@as(usize, 4), sink.headers.items.len);
        try std.testing.expectEqualStrings("sp|P1|A one", sink.headers.items[0]);
        try std.testing.expectEqualStrings("y desc", sink.headers.items[2]);
        try std.testing.expectEqualStrings("z", sink.headers.items[3]);
        try std.testing.expectEqualStrings("ACDEFGHIK", sink.seqs.items[0]);
        try std.testing.expectEqualStrings("", sink.seqs.items[1]);
        try std.testing.expectEqualStrings("M*X--L", sink.seqs.items[2]);
        try std.testing.expectEqualStrings("", sink.seqs.items[3]);
    }
}

test "invalid bytes are reported with their offset" {
    var sink: TestSink = .{ .gpa = std.testing.allocator };
    defer sink.deinit();
    var scanner = Scanner.init(std.testing.allocator);
    defer scanner.deinit();
    try std.testing.expectError(error.InvalidByte, scanner.feed(">a\nAC#D\n", &sink));
    try std.testing.expectEqual(@as(u8, '#'), scanner.bad_byte);
    try std.testing.expectEqual(@as(u64, 5), scanner.bad_offset);
}

test "text before the first header is rejected" {
    var sink: TestSink = .{ .gpa = std.testing.allocator };
    defer sink.deinit();
    var scanner = Scanner.init(std.testing.allocator);
    defer scanner.deinit();
    try std.testing.expectError(error.InvalidByte, scanner.feed("ACD\n>a\n", &sink));
}

test "carriage return in a header is rejected" {
    var sink: TestSink = .{ .gpa = std.testing.allocator };
    defer sink.deinit();
    var scanner = Scanner.init(std.testing.allocator);
    defer scanner.deinit();
    try std.testing.expectError(error.InvalidByte, scanner.feed(">a\r\nACD\n", &sink));
}

test "rna scanner normalizes T->U, X->N, I->A" {
    const RnaSink = struct {
        gpa: std.mem.Allocator,
        seqs: std.ArrayList([]u8) = .empty,
        fn headerPart(_: *@This(), _: []const u8) !void {}
        fn endHeader(_: *@This()) !void {}
        fn endRecord(self: *@This(), seq: []const u8) !void {
            const text = try self.gpa.alloc(u8, seq.len);
            for (seq, text) |code, *t| t.* = alphabet.Kind.rna.decode(code);
            try self.seqs.append(self.gpa, text);
        }
        fn deinit(self: *@This()) void {
            for (self.seqs.items) |s| self.gpa.free(s);
            self.seqs.deinit(self.gpa);
        }
    };
    var sink: RnaSink = .{ .gpa = std.testing.allocator };
    defer sink.deinit();
    var scanner = Scanner.initWithAlphabet(std.testing.allocator, .rna);
    defer scanner.deinit();
    try scanner.feed(">r1\nacgtuXI-.\n", &sink);
    try scanner.finish(&sink);
    try std.testing.expectEqual(@as(usize, 1), sink.seqs.items.len);
    try std.testing.expectEqualStrings("ACGUUNA--", sink.seqs.items[0]);
}
