//! Open-addressing table that assigns dense ids to distinct sequences.
//!
//! A sequence is identified by two independent 64-bit XXH3 hashes. The first
//! one drives probing and lives in the table; the second (seeded with the
//! length) is stored per id and checked on every key match.

const std = @import("std");

const XxHash3 = std.hash.XxHash3;
const empty_key: u64 = 0;
const seed2_base: u64 = 0x9E37_79B9_7F4A_7C15;

pub const Result = struct { id: u32, new: bool };

pub const SeqTable = struct {
    allocator: std.mem.Allocator,
    keys: []u64,
    slot_ids: []u32,
    /// Per id: second hash, length and database membership bits.
    hash2: []u64,
    lens: []u32,
    masks: []u8,
    count: u32 = 0,

    /// `capacity_log2` sets the slot count; the table accepts up to 3/4 of
    /// that many distinct sequences.
    pub fn init(allocator: std.mem.Allocator, capacity_log2: u6) !SeqTable {
        const cap = @as(usize, 1) << capacity_log2;
        const max_ids = cap / 4 * 3;
        const keys = try allocator.alloc(u64, cap);
        errdefer allocator.free(keys);
        @memset(keys, empty_key);
        const slot_ids = try allocator.alloc(u32, cap);
        errdefer allocator.free(slot_ids);
        const hash2 = try allocator.alloc(u64, max_ids);
        errdefer allocator.free(hash2);
        const lens = try allocator.alloc(u32, max_ids);
        errdefer allocator.free(lens);
        const masks = try allocator.alloc(u8, max_ids);
        return .{ .allocator = allocator, .keys = keys, .slot_ids = slot_ids, .hash2 = hash2, .lens = lens, .masks = masks };
    }

    pub fn deinit(self: *SeqTable) void {
        self.allocator.free(self.keys);
        self.allocator.free(self.slot_ids);
        self.allocator.free(self.hash2);
        self.allocator.free(self.lens);
        self.allocator.free(self.masks);
    }

    pub fn ids(self: *const SeqTable) usize {
        return self.count;
    }

    pub fn getOrInsert(self: *SeqTable, seq: []const u8) error{ TableFull, SequenceTooLong }!Result {
        if (seq.len > std.math.maxInt(u32)) return error.SequenceTooLong;
        var h1 = XxHash3.hash(0, seq);
        if (h1 == empty_key) h1 = 1;
        const h2 = XxHash3.hash(seed2_base ^ seq.len, seq);
        const mask = self.keys.len - 1;
        var slot: usize = @intCast(h1 & mask);
        while (true) : (slot = (slot + 1) & mask) {
            const key = self.keys[slot];
            if (key == empty_key) break;
            if (key == h1) {
                const id = self.slot_ids[slot];
                if (self.hash2[id] == h2) return .{ .id = id, .new = false };
            }
        }
        if (self.count == self.hash2.len) return error.TableFull;
        const id = self.count;
        self.keys[slot] = h1;
        self.slot_ids[slot] = id;
        self.hash2[id] = h2;
        self.lens[id] = @intCast(seq.len);
        self.masks[id] = 0;
        self.count += 1;
        return .{ .id = id, .new = true };
    }
};

test "identical sequences share an id" {
    var t = try SeqTable.init(std.testing.allocator, 4);
    defer t.deinit();
    const a = try t.getOrInsert(&.{ 1, 2, 3 });
    const b = try t.getOrInsert(&.{ 1, 2, 4 });
    const c = try t.getOrInsert(&.{ 1, 2, 3 });
    const e1 = try t.getOrInsert(&.{});
    const e2 = try t.getOrInsert(&.{});
    try std.testing.expect(a.new and b.new and !c.new and e1.new and !e2.new);
    try std.testing.expectEqual(a.id, c.id);
    try std.testing.expect(a.id != b.id);
    try std.testing.expectEqual(e1.id, e2.id);
    try std.testing.expectEqual(@as(usize, 3), t.ids());
}

test "table reports when it is full" {
    var t = try SeqTable.init(std.testing.allocator, 2);
    defer t.deinit();
    _ = try t.getOrInsert(&.{1});
    _ = try t.getOrInsert(&.{2});
    _ = try t.getOrInsert(&.{3});
    try std.testing.expectError(error.TableFull, t.getOrInsert(&.{4}));
}
