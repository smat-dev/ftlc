// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "ir/shard_ir.h"
#include <sys/mman.h>
#include <unistd.h>
#include "ir/cfg.h"
#include "ir/builder.h"
#include "support/hash.h"
#include "support/parallel.h"

namespace Ftl::IR {
namespace flat {

constexpr u32 magic = 0x334c5446, none = ~0u;
[[noreturn]] static void invalid() { fatal("internal: invalid flat IR"); }
static u32 count(usize n) {
    if (n >= none) invalid();
    return u32(n);
}
static usize sum(usize a, usize b) {
    if (a > usize(PTRDIFF_MAX) || b > usize(PTRDIFF_MAX) - a) invalid();
    return a + b;
}
static usize product(usize n, usize width) {
    if (n > usize(PTRDIFF_MAX) / width) invalid();
    return n * width;
}
static bool valid_kind(SymKind kind) { return kind <= SymKind::ExcTypeId; }
struct Writer {
    int fd;
    u8* data = nullptr;
    usize used = 0, capacity = 0;

    void reserve(usize n) {
        if (n <= capacity) return;
        usize next = max(n, max<usize>(65536, product(capacity, 2)));
        if (data) munmap(data, capacity);
        if (ftruncate(fd, next)) fatal("cannot grow shard: {}", std::strerror(errno));
        void* p = mmap(nullptr, next, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) fatal("cannot map shard: {}", std::strerror(errno));
        data = static_cast<u8*>(p);
        capacity = next;
    }
    void finish() {
        if (data) munmap(data, capacity);
        if (ftruncate(fd, used)) fatal("cannot size shard: {}", std::strerror(errno));
    }
    [[gnu::always_inline]] void raw(const void* p, usize n) {
        if (!n) return;
        if (n > capacity - used) [[unlikely]] reserve(sum(used, n));
        std::memcpy(data + used, p, n);
        used += n;
    }
    template<class T> [[gnu::always_inline]] void put(const T& v) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        raw(&v, sizeof v);
    }
    void size(usize n) { put(count(n)); }
    void str(StringView s) { size(s.size()), raw(s.data(), s.size()); }
    template<class V> void vec(const V& v) {
        size(v.size());
        raw(v.data(), product(v.size(), sizeof(v[0])));
    }
};
struct Reader {
    const u8* p;
    const u8* end;
    explicit Reader(Span<const u8> v) : Reader(v, 0, v.size()) {}
    Reader(Span<const u8> v, u64 off, u64 len) {
        if (v.size() > usize(PTRDIFF_MAX) || off > v.size() || len > v.size() - off) invalid();
        p = v.data() + off, end = p + len;
    }
    [[gnu::always_inline]] const u8* take(usize n) {
        if (n > usize(end - p)) invalid();
        const u8* at = p;
        p += n;
        return at;
    }
    template<class T> [[gnu::always_inline]] T get() {
        if constexpr (std::is_same_v<T, bool>) {
            u8 bit = *take(1);
            if (bit > 1) invalid();
            return bit != 0;
        }
        T v;
        std::memcpy(&v, take(sizeof v), sizeof v);
        return v;
    }
    u32 size() { return get<u32>(); }
    u32 bounded(u32 n, usize width) const {
        if (n > usize(end - p) / width) invalid();
        return n;
    }
    u32 entries(usize width) { return bounded(size(), width); }
    StringView view() {
        u32 n = size();
        return StringView(reinterpret_cast<const char*>(take(n)), n);
    }
    String str() { return String(view()); }
    template<class V> void vec(V& v) {
        u32 n = size();
        usize bytes = product(n, sizeof(v[0]));
        const u8* at = take(bytes);
        v.resize(n);
        if (n) std::memcpy(v.data(), at, bytes);
    }
    void finish() const { if (p != end) invalid(); }
};

// These are all the non-derived fields populated by lowering. Analysis caches,
// code generation state, and per-process pointers never enter the stream.
#define FTL_SIGNATURE(X) \
    X(ret_ty) X(ret_bool) X(ret_align) X(sret_size) X(reg_ret) X(align) \
    X(target_isa) X(low_isa) X(raises_isa) X(avx512_target) X(no_popcnt) X(decl_line) X(next_id) \
    X(is_runtime) X(c_runtime) X(fnptr_thunk) X(fnptr_unchecked) \
    X(may_rem) X(may_div) X(grows) X(vec_alloc) X(calls_vec_alloc) X(user_body) X(stack_vectors) \
    X(declared_inline) X(in_class) X(tmpl_inst) X(always_inline) X(byte_loop) X(o0_vector) \
    X(calls_setjmp) X(never_entered) X(weak_inline) X(exc_entry_clear) X(keeps_exc_flag) X(exc_always) \
    X(throws_direct) X(throw_barrier) X(dispatch_arg) X(dispatch_kind) X(dispatch_targets) \
    X(init_part) X(init_order) X(constant_p) X(naked_asm) X(has_call_hi) X(loops) X(wide_insts)
#define FTL_PARAMS(X) X(params) X(ret_pieces) X(arg_pieces) X(no_capture) X(restrict_params) X(deref_params)
#define FTL_GLOBAL(X) X(size) X(align) X(zero) X(tls) X(lazy_guard) X(readonly)

using Ordinals = UnorderedMap<const Function*, u32>;
struct FuncHeader {
    StringView key;
    u64 offset, length;
    ShardBody* f = nullptr;
    u64 order;
    u32 slot;
    i32 owner;
    u16 attrs;
    Linkage linkage;
    bool undefined;
};
struct GlobalHeader {
    StringView key;
    u64 offset, length, order;
    i32 owner;
    Linkage linkage;
    bool undefined;
    u8 init;
    bool discarded = false;
};
struct Input {
    const FlatShardView* shard;
    Vec<FuncHeader> funcs;
    Vec<GlobalHeader> globals;
    Vec<Function*> functions;
    Vec<i32> objects, strings;
    struct Arm {
        u32 dispatcher, helper, sym;
    };
    Vec<Arm> arms;
    Vec<Pair<i32, u32>> local_statics, finalizers;
    Vec<CatchMatch> matches;
    Vec<CastRequest> casts;
    Vec<StringView> missing;
    Vec<SymIdDef> defs;
    Vec<i64> values;
    UnorderedMap<i64, i64> ids;
    Vec<u32> roots;
    u32 main;
    i32 flag;

    i64 resolve(SymKind kind, i64 old) const {
        if (kind == SymKind::FuncPtr && old < 0) kind = SymKind::CallableId;
        auto it = ids.find(Program::symbol_code(kind, old));
        if (it == ids.end()) invalid();
        return it->second;
    }
};

// Most instructions have a zero immediate and at most two operands. Keep
// the common header fixed and put large operand counts after the immediate.
struct InstWord {
    u32 id;
    u16 flags;
    Op op;
    Ty ty, mem;
    u8 tbaa, align_log, operands;
};
static_assert(sizeof(InstWord) == 12);
#define FTL_INST_BITS(X) \
    X(mem_signed, 0) X(dead, 1) X(nsw, 2) X(inbounds, 3) X(unpredictable, 4) X(extent, 5) X(crossing, 6) \
    X(int_addr, 7) X(call_copy, 8) X(sym_const, 9) X(fresh, 10) X(lifetime, 11) X(boolean, 12)
constexpr u16 has_imm = 1 << 13;

static void write_body(Writer& b, const Function& f, const Ordinals& ord) {
    b.size(f.blocks.size());
    for (Block* block : f.blocks) {
        b.put(u8(block->cold | block->dispatch << 1 | block->hint_cold << 2
                 | block->vector_loop << 3 | block->in_handler << 4 | block->lane_rest << 5
                 | block->likely_case << 6));
        b.size(block->preds.size());
        for (Block* p : block->preds) b.put(p->id);
        b.size(block->succs.size());
        for (Block* s : block->succs) b.put(s->id);
        b.size(block->insts.size());
        for (Inst* i : block->insts) {
            InstWord w{u32(i->id), 0, i->op, i->ty, i->mem, i->tbaa, i->align_log, u8(min<usize>(255, i->ops.size()))};
#define PACK_BIT(field, shift) w.flags |= u16(i->field) << shift;
            FTL_INST_BITS(PACK_BIT)
#undef PACK_BIT
            i64 bits = 0;
            if (i->op != Op::Call) std::memcpy(&bits, &i->imm, sizeof bits);
            if (bits) w.flags |= has_imm;
            b.put(w);
            if (i->op == Op::Call) b.put(ord.at(i->callee));
            else if (bits) b.put(bits);
            if (w.operands == 255) b.size(i->ops.size());
            for (Inst* o : i->ops) b.put(o ? u32(o->id) : none);
        }
    }
}

// Collect edges while decoding, so reachability need not chase every
// instruction a second time. Only synthesized bodies need a fresh scan.
struct Edges {
    Vec<Function*> calls, callers;
    StringView missing;
    Vec<u32> objects;
    bool throws = false, checks = false;
    void record(Inst* i) {
        if (i->op == Op::Call) calls.push_back(i->callee);
        else if (i->op == Op::GlobalAddr || i->op == Op::VConst) objects.push_back(u32(i->imm));
    }
    void rebuild(Function& f) {
        f.keeps_exc_flag = false;
        f.exc_entry_clear = true;
        calls.clear(), objects.clear();
        for (Inst* i : insts_of(f)) record(i);
    }
};
struct LinkedFunction : ShardBody {
    u32 slot;
};
struct Graph {
    Vec<Edges> rows;
    Edges& operator[](Function* f) { return rows[static_cast<LinkedFunction*>(f)->slot]; }
};

// Zero leaves the count to the opcode-specific checks. Every encoded
// operand must still refer to an instruction in this function.
static constexpr u8 fixed_operands(Op op) {
    if ((op >= Op::Add && op <= Op::Rotl) || (op >= Op::Eq && op <= Op::FDiv) || (op >= Op::FEq && op <= Op::FGe)
        || op == Op::FMin || op == Op::FMax || op == Op::FCopySign || op == Op::Store || op == Op::MemCopy || op == Op::Ovf)
        return 2;
    if (op == Op::Select || op == Op::FFma) return 3;
    if (op == Op::Load || op == Op::Copy || op == Op::CondBr || op == Op::Switch || (op >= Op::Bswap && op <= Op::Not)
        || (op >= Op::SExt && op <= Op::Bitcast) || op == Op::FNeg || op == Op::FSqrt || op == Op::FRound || op == Op::FAbs)
        return 1;
    return 0;
}
#define OPERANDS(name) fixed_operands(Op::name),
static constexpr u8 operand_counts[] = {FTL_IR_OPS(OPERANDS)};
#undef OPERANDS

static void read_body(Reader& b, Input& in, Function& f, const Vec<StringView>& undefined, Edges& edges) {
    u32 blocks = b.entries(13);
    f.blocks.reserve(blocks);
    for (u32 k = 0; k < blocks; ++k) f.new_block();
    // IDs already form a dense, function-local space. Allocate it once so
    // forward references and ordinary operands have the same address calculation.
    if (f.next_id < 0) invalid();
    u32 limit = b.bounded(u32(f.next_id), sizeof(InstWord));
    Vec<u8> defined(limit);
#if defined(FTLC_ASAN_ARENA) || defined(FTL_CHECKED)
    Vec<Inst*> slots(limit, nullptr);
#else
    auto* slots = static_cast<Inst*>(arena().alloc(product(limit, sizeof(Inst)), alignof(Inst)));
#endif
    auto ref = [&](u32 id) -> Inst* {
        if (id >= limit) invalid();
        if (!defined[id]) defined[id] = 1;
#if defined(FTLC_ASAN_ARENA) || defined(FTL_CHECKED)
        if (!slots[id]) {
            slots[id] = arena().make<Inst>();
            slots[id]->id = i32(id);
        }
        return slots[id];
#else
        return slots + id;
#endif
    };
    for (Block* block : f.blocks) {
        u8 flags = b.get<u8>();
        block->cold = flags & 1, block->dispatch = flags & 2, block->hint_cold = flags & 4;
        block->vector_loop = flags & 8, block->in_handler = flags & 16;
        block->lane_rest = flags & 32, block->likely_case = flags & 64;
        for (u32 n = b.size(); n; --n) block->preds.push_back(f.blocks.at(b.size()));
        for (u32 n = b.size(); n; --n) block->succs.push_back(f.blocks.at(b.size()));
        u32 n = b.entries(sizeof(InstWord));
        block->insts.reserve(n);
        for (; n; --n) {
            InstWord w = b.get<InstWord>();
            if (w.id >= limit || exchange(defined[w.id], u8(2)) == 2 || w.op > Op::Unreachable
                || w.ty > Ty::V512 || w.mem > Ty::V512) invalid();
#if defined(FTLC_ASAN_ARENA) || defined(FTL_CHECKED)
            Inst* i = ref(w.id);
            if (i->block) invalid();
#else
            Inst* i = new (slots + w.id) Inst;
            i->id = i32(w.id);
#endif
            i->op = w.op, i->ty = w.ty, i->mem = w.mem, i->tbaa = w.tbaa, i->align_log = w.align_log;
#define UNPACK_BIT(field, shift) i->field = (w.flags >> shift) & 1;
            FTL_INST_BITS(UNPACK_BIT)
#undef UNPACK_BIT
            bool weak_call = false;
            if (i->op == Op::Call) {
                if (i->sym_const) invalid();
                u32 callee = b.size();
                i->callee = in.functions.at(callee);
                weak_call = in.funcs[callee].attrs & FnAttr::Weak;
            } else {
                i->imm = w.flags & has_imm ? b.get<i64>() : 0;
                if (i->sym_const) {
                    if (i->op != Op::Const || u64(i->imm) >= in.values.size()) invalid();
                    if (!in.missing[i->imm].empty()) edges.missing = in.missing[i->imm];
                    i->imm = in.values[i->imm];
                    i->sym_const = false;
                } else if (i->op == Op::GlobalAddr || i->op == Op::VConst) {
                    auto strength = in.globals.at(i->imm).linkage;
                    i->imm = in.objects.at(i->imm);
                    if (!undefined.at(i->imm).empty() && strength == Linkage::WeakExplicit)
                        i->op = Op::Const, i->imm = 0;
                } else if (i->op == Op::StrAddr) {
                    i->imm = in.strings.at(i->imm);
                    if (i->imm < 0) invalid();
                } else if (i->op == Op::Syscall && (asm_kind(i) == AsmOp::Blob || asm_kind(i) == AsmOp::NakedBlob)) {
                    i64 arg = asm_arg(i);
                    i32 mapped = in.strings.at(arg & ~asm_blob_dual);
                    if (mapped < 0) invalid();
                    i->imm = asm_imm(asm_kind(i), i64(mapped) | (arg & asm_blob_dual));
                }
            }
            u32 operands = w.operands == 255 ? b.entries(4) : w.operands;
            if (u8 required = operand_counts[u8(i->op)]; required && operands != required) invalid();
            for (u32 k = 0; k < operands; ++k) i->ops.push_back(ref(b.size()));
            if (i->op == Op::Switch) {
                if (u64(i->imm) >= f.switches.size() || block->succs.empty()) invalid();
                auto& sw = f.switches[i->imm];
                for (u32 j = sw.begin; j < sw.end; ++j)
                    if (f.switch_cases[j].succ >= block->succs.size()) invalid();
            }
            if (weak_call && i->callee->undefined && !i->callee->sret_size && !target_host_function(i->callee->name)) {
                i->ops.clear();
                i->callee = nullptr;
                if (i->ty == Ty::None) i->ty = Ty::I64;
                i->op = i->ty == Ty::F32 || i->ty == Ty::F64 ? Op::FConst : Op::Const;
                i->imm = 0;
            }
            edges.record(i);
            block->append(i);
        }
    }
    if (contains(defined, u8(1))) invalid();
    b.finish();
}
#undef FTL_INST_BITS

static void write_directory(Writer& d, Writer& b, const Module& m) {
    const auto& meta = *m.shard;
    Ordinals ord;
    ord.reserve(m.funcs.size());
    d.reserve(sum(sum(product(m.funcs.size(), 384), product(m.globals.size(), 128)), product(m.strings.size(), 32)));
    usize bytes = product(m.funcs.size(), 192);
    for (auto& g : m.globals)
        bytes = sum(bytes, sum(sum(g.data.size(), product(g.relocs.size(), 25)), sum(g.name.size(), 24)));
    for (Function* f : m.funcs) {
        ord.emplace(f, count(ord.size()));
        bytes = sum(bytes, product(f->next_id, 24));
    }
    b.reserve(bytes);
    d.put(magic), d.size(m.funcs.size()), d.size(m.globals.size());
    d.put(m.main ? ord.at(m.main) : none), d.put(i32(m.exc_flag));
    d.put(m.coroutines), d.put(m.gnu_vectors), d.put(m.lazy_guards);
    d.put(m.switch_hints);
    d.size(meta.roots.size());
    for (auto* f : meta.roots) d.put(ord.at(f));
    d.size(m.strings.size());
    for (usize i = 0; i < m.strings.size(); ++i) {
        d.put(bool(m.string_used[i]));
        if (m.string_used[i]) d.put(meta.string_order.at(i)), d.str(m.strings[i]);
    }
    d.size(meta.symbols.size());
    for (const auto& s : meta.symbols) {
        d.str(s.key), d.put(s.kind), d.put(s.local), d.put(s.order);
        if (s.kind == SymKind::ClassId) {
            d.size(s.views.size());
            for (auto& v : s.views) {
                d.str(v.key), d.put(v.offset), d.put(v.cid_offset), d.put(v.selector), d.put(v.region), d.put(v.vptr);
                d.size(v.bases.size());
                for (auto& edge : v.bases) d.put(edge.index), d.put(edge.accessible);
            }
        } else if (s.kind == SymKind::ExcTypeId) {
            d.str(s.leaf), d.str(s.quals), d.str(s.layers), d.size(s.bases.size());
            for (auto& [name, off] : s.bases) d.str(name), d.put(off);
        }
    }
    d.size(meta.casts.size());
    for (auto& x : meta.casts) d.str(x.dispatcher), d.str(x.from), d.str(x.target);
    d.size(meta.local_statics.size());
    for (auto [g, fn] : meta.local_statics) d.put(g), d.put(ord.at(fn));
    d.size(meta.finalizers.size());
    for (auto [g, fn] : meta.finalizers) d.put(g), d.put(ord.at(fn));
    d.vec(meta.matches);
    d.size(meta.arms.size());
    for (auto& a : meta.arms) d.put(ord.at(a.dispatcher)), d.put(ord.at(a.helper)), d.put(a.sym);
    for (usize i = 0; i < m.globals.size(); ++i) {
        const Global& g = m.globals[i];
        const auto& obj = meta.objects[i];
        u64 offset = b.used;
        b.str(g.name);
#define WRITE_GLOBAL(x) b.put(g.x);
        FTL_GLOBAL(WRITE_GLOBAL)
#undef WRITE_GLOBAL
        b.vec(g.data);
        b.size(g.relocs.size());
        for (const auto& r : g.relocs)
            b.put(r.offset), b.put(r.string_index), b.put(r.global_index), b.put(r.addend), b.put(r.sym_id), b.put(r.width);
        d.put(hash128(obj.key)), d.str(obj.key), d.put(obj.linkage), d.put(obj.undefined), d.put(obj.init);
        d.put(obj.order), d.put(obj.owner), d.put(offset), d.put(u64(b.used - offset));
    }
    for (const Function* p : m.funcs) {
        const auto& f = *static_cast<const ShardFunction*>(p);
        u64 offset = b.used;
        b.str(f.name);
#define WRITE_FIELD(x) b.put(f.x);
#define WRITE_PARAMS(x) b.vec(f.x);
        FTL_SIGNATURE(WRITE_FIELD)
        FTL_PARAMS(WRITE_PARAMS)
#undef WRITE_FIELD
#undef WRITE_PARAMS
        if (f.init_part) b.put(f.init_hook ? ord.at(f.init_hook) : none);
        b.size(f.switches.size());
        for (const auto& s : f.switches) b.put(s.begin), b.put(s.end), b.put(s.in_range);
        b.size(f.switch_cases.size());
        for (const auto& c : f.switch_cases) b.put(c.lo), b.put(c.hi), b.put(c.succ);
        b.size(f.fnptr_table.size());
        for (auto* fn : f.fnptr_table) b.put(ord.at(fn));
        if (!m.asm_fixes || !m.asm_fixes->contains(p)) b.size(0);
        else {
            auto& fixes = m.asm_fixes->at(p);
            b.size(fixes.size());
            for (auto& x : fixes)
                b.put(x.fn ? ord.at(x.fn) : none), b.put(x.addend), b.put(x.at), b.put(x.global), b.put(x.kind);
        }
        write_body(b, f, ord);
        d.put(hash128(f.link_key)), d.str(f.link_key), d.put(f.linkage), d.put(f.undefined), d.put(f.attrs);
        d.put(f.link_order), d.put(f.link_owner), d.put(offset), d.put(u64(b.used - offset));
    }
}

struct Key {
    Hash128 hash;
    StringView key;
    bool operator==(const Key&) const = default;
};
struct KeyHash {
    usize operator()(const Key& k) const { return k.hash.lo; }
};
struct Winner {
    Input* in;
    u32 index;
    u64 order(bool fn) const { return fn ? in->funcs[index].order : in->globals[index].order; }
    StringView key(bool fn) const { return fn ? in->funcs[index].key : in->globals[index].key; }
    ShardBody* function() const { return in->funcs[index].f; }
};
struct Directory {
    UnorderedMap<Key, u32, KeyHash> slots;
    Vec<Winner> winners;
    void reserve(usize n) {
        slots.reserve(n);
        winners.reserve(n);
    }
    void release_slots() { decltype(slots)().swap(slots); }
    void sort_slots(Vec<Input>& inputs, bool fn) {
        sort(winners, [&](Winner a, Winner b) {
            if (a.order(fn) != b.order(fn)) return a.order(fn) < b.order(fn);
            return a.key(fn) < b.key(fn);
        });
        Vec<u32> remap(winners.size());
        for (u32 i = 0; i < winners.size(); ++i) {
            auto [in, k] = winners[i];
            remap[fn ? in->funcs[k].slot : u32(in->objects[k])] = i;
        }
        for (auto& [key, slot] : slots) slot = remap[slot];
        for (auto& in : inputs) {
            if (fn) for (auto& h : in.funcs) h.slot = remap[h.slot];
            else for (auto& g : in.objects) g = i32(remap[g]);
        }
    }
    bool won(Input& in, i32 owner) const {
        if (owner < 0) return true;
        if (in.globals.at(owner).discarded) return false;
        auto w = winners.at(in.objects.at(owner));
        return w.in == &in && w.index == u32(owner);
    }
    void enter(Hash128 hash, StringView key, Input& in, u32 index, bool fn) {
        if (key.empty()) invalid();
        auto [it, first] = slots.try_emplace(Key{hash, key}, count(winners.size()));
        Winner w{&in, index};
        if (first) winners.push_back(w);
        else {
            auto rank = [](const auto& x) {
                return x.undefined ? 0 : x.linkage == Linkage::StrongExternal ? 3
                    : x.linkage == Linkage::WeakExplicit ? 2 : 1;
            };
            auto strength = [&](Winner x) { return fn ? rank(x.in->funcs[x.index]) : rank(x.in->globals[x.index]); };
            auto& old = winners[it->second];
            int a = strength(old), b = strength(w);
            if (a == 3 && b == 3) fatal("multiple definitions of '{}'", key);
            // Prefer materialized dynamic initialization over a constant
            // image or an unreferenced template member's empty storage.
            if (!fn && a == 1 && b == 1) {
                a = old.in->globals[old.index].init;
                b = in.globals[index].init;
            }
            if (b > a || (a == b && w.order(fn) < old.order(fn))) old = w;
        }
        if (fn) in.funcs[index].slot = it->second;
        else in.objects[index] = i32(it->second);
    }
};
struct Merge {
    Module m;
    ShardMeta meta;
    Directory functions, globals;
    Vec<StringView> undefined_objects;
    i32 sequence_slot = -1, tls_slot = -1;
    Function* run_after = nullptr;
    Graph graph;
    Vec<StringView> missing_objects;
    struct Literal {
        u64 order;
        StringView text;
        i32* slot;
    };
    Vec<Literal> literals;
    void scan(Input& in, const FlatShardView& shard) {
        in.shard = &shard;
        Reader d(shard.directory);
        if (d.size() != magic) invalid();
        u32 nfunc = d.size(), nglobal = d.size();
        in.main = d.size(), in.flag = d.get<i32>();
        m.coroutines |= d.get<bool>(), m.gnu_vectors |= d.get<bool>(), m.lazy_guards |= d.get<bool>();
        m.switch_hints |= d.get<bool>();
        d.vec(in.roots);
        in.strings.resize(d.entries(1), -1);
        for (auto& id : in.strings) {
            if (!d.get<bool>()) continue;
            u64 order = d.get<u64>();
            literals.push_back({order, d.view(), &id});
        }
        in.defs.resize(d.entries(21));
        for (auto& s : in.defs) {
            s.key = d.str(), s.kind = d.get<SymKind>(), s.local = d.get<i64>(), s.order = d.get<u64>();
            if (s.key.empty() || s.kind == SymKind::None || !valid_kind(s.kind)) invalid();
            if (s.kind == SymKind::ClassId) {
                s.views.resize(d.entries(28));
                for (auto& v : s.views) {
                    v.key = d.str(), v.offset = d.size(), v.cid_offset = d.size(), v.selector = d.get<i32>();
                    v.region = d.size(), v.vptr = d.size();
                    v.bases.resize(d.entries(5));
                    for (auto& edge : v.bases) {
                        edge.index = d.size(), edge.accessible = d.get<bool>();
                        if (edge.index >= s.views.size()) invalid();
                    }
                }
            } else if (s.kind == SymKind::ExcTypeId) {
                s.leaf = d.str(), s.quals = d.str(), s.layers = d.str();
                for (u32 n = d.entries(12); n; --n) {
                    String name = d.str();
                    s.bases.push_back({std::move(name), d.get<i64>()});
                }
            }
        }
        in.casts.resize(d.entries(12));
        for (auto& x : in.casts) x.dispatcher = d.str(), x.from = d.str(), x.target = d.str();
        in.local_statics.resize(d.entries(8));
        for (auto& x : in.local_statics) x.first = d.get<i32>(), x.second = d.size();
        in.finalizers.resize(d.entries(8));
        for (auto& x : in.finalizers) x.first = d.get<i32>(), x.second = d.size();
        d.vec(in.matches);
        in.arms.resize(d.entries(12));
        for (auto& a : in.arms) a.dispatcher = d.size(), a.helper = d.size(), a.sym = d.size();
        in.globals.resize(d.bounded(nglobal, 51));
        in.objects.resize(in.globals.size());
        for (u32 k = 0; k < in.globals.size(); ++k) {
            GlobalHeader& h = in.globals[k];
            Hash128 hash = d.get<Hash128>();
            h.key = d.view(), h.linkage = d.get<Linkage>(), h.undefined = d.get<bool>(), h.init = d.get<u8>();
            h.order = d.get<u64>(), h.owner = d.get<i32>();
            h.offset = d.get<u64>(), h.length = d.get<u64>();
            if (h.linkage > Linkage::Runtime || h.init > 2 || h.offset > shard.bodies.size()
                || h.length > shard.bodies.size() - h.offset) invalid();
            globals.enter(hash, h.key, in, k, false);
        }
        in.funcs.resize(d.bounded(nfunc, 52));
        for (u32 k = 0; k < in.funcs.size(); ++k) {
            FuncHeader& h = in.funcs[k];
            Hash128 hash = d.get<Hash128>();
            h.key = d.view(), h.linkage = d.get<Linkage>(), h.undefined = d.get<bool>(), h.attrs = d.get<u16>();
            h.order = d.get<u64>(), h.owner = d.get<i32>();
            h.offset = d.get<u64>(), h.length = d.get<u64>();
            if (h.linkage > Linkage::Runtime || h.offset > shard.bodies.size()
                || h.length > shard.bodies.size() - h.offset) invalid();
            functions.enter(hash, h.key, in, k, true);
        }
        d.finish();
    }
    Function* lookup(Hash128 hash, StringView key) const {
        auto it = functions.slots.find({hash, key});
        return it == functions.slots.end() ? nullptr : functions.winners[it->second].function();
    }
    void resolve(Vec<Input>& inputs) {
        if (none_of(inputs, [](const Input& in) { return in.main != none; })) fatal("undefined reference to 'main'");
        // Select storage from the same definition as its enclosing function
        // before resolving guards and their destruction helpers.
        for (auto& in : inputs)
            for (auto [g, fn] : in.local_statics) {
                auto winner = functions.winners.at(in.funcs.at(fn).slot);
                if (winner.in == &in && winner.index == fn)
                    globals.winners.at(in.objects.at(g)) = {&in, u32(g)};
                else in.globals.at(g).discarded = true;
            }
        // A guard belongs to its object's definition, even when an earlier
        // worker emitted storage without instantiating the initializer.
        for (auto& in : inputs)
            for (u32 k = 0; k < in.globals.size(); ++k)
                if (i32 owner = in.globals[k].owner; owner >= 0 && globals.won(in, owner))
                    globals.winners[in.objects[k]] = {&in, k};
        functions.sort_slots(inputs, true);
        globals.sort_slots(inputs, false);
        auto object_slot = [&](StringView name) {
            auto it = globals.slots.find({hash128(name), name});
            return it == globals.slots.end() ? -1 : i32(it->second);
        };
        sequence_slot = object_slot("__ftl_static_seq");
        tls_slot = object_slot("__ftl_tls_inited");
        globals.release_slots();
        sort(literals, [](const Literal& a, const Literal& b) {
            return a.order != b.order ? a.order < b.order : a.text < b.text;
        });
        UnorderedMap<StringView, i32> strings;
        for (auto& l : literals) {
            auto [it, first] = strings.try_emplace(l.text, i32(m.strings.size()));
            if (first) m.strings.emplace_back(l.text), m.string_used.push_back(true);
            *l.slot = it->second;
        }
        usize n = functions.winners.size();
        graph.rows.resize(n);
        parallel_runs(n, 128, n * sizeof(Function), [&](usize, usize begin, usize end) {
            for (usize j = begin; j < end; ++j) {
                auto [in, k] = functions.winners[j];
                auto& h = in->funcs[k];
                auto* f = arena().make<LinkedFunction>();
                f->slot = h.slot, f->undefined = h.undefined, f->attrs = h.attrs;
                h.f = f;
            }
        });
        UnorderedMap<StringView, i64> ids[u8(SymKind::ExcTypeId) + 1];
        Vec<Winner> symbols;
        for (auto& in : inputs) {
            in.functions.reserve(in.funcs.size());
            for (auto& h : in.funcs) in.functions.push_back(functions.winners[h.slot].function());
            if (in.main != none) m.main = in.functions.at(in.main);
            if (in.flag >= 0) m.exc_flag = in.objects.at(in.flag);
            for (u32 i : in.roots) meta.roots.push_back(in.functions.at(i));
            in.missing.resize(in.defs.size()), in.values.resize(in.defs.size());
            for (u32 i = 0; i < in.defs.size(); ++i) symbols.push_back({&in, i});
        }
        run_after = lookup(hash128("__ftl_run_atexit_after"), "__ftl_run_atexit_after");
        sort(symbols, [](Winner a, Winner b) {
            auto& x = a.in->defs[a.index];
            auto& y = b.in->defs[b.index];
            return x.order != y.order ? x.order < y.order : x.key < y.key;
        });
        for (auto [input, k] : symbols) {
            auto& in = *input;
            auto& d = in.defs[k];
            SymKind kind = d.kind == SymKind::WeakFuncPtr ? SymKind::FuncPtr : d.kind;
            auto& map = ids[u8(kind)];
            i64 value = i64(map.size()) + 1;
            if (kind == SymKind::FuncPtr) value += 15;
            if (kind == SymKind::SubClassId) value = -1 - value;
            if (kind == SymKind::CallableId) value = -2 * value - (d.local & 1);
            Function* f = kind == SymKind::FuncPtr ? lookup(hash128(d.key), d.key) : nullptr;
            in.missing[k] = d.kind == SymKind::FuncPtr && (!f || f->undefined) ? StringView(d.key) : StringView{};
            if (d.kind == SymKind::WeakFuncPtr && (!f || f->undefined)) value = 0;
            else value = map.try_emplace(d.key, value).first->second;
            in.values[k] = value;
            in.ids.emplace(Program::symbol_code(kind, d.local), value);
        }
        m.fn_ids = 15 + i64(ids[u8(SymKind::FuncPtr)].size());
        UnorderedSet<i32> guards;
        for (auto& in : inputs) {
            for (auto [guard, fn] : in.finalizers) {
                if (!globals.won(in, in.globals.at(guard).owner)) continue;
                i32 g = in.objects.at(guard);
                if (guards.insert(g).second) meta.finalizers.push_back({g, in.functions.at(fn)});
            }
            for (auto& a : in.arms) {
                i64 id = in.values.at(a.sym);
                if (id) arms[in.functions.at(a.dispatcher)].push_back({id, in.functions.at(a.helper)});
            }
            for (auto& x : in.matches)
                meta.matches.push_back({i32(in.resolve(SymKind::ExcTypeId, x.thrown)),
                                        i32(in.resolve(SymKind::ExcTypeId, x.caught)), x.adjustment});
        }
        sort(meta.finalizers, [](const auto& a, const auto& b) { return a.first < b.first; });
        conversions(inputs, ids[u8(SymKind::ExcTypeId)]);
        functions.release_slots();
        undefined_objects.resize(globals.winners.size());
        missing_objects.resize(globals.winners.size());
        m.globals.resize(globals.winners.size());
        parallel_runs(m.globals.size(), 128, m.globals.size() * sizeof(Global), [&](usize, usize begin, usize end) {
            for (usize j = begin; j < end; ++j) read_global(j);
        });
    }
    void read_global(usize j) {
        auto [in, k] = globals.winners[j];
        auto& h = in->globals[k];
        Global& g = m.globals[j];
        Reader b(in->shard->bodies, h.offset, h.length);
        if (h.undefined) undefined_objects[j] = h.key;
        g.name = b.str();
#define READ_GLOBAL(x) g.x = b.get<decltype(g.x)>();
        FTL_GLOBAL(READ_GLOBAL)
#undef READ_GLOBAL
        b.vec(g.data);
        g.relocs.resize(b.entries(25));
        for (auto& r : g.relocs) {
            r.offset = b.size(), r.string_index = b.get<i32>(), r.global_index = b.get<i32>();
            r.addend = b.get<i64>(), r.sym_id = b.get<i32>(), r.width = b.get<u8>();
        }
        b.finish();
        erase_if(g.relocs, [&](Global::Reloc& r) {
            usize width = r.sym_id >= 0 ? r.width : target_ptr_size;
            if ((width != 4 && width != 8) || r.offset > g.data.size() || width > g.data.size() - r.offset) invalid();
            if (r.sym_id >= 0) {
                auto missing = in->missing.at(r.sym_id);
                if (!missing.empty()) missing_objects[j] = missing;
                i64 v = in->values.at(r.sym_id);
                std::memcpy(g.data.data() + r.offset, &v, r.width);
                return true;
            }
            if (r.string_index >= 0) {
                r.string_index = in->strings.at(r.string_index);
                if (r.string_index < 0) invalid();
            }
            if (r.global_index < 0) return false;
            bool weak = in->globals.at(r.global_index).linkage == Linkage::WeakExplicit;
            r.global_index = in->objects.at(r.global_index);
            auto [owner, index] = globals.winners.at(r.global_index);
            auto& target = owner->globals[index];
            if (!target.undefined || !weak) return false;
            std::memcpy(g.data.data() + r.offset, &r.addend, target_ptr_size);
            return true;
        });
    }
    struct Arm {
        i64 id;
        Function* target;
        const ClassView* from = nullptr;
        const ClassView* to = nullptr;
    };
    UnorderedMap<Function*, Vec<Arm>> arms;

    void conversions(Vec<Input>& inputs, const UnorderedMap<StringView, i64>& exception_ids) {
        UnorderedMap<StringView, Vec<const CastRequest*>> requests;
        UnorderedSet<StringView> dispatchers, exceptions, classes;
        UnorderedMap<Function*, UnorderedSet<i64>> supplied;
        UnorderedMap<StringView, Vec<const SymIdDef*>> catches;
        Vec<const SymIdDef*> types;
        for (auto& in : inputs) {
            for (auto& x : in.casts)
                if (dispatchers.insert(x.dispatcher).second) {
                    requests[x.from].push_back(&x);
                    // A frontend with the complete layout already emitted a
                    // helper. Synthesize offsets only for missing selectors.
                    if (auto it = arms.find(lookup(hash128(x.dispatcher), x.dispatcher)); it != arms.end())
                        for (auto& arm : it->second) supplied[it->first].insert(arm.id);
                }
            for (auto& d : in.defs)
                if (d.kind == SymKind::ExcTypeId && exceptions.insert(d.key).second) {
                    catches[d.leaf].push_back(&d);
                    types.push_back(&d);
                }
        }
        for (auto& in : inputs) {
            for (usize i = 0; i < in.defs.size(); ++i) {
                auto& d = in.defs[i];
                if (d.kind == SymKind::ExcTypeId && exceptions.erase(d.key)) {
                    auto match = [&](const SymIdDef& c, i64 adjust) {
                        if (d.leaf == "nullptr") {
                            if (c.quals.empty()) return;
                        } else {
                            bool to_void = c.leaf == "void" && c.layers == "P" && d.layers.starts_with("P");
                            if (!to_void && d.layers != c.layers) return;
                            if (d.quals.size() < c.quals.size()) return;
                            bool above_const = true;
                            for (usize j = 0; j < c.quals.size(); ++j) {
                                u8 a = d.quals[j], b = c.quals[j];
                                if ((a & ~b) || (a != b && !above_const)) return;
                                above_const &= bool(b & Type::cv_const);
                            }
                        }
                        meta.matches.push_back({i32(in.values[i]), i32(exception_ids.at(c.key)), adjust});
                    };
                    if (d.leaf == "nullptr") {
                        for (auto* c : types) match(*c, 1);
                    } else {
                        for (auto* c : catches.at(d.leaf)) match(*c, 1);
                        for (auto& [key, adjust] : d.bases)
                            if (auto it = catches.find(key); it != catches.end())
                                for (auto* c : it->second) match(*c, adjust);
                    }
                }
                if (d.views.empty() || requests.empty() || !classes.insert(d.key).second) continue;
                auto& views = d.views;
                auto contains_view = [&](u32 root, u32 wanted, bool accessible) {
                    Vec<u32> work{root};
                    Vec<u8> visited(views.size());
                    while (!work.empty()) {
                        u32 k = take_back(work);
                        if (k == wanted) return true;
                        if (exchange(visited[k], u8(1))) continue;
                        for (auto edge : views[k].bases)
                            if (!accessible || edge.accessible) work.push_back(edge.index);
                    }
                    return false;
                };
                for (u32 src = 0; src < views.size(); ++src) {
                    auto& from = views[src];
                    auto it = requests.find(from.key);
                    if (!from.selector || it == requests.end()) continue;
                    for (auto* req : it->second) {
                        u32 count = 0, down = 0, target = 0, enclosing = 0;
                        for (u32 j = 0; j < views.size(); ++j) {
                            if (views[j].key != req->target) continue;
                            ++count, target = j;
                            if (contains_view(j, src, false)) ++down, enclosing = j;
                        }
                        if (down == 1 && contains_view(enclosing, src, true)) target = enclosing;
                        else if (count != 1 || !contains_view(0, src, true) || !contains_view(0, target, true)) continue;
                        Function* f = lookup(hash128(req->dispatcher), req->dispatcher);
                        if (!f) continue;
                        i64 id = in.resolve(SymKind::ClassId, from.selector);
                        if (!supplied[f].contains(id)) arms[f].push_back({id, nullptr, &from, &views[target]});
                    }
                }
            }
        }
    }

    // Same adjustment as frontend rebase(), using the complete object's
    // virtual-base pointer when the two subobjects occupy different regions.
    static Inst* cast_offset(IRBuilder& b, Inst* p, const ClassView& from, const ClassView& to) {
        if (from.region == to.region) return b.constant(Ty::I64, i64(to.offset) - from.offset);
        Inst* obj;
        if (from.region == none) obj = b.offset(p, -i64(from.offset));
        else {
            Inst* cid = b.offset(p, from.cid_offset);
            Inst* delta = b.load(Ty::I64, Ty::I32, b.offset(cid, 4), true);
            obj = b.make(Op::Sub, Ty::I64, {cid, delta});
        }
        Inst* dest = to.region == none ? b.offset(obj, to.offset)
            : b.offset(b.load(ptr_ty, ptr_mem_ty, b.offset(obj, to.vptr)), to.offset - to.region);
        return b.make(Op::Sub, Ty::I64, {dest, p});
    }
    static void append_case(Function& f, Inst* jump, u64 id, Block* target, UnorderedMap<Block*, u32>* shared = nullptr) {
        auto& table = f.switches[jump->imm];
        Block* parent = jump->block;
        u32 index = count(parent->succs.size());
        if (shared) index = shared->try_emplace(target, index).first->second;
        if (index == parent->succs.size()) {
            parent->succs.push_back(target);
            target->preds.push_back(parent);
        }
        f.switch_cases.push_back({id, id, index});
        table.end = count(f.switch_cases.size());
    }

    // Leave any secondary fallback switches intact. The primary switch is
    // rebuilt from all contributing shards in canonical ID order.
    void assemble(Function& f, Vec<Arm>& rows) {
        Vec<Inst*> args(f.params.size());
        Inst* jump = nullptr;
        for (Inst* i : insts_of(f)) {
            if (i->op == Op::Arg) args.at(i->imm) = i;
            if (i->op == Op::Switch && i->imm == 0) jump = i;
        }
        if (!jump) invalid();
        auto& table = f.switches.front();
        table.begin = table.end = count(f.switch_cases.size());
        auto key = [&](i64 id) { return jump->ops[0]->ty == Ty::I32 ? u64(u32(id)) : u64(id); };
        std::stable_sort(rows.begin(), rows.end(), [&](auto a, auto b) { return key(a.id) < key(b.id); });
        const Arm* last = nullptr;
        for (const auto& row : rows) {
            auto [id, target, from, to] = row;
            if (last && key(last->id) == key(id)) {
                if (target != last->target || from != last->from || to != last->to)
                    fatal("conflicting dispatcher targets for '{}' at {}", f.name, id);
                continue;
            }
            last = &row;
            Block* block = f.new_block();
            append_case(f, jump, key(id), block);
            IRBuilder b(f, block);
            if (!target) {
                b.make(Op::Ret, Ty::None, {cast_offset(b, args.at(1), *from, *to)});
                continue;
            }
            Inst* call = b.make(Op::Call, f.ret_ty);
            call->callee = target;
            set_operands(call, args.begin(), args.end());
            if (f.ret_ty == Ty::None) b.make(Op::Ret, Ty::None);
            else b.make(Op::Ret, Ty::None, {call});
        }
        if (f.dispatch_arg >= 0) f.dispatch_targets = u16(min<u32>(65535, table.end - table.begin));
    }

    static Inst* start_switch(Function& f, Block* block, Inst* key, Block* fallback) {
        Inst* jump = IRBuilder(f, block).make(Op::Switch, Ty::None, {key});
        jump->imm = i64(f.switches.size());
        u32 begin = count(f.switch_cases.size());
        f.switches.push_back({begin, begin});
        block->succs.push_back(fallback);
        fallback->preds.push_back(block);
        return jump;
    }

    void exception_isa(Function& f) {
        release_body(f);
        f.next_id = 0;
        Block* entry = f.new_block();
        IRBuilder b(f, entry);
        Inst* thrown = b.make(Op::Arg, Ty::I32);
        Inst* caught = b.make(Op::Arg, Ty::I32);
        caught->imm = 1;
        UnorderedMap<i64, Block*> returns;
        auto result = [&](i64 offset) {
            auto& dest = returns[offset];
            if (!dest) {
                dest = f.new_block();
                IRBuilder r(f, dest);
                r.make(Op::Ret, Ty::None, {r.constant(Ty::I64, offset)});
            }
            return dest;
        };
        Block* miss = result(0);
        Inst* outer = start_switch(f, entry, thrown, miss);
        sort(meta.matches, [](const CatchMatch& a, const CatchMatch& b) {
            return a.thrown != b.thrown ? a.thrown < b.thrown : a.caught < b.caught;
        });
        Vec<Pair<u32, Block*>> groups;
        i32 prev = 0;
        for (u32 k = 0; k < meta.matches.size(); ++k) {
            auto& x = meta.matches[k];
            if (x.thrown == prev) continue;
            prev = x.thrown;
            Block* next = f.new_block();
            append_case(f, outer, x.thrown, next);
            groups.push_back({k, next});
        }
        for (auto [k, block] : groups) {
            Inst* test = start_switch(f, block, caught, miss);
            UnorderedMap<Block*, u32> shared;
            i32 id = meta.matches[k].thrown, last = 0;
            for (; k < meta.matches.size() && meta.matches[k].thrown == id; ++k) {
                auto& x = meta.matches[k];
                if (x.caught != last) append_case(f, test, x.caught, result(x.adjustment), &shared);
                last = x.caught;
            }
        }
    }

    void finalizer(Function& f, bool worker) {
        release_body(f);
        f.next_id = 0;
        Block* entry = f.new_block();
        Block* done = f.new_block();
        IRBuilder(f, done).make(Op::Ret, Ty::None);
        IRBuilder start(f, entry);
        auto address = [&](i64 id) {
            Inst* g = start.make(Op::GlobalAddr, Ty::I64);
            g->imm = id;
            return g;
        };
        Inst* zero = start.constant(Ty::I64, 0);
        Vec<Pair<Inst*, Function*>> local, shared;
        for (auto [id, helper] : meta.finalizers) {
            if (worker && !m.globals[id].tls) continue;
            (m.globals[id].tls ? local : shared).push_back({address(id), helper});
        }
        Block* statics = worker ? done : f.new_block();
        Inst* sequence = nullptr;
        if (!worker) {
            if (sequence_slot < 0) invalid();
            sequence = address(sequence_slot);
        }
        if (!local.empty()) {
            Block* loop = f.new_block();
            start.branch(nullptr, loop);
            IRBuilder b(f, loop);
            Inst* best = zero;
            Inst* which = b.constant(Ty::I32, 0);
            for (u32 k = 0; k < local.size(); ++k) {
                Inst* seq = b.load(Ty::I64, Ty::I64, local[k].first);
                Inst* newer = b.cmp(Op::Sgt, seq, best);
                best = b.select(newer, seq, best);
                which = b.select(newer, b.constant(Ty::I32, k + 1), which);
            }
            Inst* jump = start_switch(f, loop, which, statics);
            for (u32 k = 0; k < local.size(); ++k) {
                Block* destroy = f.new_block();
                append_case(f, jump, k + 1, destroy);
                IRBuilder d(f, destroy);
                d.store(Ty::I64, local[k].first, worker ? zero : d.constant(Ty::I64, -1));
                d.make(Op::Call, Ty::None)->callee = local[k].second;
                d.branch(nullptr, loop);
            }
        } else start.branch(nullptr, statics);
        if (worker) return;
        Function* after = run_after;
        if (!after) invalid();
        IRBuilder s(f, statics);
        Inst* top = s.load(Ty::I64, Ty::I64, sequence);
        Inst* changed = s.make(Op::Call, Ty::I32, {top});
        changed->callee = after;
        Block* check = f.new_block();
        s.branch(changed, statics, check);
        IRBuilder c(f, check);
        Block* next = f.new_block();
        c.branch(c.cmp(Op::Sgt, top, zero), next, done);
        IRBuilder(f, next).store(Ty::I64, sequence, IRBuilder(f, next).offset(top, -1));
        for (auto [guard, helper] : shared) {
            IRBuilder test(f, next);
            Block* destroy = f.new_block();
            next = f.new_block();
            test.branch(test.cmp(Op::Eq, test.load(Ty::I64, Ty::I64, guard), top), destroy, next);
            IRBuilder d(f, destroy);
            d.make(Op::Call, Ty::None)->callee = helper;
            d.store(Ty::I64, guard, d.constant(Ty::I64, INT64_MAX));
            d.branch(nullptr, statics);
        }
        IRBuilder(f, next).branch(nullptr, statics);
    }

    void dispatch(Input& in, ShardBody& f, const Vec<u32>& targets) {
        if (!targets.empty()) {
            Function* fallback = in.functions.at(targets[0]);
            UnorderedMap<i64, Function*> sparse;
            usize top = 0;
            for (u32 i = 1; i < targets.size(); ++i) {
                if (targets[i] == targets[0]) continue;
                i64 id = in.resolve(SymKind::FuncPtr, i);
                if (!id) continue;
                top = max(top, usize(id));
                sparse[id] = in.functions.at(targets[i]);
            }
            // Apply the frontend density rule to merged IDs, before allocating.
            auto it = arms.find(&f);
            if (top <= sparse.size() * 32 + 256 && (it == arms.end()
                || none_of(it->second, [&](auto& row) { return !sparse.contains(row.id); }))) {
                f.fnptr_table.assign(top + 1, fallback);
                for (auto [id, target] : sparse) f.fnptr_table[id] = target;
            } else f.fnptr_unchecked = false;
        }
        if (f.dispatch_kind == SymKind::None) return;
        for (auto& s : f.switches) {
            auto first = f.switch_cases.begin() + s.begin, last = f.switch_cases.begin() + s.end;
            for (auto it = first; it != last; ++it) {
                i64 old = f.dispatch_kind == SymKind::ClassId ? i32(it->lo) : i64(it->lo);
                i64 id = in.resolve(f.dispatch_kind, old);
                it->hi = it->lo = f.dispatch_kind == SymKind::ClassId ? u32(id) : u64(id);
            }
            std::sort(first, last, [](const SwitchCase& a, const SwitchCase& b) { return a.lo < b.lo; });
        }
    }
    void materialize() {
        auto& jobs = functions.winners;
        u64 work = 0;
        Vec<Vec<AsmFix>> fixes(jobs.size());
        m.funcs.reserve(jobs.size());
        Vec<u32> order = largest_first(jobs.size(), [&](usize j) {
            auto [in, k] = jobs[j];
            return in->funcs[k].length;
        }, work);
        auto decode = [&](u32 k) {
            auto [in, index] = jobs[k];
            auto& h = in->funcs[index];
            ShardBody& f = *h.f;
            Reader b(in->shard->bodies, h.offset, h.length);
            f.name = b.str();
#define READ_FIELD(x) f.x = b.get<decltype(f.x)>();
#define READ_PARAMS(x) b.vec(f.x);
            FTL_SIGNATURE(READ_FIELD)
            FTL_PARAMS(READ_PARAMS)
#undef READ_FIELD
#undef READ_PARAMS
            if (f.init_part) {
                u32 hook = b.size();
                if (!globals.won(*in, h.owner) || (hook != none && !in->funcs.at(hook).f)) f.init_part = false;
            }
            for (Ty ty : f.params)
                if (ty == Ty::None || ty > Ty::V512) fatal("internal: invalid parameter type in {}", f.name);
            if (!valid_kind(f.dispatch_kind) || f.ret_ty > Ty::V512) invalid();
            f.switches.resize(b.entries(9));
            for (auto& s : f.switches) s.begin = b.size(), s.end = b.size(), s.in_range = b.get<bool>();
            f.switch_cases.resize(b.entries(20));
            for (auto& s : f.switches) if (s.begin > s.end || s.end > f.switch_cases.size()) invalid();
            for (auto& c : f.switch_cases) c.lo = b.get<u64>(), c.hi = b.get<u64>(), c.succ = b.size();
            for (auto& c : f.switch_cases) if (c.lo > c.hi) invalid();
            Vec<u32> targets;
            b.vec(targets);
            fixes[k].resize(b.entries(21));
            for (auto& x : fixes[k]) {
                u32 fn = b.size();
                if (fn != none) x.fn = in->functions.at(fn);
                x.addend = b.get<i64>(), x.at = b.size();
                x.global = b.get<i32>(), x.kind = b.get<char>();
                if (x.global >= 0) x.global = in->objects.at(x.global);
            }
            read_body(b, *in, f, undefined_objects, graph.rows[k]);
            if (!h.undefined) dispatch(*in, f, targets);
        };
        // Weak calls inspect the declaration's return ABI and host name.
        erase_if(order, [&](u32 k) {
            if (!jobs[k].function()->undefined) return false;
            decode(k);
            return true;
        });
        parallel_for(order, work * 3, decode);
        for (usize k = 0; k < jobs.size(); ++k) {
            Function* f = jobs[k].function();
            if (f->undefined) continue;
            m.funcs.push_back(f);
            if (fixes[k].empty()) continue;
            if (!m.asm_fixes) m.asm_fixes = std::make_unique<decltype(m.asm_fixes)::element_type>();
            (*m.asm_fixes)[f] = std::move(fixes[k]);
        }
        functions = {};
        globals = {};
        for (auto* f : m.funcs) {
            if (auto it = arms.find(f); it != arms.end()) assemble(*f, it->second);
            else if (f->name == "__ftl_exc_isa") exception_isa(*f);
            else if (f->name == "main.statics") finalizer(*f, false);
            else if (f->name == "__ftl_tls_fini") finalizer(*f, true);
            else continue;
            graph[f].rebuild(*f);
        }
    }
};
#undef FTL_SIGNATURE
#undef FTL_PARAMS
#undef FTL_GLOBAL

static void finish(Merge& merge, Vec<UndefinedUse>& undefined) {
    Module& m = merge.m;
    Graph& graph = merge.graph;
    Vec<ShardBody*> parts, tls_parts;
    Function* global = nullptr;
    Function* lazy = nullptr;
    for (auto* fn : m.funcs) {
        auto* f = static_cast<ShardBody*>(fn);
        if (f->init_part) (f->init_order.tls ? tls_parts : parts).push_back(f);
        if (f->name == "__ftl_global_init") global = f;
        if (f->name == "__ftl_tls_lazy") lazy = f;
    }
    auto rebuild = [&](Function* init, Vec<ShardBody*>& parts) {
        if (!init) return;
        std::stable_sort(parts.begin(), parts.end(), [](auto* a, auto* b) { return a->init_order < b->init_order; });
        release_body(*init);
        init->next_id = 0;
        Block* b = init->new_block();
        if (init == lazy) {
            if (merge.tls_slot < 0) invalid();
            IRBuilder ir(*init, b);
            Inst* addr = ir.make(Op::GlobalAddr, ptr_ty);
            addr->imm = merge.tls_slot;
            ir.store(Ty::I32, addr, ir.constant(Ty::I32, 1));
        }
        for (auto* part : parts) {
            Inst* call = init->new_inst(Op::Call, Ty::None);
            call->callee = part;
            b->append(call);
        }
        b->append(init->new_inst(Op::Ret, Ty::None));
        graph[init].rebuild(*init);
    };
    rebuild(global, parts);
    rebuild(lazy, tls_parts);
    Vec<Function*> work;
    auto visit = [&](Function* f) {
        if (f && !f->reachable) f->reachable = true, work.push_back(f);
    };
    visit(m.main);
    for (auto* f : merge.meta.roots) visit(f);
    Vec<Function*> seeds;
    Vec<u8> seen(m.globals.size());
    Vec<u32> objects;
    auto object = [&](u32 g) {
        if (!seen.at(g)) seen[g] = 1, objects.push_back(g);
    };
    while (!work.empty()) {
        Function* f = take_back(work);
        if (!graph[f].missing.empty()) fatal("undefined reference to '{}'", graph[f].missing);
        if (f->undefined && !target_host_function(f->name)) undefined.push_back({nullptr, nullptr, f});
        if (static_cast<ShardBody*>(f)->throws_direct || (f->undefined && !f->keeps_exc_flag)) seeds.push_back(f);
        for (auto* g : f->fnptr_table) visit(g);
        auto call = [&](Function* g) {
            visit(g);
            if (m.exc_flag >= 0 && (g->exc_entry_clear || !g->keeps_exc_flag)) graph[g].callers.push_back(f);
        };
        if (m.asm_fixes && m.asm_fixes->contains(f))
            for (auto& x : m.asm_fixes->at(f)) {
                if (x.fn) call(x.fn);
                if (x.global >= 0) object(x.global);
            }
        for (auto* g : graph[f].calls) call(g);
        for (u32 g : graph[f].objects) object(g);
    }
    while (!objects.empty()) {
        u32 id = take_back(objects);
        if (!merge.missing_objects[id].empty()) fatal("undefined reference to '{}'", merge.missing_objects[id]);
        auto& g = m.globals[id];
        if (!merge.undefined_objects[id].empty()) fatal("undefined reference to '{}'", merge.undefined_objects[id]);
        for (auto& r : g.relocs) if (r.global_index >= 0) object(r.global_index);
    }
    erase_if(m.funcs, [](Function* f) {
        if (!f->reachable) { release_body(*f); return true; }
        f->reachable = false;
        return false;
    });
    if (m.exc_flag < 0) return;
    // A noexcept boundary can still contain checks. Preserve sema's catch
    // barriers while removing paths that ended at a resolved declaration.
    auto spread = [&](bool outward) {
        work = seeds;
        while (!work.empty()) {
            Function* f = take_back(work);
            Edges& row = graph[f];
            if (exchange(outward ? row.throws : row.checks, true)) continue;
            for (auto* c : row.callers)
                if (!outward || (!static_cast<ShardBody*>(c)->throw_barrier && !c->keeps_exc_flag)) work.push_back(c);
        }
    };
    spread(true), spread(false);
    for (auto* f : m.funcs) {
        f->exc_entry_clear = graph[f].checks;
        f->keeps_exc_flag = !graph[f].throws;
        if (f->keeps_exc_flag) f->exc_always = false;
    }
}

}

void serialize_shard_ir(const Module& m, int directory, int bodies) {
    flat::Writer d{directory}, b{bodies};
    flat::write_directory(d, b, m);
    d.finish(), b.finish();
}

Module merge_shard_irs(Span<const FlatShardView> shards, Vec<UndefinedUse>& undefined, u64* directory_ns) {
    u64 begin = directory_ns ? loop_clock() : 0;
    flat::Merge merge;
    usize funcs = 0, globals = 0;
    for (auto& shard : shards) {
        flat::Reader d(shard.directory);
        if (d.size() != flat::magic) flat::invalid();
        funcs = flat::sum(funcs, d.entries(52));
        globals = flat::sum(globals, d.entries(51));
    }
    merge.functions.reserve(funcs), merge.globals.reserve(globals);
    Vec<flat::Input> inputs(shards.size());
    for (usize i = 0; i < shards.size(); ++i) merge.scan(inputs[i], shards[i]);
    if (directory_ns) *directory_ns = loop_clock() - begin;
    merge.resolve(inputs);
    merge.materialize();
    flat::finish(merge, undefined);
    return std::move(merge.m);
}

}
