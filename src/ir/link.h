// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#pragma once
#include "support/common.h"

namespace Ftl::IR {

enum class Linkage : u8 { Internal, WeakODR, WeakExplicit, StrongExternal, Runtime };
enum class SymKind : u8 { None, FuncPtr, WeakFuncPtr, CallableId, ClassId, SubClassId, ExcTypeId };

struct LinkInfo {
    String key;
    Linkage linkage = Linkage::Internal;
    bool dynamic_init = false;
    u32 tu = 0, ord = ~0u;
    u64 order() const { return (u64(tu) << 32) | ord; }
};

struct ClassView {
    String key;
    u32 offset, cid_offset;
    i32 selector;
    u32 region, vptr;
    struct Edge { u32 index; bool accessible; };
    Vec<Edge> bases;
};

struct CastRequest {
    String dispatcher, from, target;
};

struct SymIdDef {
    String key;
    i64 local;
    SymKind kind;
    Vec<ClassView> views;
    // Exception conversion facts. Signed adjustments use the catch ABI.
    String leaf, quals, layers;
    Vec<Pair<String, i64>> bases;
    u64 order = 0;
};

struct CatchMatch {
    i32 thrown, caught;
    i64 adjustment;
};

enum class InitPhase : u8 { Destructor, Statics, Initialize };
struct InitOrder {
    u32 priority, tu, seq;
    bool tls = false;
    InitPhase phase = InitPhase::Initialize;
    bool operator<(const InitOrder& b) const {
        if (phase != b.phase) return phase < b.phase;
        if (priority != b.priority) return priority < b.priority;
        return tu != b.tu ? tu < b.tu : seq < b.seq;
    }
};

}
