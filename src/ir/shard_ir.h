// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#pragma once
#include "ir/lower.h"

namespace Ftl::IR {

// Native, same-build interchange between workers. Both sections are relocatable.
struct FlatShardView {
    Span<const u8> directory, bodies;
};
// The final file lengths publish the two section sizes to the waiting parent.
void serialize_shard_ir(const Module& m, int directory, int bodies);
Module merge_shard_irs(Span<const FlatShardView> shards, Vec<UndefinedUse>& undefined, u64* directory_ns = nullptr);

}
