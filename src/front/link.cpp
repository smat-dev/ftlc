// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "front/parser_impl.h"

namespace Ftl {
namespace {

using IR::Linkage;
using IR::SymKind;

bool Parser::internal_ns(u32 ns) const {
    for (; ns; ns = nss_[ns].parent)
        if (!nss_[ns].sym || interner().name(nss_[ns].sym).starts_with("(tu")) return true;
    return false;
}

static String local_prefix(const IR::LinkInfo& s) {
    return "tu" + std::to_string(s.tu) + "#" + std::to_string(s.ord) + "#";
}

void Parser::stamp_unit() {
    u32 tu = global_tu(tu_count_);
    auto stamp = [&](IR::LinkInfo*& info, usize ord) {
        if (!info) info = arena().make<IR::LinkInfo>();
        if (info->ord != ~0u) return;
        info->tu = tu;
        info->ord = u32(ord);
    };
    while (shard_funcs_ < prog_.funcs.size())
        if (Func* f = prog_.funcs[shard_funcs_++]) stamp(f->rare.own().symbol, function_ord_++);
    while (shard_globals_ < prog_.globals.size())
        if (Var* g = prog_.globals[shard_globals_++]) stamp(g->rare.own().symbol, global_ord_++);
    auto record = [&](SymKind kind, usize n) {
        auto& order = symbol_order_[u8(kind)];
        u32 ord = !order.empty() && u32(order.back() >> 32) == tu ? u32(order.back()) + 1 : 0;
        while (order.size() < n) order.push_back((u64(tu) << 32) | ord++);
    };
    record(SymKind::FuncPtr, func_by_id_.size());
    record(SymKind::CallableId, callables_.size());
    record(SymKind::ClassId, poly_classes_.size());
    record(SymKind::SubClassId, sub_ids_.size());
    record(SymKind::ExcTypeId, exc_types_.size());
    if (tls_lazy_)
        for (auto& l = tls_lazy_->body->list(); shard_tls_ < l.size(); ++shard_tls_)
            init_units_.try_emplace(l[shard_tls_], tu);
    if (global_init_)
        for (auto& l = global_init_->body->list(); shard_inits_ < l.size(); ++shard_inits_)
            init_units_.try_emplace(l[shard_inits_], tu);
}

Parser::InitOwner::~InitOwner() {
    if (!owner) return;
    Func* init = owner->tls ? parser->tls_lazy_ : parser->global_init_;
    if (!init) return;
    auto& list = init->body->clist();
    for (usize i = start; i < list.size(); ++i) parser->init_owners_.try_emplace(list[i], owner);
}

// Build only after parsing and linkage classification. Each edge contributes
// one fixed-size child key, even for repeated arguments in nested templates.
const String& Parser::canonical_type(Type* t) {
    static const String missing = "?";
    if (!t) return missing;
    auto [slot, fresh] = canonical_type_memo_.try_emplace(t, nullptr);
    if (!fresh) {
        if (!slot->second) fatal("cyclic type in shard linkage");
        return *slot->second;
    }
    auto& result = slot->second;
    auto local_scope = [&](Func* f) {
        while (f->link) f = f->link;
        if (auto* sym = f->rare.get().symbol; sym && sym->linkage == Linkage::Internal) return local_prefix(*sym);
        // The deduced result can itself be this local type.
        return hash128(function_signature(f, true)).hex();
    };
    String node;
    if (t->cv) {
        node = "Q" + std::to_string(t->cv) + canonical_type(t->unq);
    } else if (t->mem_of && !t->nullp) {
        node = "M" + std::to_string(u8(t->kind)) + ":" + std::to_string(t->pcv) + ":" + std::to_string(t->mref)
            + canonical_type(t->mem_of) + canonical_type(t->base);
    } else if (t->is_ptr() && !t->nullp) {
        node = "P" + canonical_type(Types::pointee(t));
    } else if (t->kind == TypeKind::Ref) {
        if (t->copy_in) {
            result = &canonical_type(Types::unqual(t->base));
            return *result;
        }
        node = (t->rref ? "O" : "R") + std::to_string(t->pcv | t->base->cv) + canonical_type(Types::unqual(t->base));
    } else if (t->kind == TypeKind::Array) {
        node = "A" + std::to_string(t->count) + ":" + canonical_type(t->base);
    } else if (t->kind == TypeKind::Func) {
        node = "F" + std::to_string(t->nx | t->variadic << 1 | t->fn_const << 2 | t->fn_vol << 3 | t->mref << 4);
        node += canonical_type(t->base);
        for (Type* p : t->params) node += canonical_type(Types::unqual(p));
    } else if (t->is_vector()) {
        node = "vector:" + canonical_type(t->base);
    } else if (t->is_struct() && t->sd) {
        StructDef* sd = t->sd;
        node = "S";
        Func* outer = sd->is_closure ? sd->closure_of : sd->local_fn;
        if (auto it = closure_vars_.find(sd); it != closure_vars_.end()) {
            auto& a = it->second;
            node += "initializer:";
            node += a.object && *a.object ? global_key(*a.object) : variable_key(a.var, a.ns);
            node += "#" + std::to_string(a.next) + ":";
        } else if (outer && outer != global_init_ && outer != tls_lazy_ && outer->ty) {
            node += local_scope(outer) + "#" + std::to_string(local_disc_[sd]) + ":";
        } else {
            ns_prefix_to(sd->ns, node);
            if (internal_ns(sd->ns) || sd->is_closure || sd->local_class) {
                u32 id = sd->is_closure ? local_disc_.at(sd) : sd->local_id;
                node += "#tu" + std::to_string(global_tu(sd->def_unit)) + "#" + std::to_string(id) + ":";
            }
        }
        if (sd->outer) node += "@" + canonical_type(sd->outer);
        if (sd->is_closure) node += "lambda";
        else if (is_function_wrapper(t)) node += move_only_wrappers_.contains(sd) ? "move_only_function" : "function";
        else node += interner().name(sd->tmpl ? sd->tmpl->name : sd->linkage_name ? sd->linkage_name : sd->name);
        if (sd->tmpl) {
            node += '<';
            for (const auto& b : sd->primary_args.empty() ? sd->bindings : sd->primary_args) {
                append_canonical_targ(b.second, node);
                node += ',';
            }
            node += '>';
        } else if (is_function_wrapper(t)) node += canonical_type(t->base);
        if (!sd->linkage_name && interner().name(sd->name) == "__anon_struct")
            node += "#tu" + std::to_string(global_tu(sd->def_unit)) + "#" + std::to_string(sd->def_pos);
    } else if (auto* def = t->is_enum ? enum_def(t) : nullptr) {
        node = "enum:";
        if (def->cls) node += canonical_type(def->cls) + "::";
        else if (def->local && def->local->ty)
            node += local_scope(def->local) + "#" + std::to_string(def->decl);
        else ns_prefix_to(def->ns, node);
        if (internal_ns(def->ns) || (def->anon && def->scope.empty()))
            node += "#tu" + std::to_string(def->unit) + "#" + std::to_string(def->decl);
        if (def->anon) {
            node += "#";
            if (!def->scope.empty()) node += interner().name(def->scope.front().first);
        } else {
            StringView name(def->key);
            name = name.substr(0, name.find('#'));
            node += name.substr(name.rfind("::") == StringView::npos ? 0 : name.rfind("::") + 2);
        }
    } else if (t->kind == TypeKind::TParam || t->kind == TypeKind::Dep) {
        node = type_key(t);
    } else {
        node = mangle_plain(t);
    }
    if (t->bitw) node += ":bits" + std::to_string(t->bitw);
    if (t->atomic) node += ":atomic";
    if (t->vol) node += ":volatile";
    auto [it, added] = type_nodes_.try_emplace(std::move(node));
    if (added) it->second = hash128(it->first).hex();
    result = &it->second;
    return *result;
}

String Parser::symbol_key(SymKind kind, i64 id) {
    if (kind == SymKind::FuncPtr && id < 0) kind = SymKind::CallableId;
    if (kind == SymKind::FuncPtr || kind == SymKind::WeakFuncPtr) return function_key(func_by_id_.at(id - first_func_id));
    if (kind == SymKind::CallableId) return canonical_type(callables_.at((-id / 2) - 1));
    if (kind == SymKind::ExcTypeId) return canonical_type(exc_types_.at(id - 1));
    if (id > 0) return canonical_type(poly_classes_.at(id - 1));
    auto& sub = sub_ids_.at(-id - 2);
    return canonical_type(sub.cls) + "#" + std::to_string(sub.word);
}

void Parser::append_canonical_targ(const TArg& a, String& key) {
    if (a.ty) {
        if (a.ty->kind == TypeKind::TParam && a.ty->pack && a.ty->count == Type::unknown_count) {
            key += "J(";
            for (Type* e : a.ty->params) {
                TArg element;
                if (e->ntv) {
                    element.vty = e->base, element.value = e->count;
                    element.set_obj(e->nt_obj());
                    if (Func* f = e->nt_fn()) element.set_fn(f);
                    element.ref = e->nt_ref;
                } else if (e->kind == TypeKind::Void && e->tmpl) element.set_tt(e->tmpl);
                else element.ty = e;
                append_canonical_targ(element, key);
                key += ',';
            }
            key += ')';
        } else key += canonical_type(a.ty);
    } else if (a.fn()) {
        key += "fn:" + hash128(function_key(a.fn())).hex();
    } else if (a.tt()) {
        key += "tt:";
        ns_prefix_to(a.tt()->ns, key);
        key += interner().name(a.tt()->name);
        if (a.tt()->owner) key += canonical_type(a.tt()->owner);
    } else if (Var* g = a.obj()) {
        if (a.ref || (a.vty && a.vty->is_ptr()) ||
            (!g->nttp && !g->const_agg && !interner().name(g->name).starts_with("__nttp"))) {
            key += "&" + hash128(global_key(g)).hex();
            return;
        }
        Type* ty = a.vty ? a.vty : g->ty;
        UnorderedSet<u32> occupied;
        for (auto& r : g->crelocs()) occupied.insert(r.offset);
        image_symbols(g, ty, 0, occupied);
        auto relocs = g->crelocs();
        sort(relocs, [](const auto& a, const auto& b) { return a.offset < b.offset; });
        Hasher h;
        h.field(canonical_type(ty)).add_u64(g->cdata().size());
        usize pos = 0;
        StringView data(reinterpret_cast<const char*>(g->cdata().data()), g->cdata().size());
        for (const auto& r : relocs) {
            usize width = r.kind == SymKind::None ? target_ptr_size : r.width;
            if (r.offset < pos || r.offset > data.size() || width > data.size() - r.offset || (width != 4 && width != 8))
                fatal("invalid symbolic template argument");
            h.field(data.substr(pos, r.offset - pos)).add_u64(r.offset).add_u64(r.addend);
            pos = r.offset + width;
            if (r.target) h.field("object").field(global_key(r.target));
            else if (r.string_index >= 0) h.field("string").field(prog_.strings->at(r.string_index));
            else {
                i64 id = 0;
                std::memcpy(&id, data.data() + r.offset, width);
                if (width == 4) id = i32(id);
                auto index = prog_.symbol_indices.at(Program::symbol_code(r.kind, id));
                auto kind = prog_.symbols[index].kind;
                h.add_u64(u8(kind == SymKind::WeakFuncPtr ? SymKind::FuncPtr : kind)).field(symbol_key(kind, id));
            }
        }
        key += "obj:" + h.field(data.substr(pos)).finish().hex();
    } else {
        key += canonical_type(a.vty) + "=" + std::to_string(a.value);
    }
}

String Parser::variable_key(const StaticOwner& owner, u32 ns) {
    String key;
    if (owner.cls) key = canonical_type(owner.cls) + "::";
    else ns_prefix_to(owner.primary ? owner.primary->ns : ns, key);
    key += interner().name(owner.name);
    if (owner.primary) {
        key += '<';
        for (auto& arg : owner.args) append_canonical_targ(arg, key), key += ',';
        key += '>';
    }
    return key;
}

const String& Parser::global_key(Var* g) {
    while (g->alias) g = g->alias;
    if (!g->rare.get().symbol) fatal("missing template argument object linkage");
    auto& sym = *g->rare.get().symbol;
    if (!sym.key.empty()) return sym.key;
    if (!resolving_.insert(&sym).second) fatal("cyclic object linkage");
    auto& owner = owners_.at(g);
    String key;
    bool local = false;
    if (owner.fn) {
        Func* f = owner.fn;
        while (f->link) f = f->link;
        key = function_key(f) + "::";
        local = f->rare.get().symbol->linkage == Linkage::Internal;
        StringView name = interner().name(owner.name);
        key += name.starts_with("__sb.") ? StringView("__sb") : name;
        key += "#" + std::to_string(owner.ordinal);
    } else if (!owner.name) {
        key = "__ftl_typeid:" + canonical_type(owner.cls);
    } else {
        key = variable_key(owner, 0);
        if (owner.cls) local = owner.cls->sd && internal_ns(owner.cls->sd->ns);
        else if (owner.primary) local = owner.primary->is_static || internal_ns(owner.primary->ns);
    }
    sym.linkage = local ? Linkage::Internal : owner.strong ? Linkage::StrongExternal : Linkage::WeakODR;
    sym.key = local ? local_prefix(sym) + key : std::move(key);
    resolving_.erase(&sym);
    return sym.key;
}

const String& Parser::function_key(Func* f) {
    while (f->link) f = f->link;
    if (!f->rare.get().symbol) fatal("missing function linkage");
    auto& sym = *f->rare.get().symbol;
    if (sym.key.empty()) {
        if (!resolving_.insert(&sym).second) fatal("cyclic function linkage");
        String key = function_signature(f);
        sym.key = sym.linkage == Linkage::Internal ? local_prefix(sym) + key : std::move(key);
        resolving_.erase(&sym);
    }
    return sym.key;
}

String Parser::function_signature(Func* f, bool enclosing) {
    while (f->link) f = f->link;
    String name(interner().name(f->name));
    if (auto it = dispatch_names_.find(f); it != dispatch_names_.end()) name = it->second;
    if (f == dyn_typeid_) return name;
    if (f->dispatch_of()) return function_key(f->dispatch_of()) + ".dispatch";
    if (!f->cls && (f->c_runtime || (!f->runtime && (!prog_.cxx || f->extern_c || f->c_linkage || name == "main")))) {
        usize pos = name.rfind("::");
        return pos == String::npos ? name : name.substr(pos + 2);
    }
    String key;
    if (f->cls) key = canonical_type(f->cls) + "::";
    else ns_prefix_to(f->ns, key);
    if (f->inst_of) {
        key += interner().name(f->inst_of->name);
        // The parser normalizes template parameters by position before substitution.
        key += "@" + hash128(f->inst_of->sig_shape).hex();
    } else if (f->cls && f->method) key += interner().name(f->method);
    else if (name.starts_with(key)) key = name;
    else key += name;
    if (auto it = link_args_.find(f); it != link_args_.end()) {
        key += '<';
        for (const TArg& a : it->second) {
            append_canonical_targ(a, key);
            key += ',';
        }
        key += '>';
    }
    key += '(';
    for (usize i = f->hidden; i < f->ty->params.size(); ++i) {
        Type* p = Types::unqual(f->ty->params[i]);
        key += canonical_type(p);
        if ((p->kind == TypeKind::Ptr && !p->mem_of && (Types::pointee_cv(p) & Type::cv_const))
            || (f->param_cv.size() == f->ty->params.size() && (f->param_cv[i] & Var::pointee_const))) key += 'K';
        key += ',';
    }
    if (f->ty->variadic) key += "...";
    key += ')';
    if (f->const_method) key += 'K';
    if (f->vol_method) key += 'V';
    if (f->ref_qual) key += f->ref_qual == 1 ? "&" : "&&";
    if (!enclosing && (f->tmpl_inst || f->dispatcher || f->runtime)) key += canonical_type(f->ty->base);
    return key;
}

// Only inspect typed slots. Integer data equal to a local ID is ordinary data.
void Parser::image_symbols(Var* g, Type* t, u32 off, UnorderedSet<u32>& occupied, bool overlap) {
    if (!t || !t->size || off >= g->cdata().size()) return;
    auto slot = [&](SymKind kind, u32 at, u8 width) {
        if (usize(at) + width > g->cdata().size()) return;
        i64 id = 0;
        std::memcpy(&id, g->cdata().data() + at, width);
        if (width == 4) id = i32(id);
        if (!id || !prog_.symbol_indices.contains(Program::symbol_code(kind, id))) return;
        if (!occupied.insert(at).second) return;
        if (overlap) {
            prog_.ambiguous_union = true;
            return;
        }
        g->relocs().push_back({at, -1, nullptr, 0, kind, width});
    };
    if (t->is_ptr() && t->base->kind == TypeKind::Func) slot(SymKind::FuncPtr, off, target_ptr_size);
    if (t->kind == TypeKind::Array && t->base->size && !t->base->is_arith())
        for (i64 k = 0; k < t->count; ++k) image_symbols(g, t->base, off + u32(k) * t->base->size, occupied, overlap);
    if (!t->is_struct() || !t->sd) return;
    auto* sd = t->sd;
    if (sd->polymorphic) slot(SymKind::ClassId, off + sd->cid_offset, 4);
    for (auto& b : sd->bases) if (!b.is_virtual) image_symbols(g, b.ty, off + b.offset, occupied, overlap);
    for (auto& b : sd->vbases) image_symbols(g, b.ty, off + b.offset, occupied, overlap);
    for (const Field& m : sd->fields)
        if (!m.ty->is_arith() && m.ty != t)
            image_symbols(g, m.ty, off + m.offset, occupied, overlap || sd->is_union || m.in_union);
}

void Parser::finish_symbols() {
    stamp_unit();
    prog_.keep_roots = prog_.roots.size();
    // Establish linkage and TU identities before any type can refer to a
    // function, static object, or symbolic slot in a template argument.
    for (Func* f : prog_.funcs) {
        if (!f->ty || f->link) continue;
        auto*& sym = f->rare.own().symbol;
        if (!sym) sym = arena().make<IR::LinkInfo>();
        auto* sd = f->cls ? f->cls->sd : nullptr;
        bool local = (f->attrs & FnAttr::Internal) || internal_ns(f->ns)
            || (sd && internal_ns(sd->ns)) || f->fp_thunk;
        bool odr = f->declared_inline || f->inline_out_of_class || (f->tmpl_inst && !f->spec_declared) || f->in_class
            || f->implicit || f->defaulted || f->constexpr_kind >= 2 || (sd && (sd->tmpl || sd->is_closure || sd->local_class))
            || array_helpers_.contains(f->name);
        sym->linkage = f->runtime && !f->user_def ? Linkage::Runtime : local ? Linkage::Internal
            : (f->attrs & FnAttr::Weak) || f->explicit_inst ? Linkage::WeakExplicit
            : odr || f->dispatch_of() || f->dispatcher || f->rare.get().dispatch_kind != SymKind::None ? Linkage::WeakODR
            : Linkage::StrongExternal;
        if (f == global_init_ || f == tls_lazy_ || f == exc_isa_ || f == exc_end_ || f == exc_free_ || f == throw_point_)
            sym->linkage = Linkage::Runtime;
    }
    UnorderedMap<Func*, u32> ordinals;
    for (auto [f, name, g] : fn_statics_) {
        if (!f || !f->rare.get().symbol) continue;
        owners_[g] = {nullptr, nullptr, {}, f, name, ordinals[f]++};
        if (f->body && !f->link && f->rare.get().symbol->linkage != Linkage::Internal)
            prog_.local_statics.push_back({g, f});
    }
    for (Var* g : prog_.globals) {
        if (!g->rare.get().symbol) g->rare.own().symbol = arena().make<IR::LinkInfo>();
        if (owners_.contains(g)) continue;
        auto& s = *g->rare.get().symbol;
        if (s.key.empty()) {
            s.key = String(interner().name(g->name));
            if (s.key.starts_with("__ftl_exc_") || s.key == "__ftl_static_seq" || g == tls_flag_
                || s.key == "__ftl_vb_sub" || s.key == "__ftl_string_npos")
                s.linkage = Linkage::Runtime;
        }
        if (s.linkage == Linkage::Internal) s.key = local_prefix(s) + s.key;
    }
    u32 next[u8(SymKind::ExcTypeId) + 1]{};
    auto add = [&](SymKind kind, i64 id) {
        prog_.symbol_indices[Program::symbol_code(kind, id)] = i32(prog_.symbols.size());
        u8 k = u8(kind == SymKind::WeakFuncPtr ? SymKind::FuncPtr : kind);
        prog_.symbols.push_back({{}, id, kind, {}, {}, {}, {}, {}, symbol_order_[k].at(next[k]++)});
    };
    for (usize i = 0; i < func_by_id_.size(); ++i) {
        Func* f = func_by_id_[i];
        while (f->link) f = f->link;
        add(f->attrs & FnAttr::Weak ? SymKind::WeakFuncPtr : SymKind::FuncPtr, first_func_id + i);
        if (f->body) prog_.roots.push_back(f);
    }
    for (Type* t : callables_) add(SymKind::CallableId, -callable_ids_[t->sd]);
    for (Type* t : poly_classes_) add(SymKind::ClassId, t->sd->class_id);
    for (auto& s : sub_ids_) add(SymKind::SubClassId, s.id);
    for (usize i = 0; i < exc_types_.size(); ++i) add(SymKind::ExcTypeId, i + 1);

    for (auto& [key, info] : fp_dispatchers_) {
        // canonical_type includes function cv/ref and noexcept qualifiers.
        String prefix = info.wrapper ? "__ftl_function_call" : info.noproto ? "__ftl_noproto_call" : "__ftl_fnptr_call";
        dispatch_names_[info.fn] = prefix + "<" + canonical_type(info.fty) + ">";
    }
    for (auto& d : dynamic_cast_offsets_)
        dispatch_names_[d.f] = canonical_type(d.from) + "::__dcoff_" + (d.target ? canonical_type(d.target) : String("void"));
    for (auto [t, f] : dsize_funcs_) dispatch_names_[f] = canonical_type(t) + "::__dsize";
    for (auto [t, f] : ddel_funcs_) dispatch_names_[f] = canonical_type(t) + "::__ddel";
    for (auto [t, f] : mdel_funcs_) dispatch_names_[f] = canonical_type(t) + "::__mdel";
    for (auto& d : dynamic_cast_offsets_)
        if (d.target) prog_.casts.push_back({function_key(d.f), canonical_type(d.from), canonical_type(d.target)});
    for (auto& d : prog_.symbols) {
        d.key = symbol_key(d.kind, d.local);
        if (d.kind == SymKind::ClassId) {
            Type* t = poly_classes_[d.local - 1];
            if (!t->sd->has_objects || t->sd->bases.empty()) continue;
            // Flatten the concrete subobjects once. Virtual bases can have
            // several parents but only one offset in the complete object.
            UnorderedMap<StructDef*, u32> virtuals;
            auto visit = [&](auto& self, Type* x, u32 at, u32 region, u32 vptr) -> u32 {
                u32 k = u32(d.views.size());
                auto* sd = x->sd;
                i32 id = sd->polymorphic ? word_class_id(t, at + sd->cid_offset) : 0;
                d.views.push_back({canonical_type(x), at, sd->cid_offset, id, region, vptr, {}});
                for (const auto& b : sd->bases) {
                    u32 child;
                    if (!b.is_virtual) child = self(self, b.ty, at + b.offset, region, vptr);
                    else {
                        auto [it, fresh] = virtuals.try_emplace(b.ty->sd, u32(d.views.size()));
                        child = it->second;
                        if (fresh) {
                            auto vb = find_if(t->sd->vbases, [&](auto& v) { return v.ty->sd == b.ty->sd; });
                            if (vb == t->sd->vbases.end()) fatal("missing virtual base in class layout");
                            self(self, b.ty, vb->offset, vb->offset, vb->ptr_offset);
                        }
                    }
                    d.views[k].bases.push_back({child, b.is_public});
                }
                return k;
            };
            visit(visit, t, 0, ~0u, 0);
        } else if (d.kind == SymKind::ExcTypeId) {
            Type* t = exc_types_[d.local - 1];
            if (t->nullp) {
                d.leaf = "nullptr";
                continue;
            }
            // Each qualification level records its pointer category. A
            // member additionally names its declaring class and method cv/ref.
            while ((t->is_ptr() && !t->nullp) || t->mem_of) {
                if (t->mem_of) {
                    d.layers += t->is_ptr() ? 'F' : 'M';
                    d.layers += canonical_type(t->mem_of);
                    if (t->is_ptr()) d.layers += char(t->mref), d.layers += char(t->pcv);
                    d.quals += char(t->base->cv);
                } else {
                    d.layers += 'P';
                    d.quals += char(Types::pointee_cv(t));
                }
                t = Types::unqual(t->base);
                while (t->kind == TypeKind::Array) {
                    d.layers += "A" + std::to_string(t->count) + ":";
                    d.quals.back() |= char(t->base->cv);
                    t = Types::unqual(t->base);
                }
            }
            d.leaf = t->kind == TypeKind::Void ? "void" : canonical_type(t);
            if (d.layers.starts_with("P") && (d.quals.size() > 1 || t->kind != TypeKind::Func))
                d.bases.push_back({"void", 1});
            if (d.quals.size() > 1) continue;
            if (t->kind == TypeKind::Func && t->nx) {
                Type* plain = arena().make<Type>(*t);
                plain->nx = false;
                d.bases.push_back({canonical_type(plain), 1});
            }
            if (!t->is_struct() || !t->sd || (!d.layers.empty() && d.layers != "P")) continue;
            UnorderedSet<StructDef*> seen;
            auto visit = [&](auto& self, Type* c) -> void {
                for (auto& b : c->sd->bases) {
                    if (!seen.insert(b.ty->sd).second) continue;
                    if (catchable_base(b.ty, t))
                        d.bases.push_back({canonical_type(b.ty), catch_adjustment(b.ty, t, !d.quals.empty())});
                    self(self, b.ty);
                }
            };
            visit(visit, t);
        }
    }
    for (Var* g : prog_.globals) global_key(g);
    for (auto& so : static_objs_) static_guards_[so.obj] = so.seq;
    for (auto [g, guard] : static_guards_) {
        auto* owner = g->rare.get().symbol;
        auto* sym = guard->rare.get().symbol;
        if (owner && sym && (owner->linkage == Linkage::WeakODR || owner->linkage == Linkage::WeakExplicit)) {
            prog_.guard_objects[guard] = g;
            sym->tu = owner->tu, sym->ord = owner->ord;
            sym->key = owner->key + ".guard";
            sym->linkage = owner->linkage;
        }
    }
    for (auto [f, g] : prog_.weak_addrs) g->relocs().push_back({0, -1, nullptr, 0, SymKind::WeakFuncPtr, target_ptr_size});
    for (Var* g : prog_.globals) {
        if (!g->has_init || g->cdata().empty() || g->ty->is_arith()) continue;
        UnorderedSet<u32> occupied;
        for (auto& r : g->crelocs()) occupied.insert(r.offset);
        image_symbols(g, g->ty, 0, occupied);
    }
    split_initializers(global_init_);
    split_initializers(tls_lazy_);
    split_dispatchers();
    usize generated = shard_funcs_;
    stamp_unit();
    for (usize k = 0; k < prog_.funcs.size(); ++k) {
        Func* f = prog_.funcs[k];
        if (!f->ty || f->link || (!f->body && !f->referenced && !func_ids_.contains(f))) continue;
        auto& s = *f->rare.get().symbol;
        if (k >= generated && s.linkage == Linkage::Internal && !s.key.empty()) s.key = local_prefix(s) + s.key;
        function_key(f);
        if (s.linkage != Linkage::Internal && f->body) prog_.roots.push_back(f);
    }
}

// A temporary can span several statements in one initializer. Keep the full
// range together and give each slot exactly one owner before parallel lowering.
struct InitUses {
    UnorderedMap<Var*, Pair<u32, u32>> range;
    u32 index = 0;
    void use(Var* v) {
        if (!v || v->global) return;
        auto [it, fresh] = range.try_emplace(v, Pair<u32, u32>{index, index});
        if (!fresh && it->second.second == index) return;
        it->second.second = index;
        use(v->alias);
        use(v->at_ptr);
        use(v->dtor_flag());
    }
    void expr(Expr* e) {
        for (; e; e = e->a) {
            if (e->kind == ExprKind::Var) use(e->var);
            expr(e->b);
            expr(e->third());
            stmt(e->body_stmt());
            for (Expr* x : e->cargs()) expr(x);
        }
    }
    void stmt(Stmt* s) {
        if (!s) return;
        if (s->kind == StmtKind::Decl) use(s->var);
        expr(s->expr);
        expr(s->step_expr());
        stmt(s->init);
        stmt(s->body);
        stmt(s->else_stmt());
        for (Stmt* x : s->clist()) stmt(x);
    }
};

// A caller can be in another input. Generate the ABI adapters where the
// concrete object type and its override set are known.
void Parser::export_targets() {
    while (exported_addresses_ < address_signatures_.size()) {
        Type* t = address_signatures_[exported_addresses_++];
        if (!t->noproto) dispatcher_for(t, false);
    }
    auto expose = [&](auto& self, StructDef* sd) -> void {
        if (!sd->polymorphic || !exported_bases_.insert(sd).second) return;
        if (sd->class_id > 0) {
            Type* t = poly_classes_.at(sd->class_id - 1);
            dynamic_cast_offset_func(t, nullptr);
            id_dispatch_func(dsize_funcs_, t, "::__dsize", ulong_type, {int_type});
            if (alloc_ops_) {
                id_dispatch_func(mdel_funcs_, t, "::__mdel", int_type, {int_type, ptr(void_type), ulong_type});
                id_dispatch_func(ddel_funcs_, t, "::__ddel", int_type, {int_type, ptr(void_type)});
            }
        }
        for (Func* method : sd->vtable)
            if (method && method->is_virtual && method->cls && !method->is_final)
                dispatcher_of(method);
        for (const auto& b : sd->bases) self(self, b.ty->sd);
    };
    if (!dyn_typeid_ && !object_classes_.empty()) {
        // The exception RTTI image has the same one-pointer ABI even
        // when this producer has no declaration of std::type_info.
        dyn_typeid_ = class_id_func("__ftl_dyn_typeid", ptr(char_ptr_type));
    }
    while (exported_objects_ < object_classes_.size())
        expose(expose, object_classes_[exported_objects_++]);
}

void Parser::collect_finalizers() {
    // The runtime assigns sequence numbers at construction, including late
    // construction inside destructors. Preserve the guard, not a lexical rank.
    for (usize k = 0; k < static_objs_.size(); ++k) {
        auto so = static_objs_[k];
        if (Func* d = full_dtor(so.obj->ty->elem()); d && !d->body) use(d), drain_lazy();
        Func* helper = internal_func(interner().intern("__ftl_fini_part"), void_type, {});
        Override scope(fn_, helper);
        helper->body = block_of({destroy_var(so.obj)}, so.obj->loc);
        helper->attrs |= FnAttr::Internal;
        prog_.finalizers.push_back({so.seq, helper});
    }
}

void Parser::split_initializers(Func* init) {
    if (!init || init->body->clist().empty()) return;
    bool tls = init == tls_lazy_;
    Override in_init(fn_, init);
    Vec<Stmt*> list = std::move(init->body->list());
    if (tls) {
        init->body->list().push_back(list.front());
        list.erase(list.begin());
    }
    InitUses uses;
    for (Stmt* s : list) uses.stmt(s), ++uses.index;
    Vec<u32> end(list.size());
    Vec<Vec<Var*>> locals(list.size());
    for (Var* v : init->locals)
        if (auto it = uses.range.find(v); it != uses.range.end()) {
            auto [lo, hi] = it->second;
            end[lo] = max(end[lo], hi);
            locals[lo].push_back(v);
        }
    init->locals.clear();
    for (u32 at = 0; at < list.size();) {
        Stmt* first = list[at];
        u32 hi = at;
        Func* part = internal_func(interner().intern("__ftl_init_part"), void_type, {});
        part->body = mk_stmt(StmtKind::Block, first->loc);
        part->strict_noexcept = init->strict_noexcept;
        part->may_throw = init->may_throw;
        part->exc_checks = init->exc_checks;
        u32 tu = init_units_.contains(first) ? init_units_.at(first) : global_tu(tu_count_);
        u32 priority = init_priorities_.contains(first) ? init_priorities_.at(first) : 65536;
        auto& order = prog_.initializers[part];
        order = {priority, tu, at, tls};
        if (first == statics_reg_) order.phase = IR::InitPhase::Statics;
        if (auto it = init_hooks_.find(first); it != init_hooks_.end()) {
            if (it->second.second) order.phase = IR::InitPhase::Destructor;
            prog_.init_hooks.push_back({part, it->second.first});
        }
        part->rare.own().symbol = arena().make<IR::LinkInfo>();
        auto& sym = *part->rare.get().symbol;
        sym.tu = tu, sym.ord = at;
        sym.key = tls ? "__ftl_tls_part" : "__ftl_init_part";
        if (first == progname_init_) {
            sym.key = "__ftl_progname_init.part";
            sym.linkage = Linkage::WeakODR;
        }
        if (auto it = init_owners_.find(first); it != init_owners_.end()) {
            prog_.init_objects[part] = it->second;
            it->second->rare.get().symbol->dynamic_init = true;
        }
        for (; at <= hi; ++at) {
            hi = max(hi, end[at]);
            part->body->list().push_back(list[at]);
            part->locals.insert(part->locals.end(), locals[at].begin(), locals[at].end());
        }
        init->body->list().push_back(expr_stmt(call(part, {}, first->loc), first->loc));
    }
}

// Keep ABI conversions, virtual base adjustments and cleanup in normal IR.
// The directory supplies one helper per symbolic case. The dispatcher itself
// supplies only the selector and the language-specific fallback.
void Parser::split_dispatchers() {
    for (usize k = 0, n = prog_.funcs.size(); k < n; ++k) {
        Func* f = prog_.funcs[k];
        if (f->rare.get().dispatch_kind == SymKind::None || !f->body || f->link || f->body->clist().empty()) continue;
        Stmt* sw = f->body->clist().front();
        if (sw->kind != StmtKind::Switch || sw->clist().empty()) continue;
        Vec<Stmt*> list = std::move(sw->body->list());
        sw->list().clear();
        f->rare.own().shared_params = true;
        for (usize i = 0; i < f->params.size(); ++i) f->params[i]->id = i32(i);
        InitUses uses;
        Vec<Func*> helpers;
        String base = function_key(f);
        for (Stmt* s : list) {
            if (s->kind == StmtKind::Case) {
                Func* arm = arena().make<Func>();
                arm->name = interner().intern(String(interner().name(f->name)) + ".arm");
                arm->ty = f->ty;
                arm->params = arm->locals = f->params;
                arm->rare.own().shared_params = true;
                arm->va = f->va;
                arm->hidden = f->hidden;
                arm->strict_noexcept = f->strict_noexcept;
                arm->may_throw = f->may_throw;
                arm->exc_checks = f->exc_checks;
                arm->body = mk_stmt(StmtKind::Block, f->loc);
                auto* sym = arm->rare.own().symbol = arena().make<IR::LinkInfo>();
                auto kind = f->rare.get().dispatch_kind;
                sym->key = base + ".arm." + symbol_key(kind, s->case_value);
                sym->linkage = Linkage::WeakODR;
                uses.index = u32(helpers.size());
                helpers.push_back(arm);
                prog_.funcs.push_back(arm);
                prog_.arms.push_back({f, arm, s->case_value});
            } else {
                helpers.back()->body->list().push_back(s);
                uses.stmt(s);
            }
        }
        ThinVec<Var*> fallback = f->params;
        for (Var* v : f->locals) {
            if (contains(f->params, v)) continue;
            if (auto it = uses.range.find(v); it != uses.range.end()) {
                if (it->second.first != it->second.second) fatal("internal: shared dispatcher temporary in {}", base);
                helpers[it->second.first]->locals.push_back(v);
            } else fallback.push_back(v);
        }
        f->locals = std::move(fallback);
    }
}

}
}
