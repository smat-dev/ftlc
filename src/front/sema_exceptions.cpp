// MIT License, see LICENSE
// Copyright (c) 2026 Rysana, Inc.

#include "front/parser_impl.h"

namespace Ftl {
namespace {

void Parser::init_exceptions() {
    if (exc_active_) return;
    auto global = [&](const char* n, Type* t) {
        Var* g = new_var(interner().intern(n), t);
        g->global = true;
        g->tls = true;
        g->data().assign(t->size, 0);
        prog_.globals.push_back(g);
        return g;
    };
    exc_active_ = global("__ftl_exc_active", int_type);
    exc_obj_ = global("__ftl_exc_obj", ptr(void_type));
    exc_type_ = global("__ftl_exc_type", int_type);
    exc_hobj_ = global("__ftl_exc_hobj", ptr(void_type));
    exc_htype_ = global("__ftl_exc_htype", int_type);
    prog_.exc_active = exc_active_;
    prog_.exc_obj = exc_obj_;
    prog_.exc_type = exc_type_;
    exc_parked_ = global("__ftl_exc_parked", int_type);
    prog_.exc_parked = exc_parked_;
    auto fn = [&](const char* n, Type* ret, ListRef<Type*> ps) {
        return internal_func(interner().intern(n), ret, ps);
    };
    throw_point_ = fn("__ftl_throw_point", void_type, {});
    throw_point_->body = mk_stmt(StmtKind::Block, {});
    throw_point_->may_throw = true;
    prog_.throw_point = throw_point_;
    exc_isa_ = fn("__ftl_exc_isa", long_type, {int_type, int_type});
    exc_end_ = fn("__ftl_exc_end", void_type, {ptr(long_type)});
    exc_free_ = fn("__ftl_exc_free", void_type, {long_type, long_type});
}

static u32 exc_header_size(const Type* t) { return t->align > 16 ? t->align : 16; }

Expr* Parser::exc_alloc(Var* p, Type* t, SrcLoc loc) {
    u32 hs = exc_header_size(t);
    i64 n = (t->size ? t->size : 1) + hs;
    Expr* raw = hs == 16 ? rt_call(HookId::rt_exc_alloc, {int_lit(n, long_type)}, loc)
                         : rt_call("aligned_alloc", {int_lit(hs, ulong_type, loc), int_lit(n, ulong_type, loc)}, loc);
    Expr* a = assign(var_ref(p, loc), cast(bin(ExprKind::Add, long_type, cast(raw, long_type), int_lit(hs, long_type)), ptr(t)));
    if (hs == 16) return a;
    Expr* start = cast(bin(ExprKind::Sub, long_type, cast(var_ref(p, loc), long_type), int_lit(hs, long_type)), ptr(void_type));
    return comma(a, rt_call("memset", {start, int_lit(0, int_type), int_lit(n, long_type)}, loc));
}

Expr* Parser::exc_count(Var* o, i64 by, SrcLoc loc) {
    Expr* at = bin(ExprKind::Sub, long_type, var_ref(o, loc), int_lit(16, long_type));
    if (!by) return asm_expr(AsmOp::AtomicLoad, 8, {int_lit(0, long_type, loc), at}, loc);
    return asm_expr(AsmOp::AtomicXadd, 8, {int_lit(0, long_type, loc), at, int_lit(by, long_type, loc)}, loc);
}

Expr* Parser::exc_pin(Expr* obj, SrcLoc loc) {
    Var* o = new_temp(long_type, loc);
    Expr* c = when(bin(ExprKind::Ne, int_type, var_ref(o, loc), int_lit(0, long_type)), exc_count(o, 1, loc), loc);
    return comma(assign(var_ref(o, loc), cast(obj, long_type)), c);
}

Expr* Parser::exc_unref(Expr* obj, Expr* ty, SrcLoc loc) {
    Var* o = new_temp(long_type, loc);
    Expr* last = bin(ExprKind::LogOr, int_type, bin(ExprKind::Eq, int_type, exc_count(o, 0, loc), int_lit(0, long_type)),
                     bin(ExprKind::Eq, int_type, exc_count(o, -1, loc), int_lit(0, long_type)));
    Expr* c = when(bin(ExprKind::LogAnd, int_type, bin(ExprKind::Ne, int_type, var_ref(o, loc), int_lit(0, long_type)), last),
                   call(exc_free_, {var_ref(o, loc), cast(ty, long_type)}, loc), loc);
    return comma(assign(var_ref(o, loc), cast(obj, long_type)), c);
}

bool Parser::class_ptr_catch(Type* thrown, Type* caught) {
    if (!thrown->is_ptr() || !caught->is_ptr() || !thrown->base || !caught->base) return false;
    if (thrown->nullp || caught->nullp || thrown->mem_of || caught->mem_of || (thrown->pcv & ~caught->pcv)) return false;
    if (caught->base->kind == TypeKind::Void) return thrown->base->kind != TypeKind::Func;
    return thrown->base->is_struct() && caught->base->is_struct() && thrown->base->sd != caught->base->sd
        && catchable_base(caught->base, thrown->base);
}

bool Parser::catchable_base(Type* base, Type* derived) {
    return is_base_of(base, derived, nullptr) && base_subobjects(base, derived) == 1 && public_base(base, derived);
}

// Zero is a miss. Positive values are biased fixed offsets. A negative
// result complements the virtual pointer slot and the offset within its base.
i64 Parser::catch_adjustment(Type* base, Type* derived, bool pointer) {
    u32 off = 0;
    if (pointer)
        if (const VBase* v = vbase_path(base, derived, &off))
            return ~i64((u64(v->ptr_offset) << 32) | off);
    return is_base_of(base, derived, &off) ? i64(off) + 1 : 1;
}

int Parser::exc_type_id(Type* t) {
    auto [it, added] = exc_type_ids_.try_emplace(type_key(t), int(exc_types_.size()) + 1);
    if (added) exc_types_.push_back(t);
    return it->second;
}

Expr* Parser::exc_destroys(usize from, usize to, usize* pieces) {
    Expr* seq = nullptr;
    bool saved = no_exc_check_;
    no_exc_check_ = true;
    usize added = 0;
    auto add = [&](Expr* d) { seq = comma(seq, d), ++added; };
    for (usize i = min(to, live_.size()); i-- > from;) {
        if (live_[i].release) {
            if (Expr* d = new_release(new_releases_[live_[i].release - 1])) add(d);
            continue;
        }
        if (live_[i].count) {
            Var* v = live_[i].v;
            Expr* n = var_ref(live_[i].count, v->loc);
            add(live_[i].fwd ? lib_call(HookId::lib_destroy_fwd, {var_ref(v, v->loc), n}, v->loc)
                             : call(array_helper(v->ty->base, true), {var_ref(v, v->loc), n}, v->loc));
            continue;
        }
        if (live_[i].exc_only) {
            Var* v = live_[i].v;
            Expr* obj = un(ExprKind::Deref, v->ty->base, var_ref(v, v->loc));
            Expr* d = obj->ty->is_class() ? destroy(obj, false) : destroy_any(obj);
            if (live_[i].sub || live_[i].vb_cond) d = as_subobject(obj->ty, d);
            if (Var* c = live_[i].vb_cond ? live_[i].vb_cond : live_[i].unless)
                d = when(bin(ExprKind::Eq, int_type, var_ref(c, v->loc), int_lit(0, int_type)), d, v->loc);
            add(d);
            continue;
        }
        add(exc_destroy_of(live_[i]));
    }
    no_exc_check_ = saved;
    if (pieces) *pieces = added;
    return seq ? seq : int_lit(0, int_type);
}

Expr* Parser::arm_cleanup(Expr* cleanup, usize mark, Expr* slot) {
    Expr* d = comma(exc_destroys(mark), slot);
    usize k = 0;
    Expr* older = exc_destroys(exc_boundary_, mark, &k);
    if (!k) return comma(cleanup, d);
    auto spine = [](Expr* e) {
        usize n = 1;
        for (; e->kind == ExprKind::Comma; e = e->a) ++n;
        return n;
    };
    if (spine(cleanup) <= spine(older)) return comma(d, cleanup);
    Vec<Expr*> tail;
    Expr* head = cleanup;
    for (; tail.size() < k; head = head->a) tail.push_back(head->b);
    Expr* r = comma(head, d);
    for (usize i = tail.size(); i-- > 0;) r = comma(r, tail[i]);
    return r;
}

Expr* Parser::throw_expr(SrcLoc loc) {
    init_exceptions();
    Expr* seq = nullptr;
    int thrown = 0;
    if (!(is(Tok::Semi) || is(Tok::RParen) || is(Tok::Comma) || is(Tok::Colon))) {
        Expr* e = assignment();
        Type* t = Types::unqual(e->ty);
        if (t->kind == TypeKind::Array)
            t = ptr(e->kind == ExprKind::Str || obj_const(e) ? Types::qual(t->base, t->base->cv | Type::cv_const) : t->base);
        if (e->kind == ExprKind::FuncRef || t->kind == TypeKind::Func) {
            e = decay(e);
            t = e->ty;
            if (t->kind != TypeKind::Ptr) fatal(loc, "cannot throw a function");
        }
        Var* p = new_temp(ptr(t), loc);
        seq = exc_alloc(p, t, loc);
        Expr* obj = un(ExprKind::Deref, t, var_ref(p, loc));
        if (t->is_struct() && e->kind == ExprKind::Var && !e->var->global && e->var->ty->is_struct())
            for (usize i = live_.size(); i-- > exc_boundary_;)
                if (live_[i].v == e->var && !live_[i].exc_only) {
                    if (t->is_owning()) e = steal_owning(e, loc);
                    else e->xvalue = true;
                    break;
                }
        auto in_try = [&](const Var* v) {
            const Entry* d = lookup(v->name);
            return d && d->kind == EntryKind::Var && d->p == v && d->depth > try_depth_;
        };
        MoveSource ms = cxx() && fn_ && (t->is_struct() || t->is_owning()) && !e->xvalue ? move_source(e) : MoveSource{};
        if ((ms.kind == MoveSource::Param && try_fn_ != fn_)
            || ((ms.kind == MoveSource::Local || ms.kind == MoveSource::RRef) && (try_fn_ != fn_ || in_try(ms.v)))) {
            if (t->is_owning()) e = steal_owning(e, loc);
            else e->xvalue = true;
        }
        Expr* el = t->is_class() ? elide_into(obj, e) : nullptr;
        seq = comma(seq, el ? el : t->is_class() ? copy_into(obj, e, loc, true) : copy_owning(obj, e, loc, true));
        seq = comma(seq, assign(var_ref(exc_obj_, loc), cast(var_ref(p, loc), ptr(void_type))));
        thrown = exc_type_id(t);
        seq = comma(seq, assign(var_ref(exc_type_, loc), symbol_lit(IR::SymKind::ExcTypeId, thrown, int_type, loc)));
    }
    if (!thrown) {
        Expr* none = bin(ExprKind::Eq, int_type, cast(var_ref(exc_hobj_, loc), long_type), int_lit(0, long_type));
        Expr* term = comma(assign(var_ref(exc_obj_, loc), cast(int_lit(0, long_type), ptr(void_type))),
                           assign(var_ref(exc_active_, loc), int_lit(1, int_type, loc)));
        term = comma(comma(term, call(rt(HookId::rt_uncaught), {}, loc)), int_lit(0, int_type));
        seq = cast(bin(ExprKind::LogAnd, int_type, none, term), void_type);
        seq = comma(seq, exc_pin(var_ref(exc_obj_, loc), loc));
    }
    seq = comma(seq, assign(var_ref(exc_active_, loc), int_lit(1, int_type, loc)));
    Expr* point = call(throw_point_, {}, loc);
    point->ival = thrown;
    return comma(seq, point);
}

Stmt* Parser::try_stmt(SrcLoc loc, Vec<Stmt*>* prefix, bool rethrow, const TryParts* made) {
    init_exceptions();
    prog_.has_handlers = true;
    Stmt* t = mk_stmt(StmtKind::Try, loc);
    t->expr = rethrow ? int_lit(0, int_type) : exc_cleanup();
    usize saved = exc_boundary_;
    if (!rethrow) exc_boundary_ = live_.size();
    Func* outer_try = try_fn_;
    u32 outer_try_depth = try_depth_;
    try_fn_ = fn_;
    try_depth_ = depth();
    t->body = made ? made->body : block();
    if (prefix && dtor_fn_ && dtor_fn_ == fn_ && fn_->cls) {
        Vec<LiveObj> held;
        if (dtor_live_mark_ < live_.size()) {
            held.assign(live_.begin() + dtor_live_mark_, live_.end());
            live_.resize(dtor_live_mark_);
        }
        Expr* d = destroy_members(fn_->cls, this_object(loc), loc);
        live_.insert(live_.end(), held.begin(), held.end());
        if (d) {
            t->body = block_of({t->body, expr_stmt(d, loc)}, loc);
            dtor_members_in_try_ = true;
        }
    }
    try_fn_ = outer_try;
    try_depth_ = outer_try_depth;
    Var* cap_level = new_temp(int_type, loc);
    Var* outer_obj = new_temp(ptr(void_type), loc);
    Var* outer_type = new_temp(int_type, loc);
    Var* outer_active = new_temp(int_type, loc);
    {
        Stmt* b = mk_stmt(StmtKind::Block, loc);
        b->list().push_back(expr_stmt(assign(var_ref(cap_level, loc), rt_call(HookId::rt_cap_level, {}, loc)), loc));
        b->list().push_back(expr_stmt(assign(var_ref(outer_obj, loc), var_ref(exc_obj_, loc)), loc));
        b->list().push_back(expr_stmt(assign(var_ref(outer_type, loc), var_ref(exc_type_, loc)), loc));
        b->list().push_back(expr_stmt(assign(var_ref(outer_active, loc), var_ref(exc_active_, loc)), loc));
        if (prefix)
            for (Stmt* p : *prefix) b->list().push_back(p);
        b->list().push_back(t->body);
        t->body = b;
    }
    exc_boundary_ = rethrow ? live_.size() : saved;
    Func* sv_dtor_fn = exchange(dtor_fn_, prefix ? nullptr : dtor_fn_);
    if (!made && !is_ident(S_catch)) fatal(peek().loc(), "expected 'catch'");
    bool after_all = false;
    while (made ? !after_all : is_ident(S_catch)) {
        if (after_all) error(peek().loc(), "'...' handler must be the last handler for its try block");
        SrcLoc hl = made ? loc : next().loc();
        Stmt* h = mk_stmt(StmtKind::Block, hl);
        if (!made) expect(Tok::LParen);
        push_scope();
        Stmt* rec_init = nullptr;
        {
            Var* rec = new_temp(array(long_type, 7), hl);
            rec->rare.own().cleanup = exc_end_;
            Expr* ri = nullptr;
            Var* from[] = {exc_obj_, exc_type_, outer_obj, outer_type, outer_active, exc_hobj_, exc_htype_};
            for (usize k = 0; k < 7; ++k)
                ri = comma(ri, assign(index(var_ref(rec, hl), int_lit(i64(k), long_type), hl),
                                      cast(var_ref(from[k], hl), long_type)));
            ri = comma(ri, assign(var_ref(exc_hobj_, hl), var_ref(exc_obj_, hl)));
            ri = comma(ri, assign(var_ref(exc_htype_, hl), var_ref(exc_type_, hl)));
            rec_init = expr_stmt(ri, hl);
            live_.push_back({rec, depth(), false, true});
        }
        if (made || accept(Tok::Ellipsis)) {
            h->expr = nullptr;
            catch_all_ = after_all = true;
        } else {
            usize decl0 = pos_;
            DeclSpec ds = decl_spec();
            u32 name = 0;
            for (usize k = decl0; k + 1 < pos_; k++)
                if (Tok c = toks_[k].kind; c == Tok::KwStruct || c == Tok::KwClass || c == Tok::KwEnum
                                           || (c == Tok::Ident && (toks_[k].sym == S_union))) {
                    usize j = k + 1;
                    while (j < pos_ && (toks_[j].kind == Tok::Ident || toks_[j].kind == Tok::ColonColon)) j++;
                    if (j < pos_ && toks_[j].kind == Tok::LBrace) error(toks_[j].loc(), "types may not be defined in exception-declarations");
                }
            Type* ty = declarator(ds, &name, nullptr);
            if (ty->kind == TypeKind::Ref && ty->rref)
                error(hl, "cannot declare 'catch' parameter to be of rvalue reference type '{}'", Types::display(ty));
            else if (ty->kind == TypeKind::Void)
                error(hl, "'catch' parameter declared void");
            bool by_ref = ty->kind == TypeKind::Ref;
            Type* base = by_ref ? ty->base : ty;
            if (w_catch_value_ && !by_ref && base->is_struct()) [[unlikely]]
                warn_catch_value(base, ds.is_const, decl0,
                                 name && toks_[pos_ - 1].kind == Tok::Ident && toks_[pos_ - 1].sym == name ? pos_ - 1 : 0);
            if (!by_ref && base->kind == TypeKind::Array)
                base = ptr(ds.is_const ? Types::qual(base->base, base->base->cv | Type::cv_const) : base->base);
            else if (base->kind == TypeKind::Func) base = ptr(base);
            bool saved2 = no_exc_check_;
            no_exc_check_ = true;
            int caught = exc_type_id(base);
            caught_types_.push_back(caught);
            h->expr = bin(ExprKind::Ne, int_type,
                call(exc_isa_, {var_ref(exc_type_, hl), symbol_lit(IR::SymKind::ExcTypeId, caught, int_type, hl)}, hl), int_lit(0, long_type));
            no_exc_check_ = saved2;
            if (name) {
                Expr* objp = cast(var_ref(exc_obj_, hl), ptr(base));
                if (base->is_ptr() && base->base->is_struct()) {
                    Var* pv = new_temp(long_type, hl);
                    Var* k = new_temp(long_type, hl);
                    Expr* raw = comma(assign(var_ref(pv, hl), deref(cast(var_ref(exc_obj_, hl), ptr(long_type)), hl)),
                                      assign(var_ref(k, hl), call(exc_isa_, {var_ref(exc_type_, hl), symbol_lit(IR::SymKind::ExcTypeId, caught, int_type, hl)}, hl)));
                    Expr* at = bin(ExprKind::Add, long_type, var_ref(pv, hl),
                                   bin(ExprKind::Sub, long_type, var_ref(k, hl), int_lit(1, long_type, hl)));
                    Expr* packed = un(ExprKind::BitNot, long_type, var_ref(k, hl));
                    Expr* field = bin(ExprKind::Shr, long_type, packed, int_lit(32, int_type, hl));
                    Expr* inside = bin(ExprKind::BitAnd, long_type, packed, int_lit(0xffffffff, long_type, hl));
                    Expr* vb = deref(cast(bin(ExprKind::Add, long_type, var_ref(pv, hl), field), ptr(long_type)), hl);
                    Expr* via = bin(ExprKind::Add, long_type, vb, inside);
                    Expr* adj = mk(ExprKind::Cond, long_type, hl);
                    adj->a = bin(ExprKind::Ne, int_type, var_ref(pv, hl), int_lit(0, long_type, hl));
                    adj->b = cond_of({long_type, bin(ExprKind::Lt, int_type, var_ref(k, hl), int_lit(0, long_type, hl)), via, at}, hl);
                    adj->c = int_lit(0, long_type, hl);
                    Var* slot = new_temp(long_type, hl);
                    objp = cast(comma(comma(raw, assign(var_ref(slot, hl), adj)), addr_of(var_ref(slot, hl))), ptr(base));
                } else if (base->is_struct())
                    objp = cast(
                        bin(ExprKind::Add, long_type, cast(var_ref(exc_obj_, hl), long_type),
                            bin(ExprKind::Sub, long_type,
                                call(exc_isa_, {var_ref(exc_type_, hl), symbol_lit(IR::SymKind::ExcTypeId, caught, int_type, hl)}, hl),
                                int_lit(1, long_type, hl))),
                        ptr(base)
                    );
                Stmt* d = mk_stmt(StmtKind::Decl, hl);
                if (!by_ref && base->is_struct() && !base->is_owning()) {
                    Var* v = add_local(name, base, hl);
                    d->var = v;
                    d->expr = copy_into(var_ref(v, hl), deref(objp, hl), hl, true);
                    if (!trivial_copy_type(base)) {
                        auto parked = [&](int by) {
                            return assign(var_ref(exc_parked_, hl),
                                          bin(ExprKind::Add, int_type, var_ref(exc_parked_, hl), int_lit(by, int_type, hl)));
                        };
                        d->expr = comma(comma(parked(1), d->expr), parked(-1));
                    }
                    register_live(v);
                } else if (by_ref) {
                    Type* rt = Types::ref(base);
                    rt->pcv = ty->pcv;
                    Var* v = add_local(name, rt, hl);
                    if ((ty->pcv | ty->base->cv | (ds.is_const ? Type::cv_const : 0)) & Type::cv_const) v->cv |= Var::obj_const;
                    Expr* ve = var_node(v, v->ty, hl);
                    d->var = v;
                    d->expr = bin(ExprKind::Assign, v->ty, ve, objp);
                } else {
                    Var* v = add_local(name, base, hl);
                    d->var = v;
                    d->expr = copy_owning(var_ref(v, hl), deref(objp, hl), hl, true);
                    if (base->is_owning()) register_live(v);
                    if (base->mem_of && !base->is_ptr()) {
                        Expr* c = bin(ExprKind::Eq, int_type, var_ref(exc_type_, hl),
                                      symbol_lit(IR::SymKind::ExcTypeId, exc_type_id(nullptr_type), int_type, hl));
                        d->expr = comma(d->expr, when(c, assign(var_ref(v, hl), int_lit(0, nullptr_type, hl)), hl));
                    }
                }
                h->init = d;
            }
        }
        if (!made) expect(Tok::RParen);
        h->body = made ? made->handler() : body_block();
        {
            Stmt* b = mk_stmt(StmtKind::Block, hl);
            if (rec_init) b->list().push_back(rec_init);
            b->list().push_back(expr_stmt(rt_call(HookId::rt_cap_unwind, {var_ref(cap_level, hl)}, hl), hl));
            b->list().push_back(h->body);
            h->body = b;
        }
        if (rethrow) {
            h->body = block_of({h->body, expr_stmt(
                comma(comma(exc_pin(var_ref(exc_obj_, hl), hl), assign(var_ref(exc_active_, hl), int_lit(1, int_type, hl))),
                      call(throw_point_, {}, hl)), hl
            )}, hl);
        }
        h->body = close_scope_after(h->body, hl);
        t->list().push_back(h);
    }
    exc_boundary_ = saved;
    dtor_fn_ = sv_dtor_fn;
    return t;
}

String Parser::exc_type_name(Type* t) {
    if (t->is_struct()) return display_struct(t);
    if (t->is_ptr() && t->base->kind == TypeKind::Char && (t->pcv & Type::cv_const)) return "char const*";
    return Types::display(t);
}

Expr* Parser::throw_to_terminate(Expr* e, SrcLoc loc) {
    if (!hook(HookId::lib_term_report)) return comma(cast(e, void_type), call(rt(HookId::rt_uncaught), {}, loc));
    Type* t = e->ty->kind == TypeKind::Array ? ptr(e->ty->base) : Types::unqual(e->ty);
    if (e->ty->kind == TypeKind::Array) e = decay(e);
    Expr* what = cast(int_lit(0, long_type, loc), char_ptr_type);
    Expr* pre = nullptr;
    const Entry* we = hook_entry(HookId::lib_exc_what);
    Type* xt = we && we->kind == EntryKind::Func ? static_cast<Func*>(we->p)->ty->params[0]->base : nullptr;
    u32 off = 0;
    if (xt && t->is_struct() && (t->sd == xt->sd || is_base_of(xt, t, &off))) {
        Var* p = new_temp(ptr(t), loc);
        pre = assign(var_ref(p, loc), addr_of(e->is_lvalue() ? e : materialize(e)));
        what = lib_call("__ftl_exc_what_of", {var_ref(p, loc)}, loc);
    } else {
        pre = cast(e, void_type);
    }
    Expr* r = lib_call(HookId::lib_term_report, {str_literal(exc_type_name(t), loc), what}, loc);
    return comma(pre, r);
}

void Parser::exc_current_body() {
    SrcLoc loc{};
    auto build = [&](Func* f, bool info) {
        if (f->body || (info && !f->referenced && !(prog_.sharded && exc_active_))) return;
        if (prog_.sharded && !exc_active_ && !f->referenced) return;
        if (!info && f->params.empty()) {
            Var* v = new_var(0, f->ty->params[0]);
            f->params.push_back(v);
            f->locals.push_back(v);
        }
        Override in_fn(fn_, f);
        Override no_check(no_exc_check_, true);
        Var* object = info ? exc_hobj_ : exc_obj_;
        Var* type = info ? exc_htype_ : exc_type_;
        auto present = [&] {
            return bin(ExprKind::Ne, int_type, cast(var_ref(object, loc), long_type), int_lit(0, long_type));
        };
        Stmt* body = mk_stmt(StmtKind::Block, loc);
        Stmt* sw = nullptr;
        if (prog_.sharded && object) {
            f->rare.own().dispatch_kind = IR::SymKind::ExcTypeId;
            if (info) {
                if (!f->rare.get().symbol) f->rare.own().symbol = arena().make<IR::LinkInfo>();
                f->rare.get().symbol->key = "__ftl_exc_type_info";
            }
            sw = mk_stmt(StmtKind::Switch, loc);
            sw->expr = cond_of({int_type, present(), var_ref(type, loc), int_lit(0, int_type)}, loc);
            sw->body = mk_stmt(StmtKind::Block, loc);
            body->list().push_back(sw);
        }
        Type* rt_ty = f->ty->base;
        const Entry* we = hook_entry(HookId::lib_exc_what);
        Type* xt = we && we->kind == EntryKind::Func ? static_cast<Func*>(we->p)->ty->params[0]->base : nullptr;
        for (usize a = 0; object && a < exc_types_.size(); ++a) {
            Type* t = exc_types_[a];
            Stmt* then = mk_stmt(StmtKind::Block, loc);
            if (info) {
                then->list().push_back(return_of(cast(addr_of(typeid_object(t, loc, prog_.sharded)), rt_ty), loc));
            } else {
                u32 off = 0;
                if (xt && t->is_struct() && (t->sd == xt->sd || is_base_of(xt, t, &off))) {
                    Expr* b = cast(bin(ExprKind::Add, long_type, cast(var_ref(object, loc), long_type), int_lit(off, long_type)), ptr(xt));
                    then->list().push_back(expr_stmt(
                        assign(deref(var_ref(f->params[0], loc), loc), lib_call(HookId::lib_exc_what, {b}, loc)), loc));
                }
                then->list().push_back(return_of(cast(decay(str_literal(exc_type_name(t), loc)), rt_ty), loc));
            }
            if (sw) {
                Stmt* arm = mk_stmt(StmtKind::Case, loc);
                arm->case_value = i64(a) + 1;
                sw->list().push_back(arm);
                sw->body->list().push_back(arm);
                sw->body->list().push_back(then);
            } else {
                Stmt* c = mk_stmt(StmtKind::If, loc);
                c->expr = bin(ExprKind::LogAnd, int_type, present(),
                              bin(ExprKind::Eq, int_type, var_ref(type, loc), int_lit(i64(a) + 1, int_type)));
                c->body = then;
                body->list().push_back(c);
            }
        }
        body->list().push_back(return_of(cast(int_lit(0, long_type, loc), rt_ty), loc));
        f->body = body;
    };
    if (const Entry* te = std_entry(interner().intern("__ftl_exc_type_info")); te && te->kind == EntryKind::Func)
        build(static_cast<Func*>(te->p), true);
    else if (prog_.sharded && exc_active_)
        build(internal_func(interner().intern("__ftl_exc_type_info"), ptr(void_type), {}), true);
    drain_lazy();
    if (const Entry* ce = hook_entry(HookId::lib_exc_current); ce && ce->kind == EntryKind::Func) {
        Func* f = static_cast<Func*>(ce->p);
        if (f->ty->params.size() == 1) build(f, false);
    }
    drain_lazy();
}

struct ThrowFilter {
    Func* point = nullptr;
    Func* terminate = nullptr;
    const Vec<u8>* catchable = nullptr;
    Vec<Expr*>* rewritten = nullptr;
    const Program* program = nullptr;
};
struct TryCalls {
    Vec<Func*> cond, handlers;
};
static void collect_calls(Expr* e, Vec<Func*>& out, const ThrowFilter& tf);
static void collect_calls(Stmt* s, Vec<Func*>& out, const ThrowFilter& tf, Vec<TryCalls>* tries = nullptr) {
    if (!s) return;
    if (tries && s->kind == StmtKind::Try) {
        usize first = out.size();
        collect_calls(s->body, out, tf, tries);
        TryCalls t;
        t.cond.assign(out.begin() + first, out.end());
        for (Stmt* c : s->clist()) collect_calls(c, t.handlers, tf, tries);
        if (Expr* x = s->try_cleanup()) collect_calls(x, t.handlers, tf);
        if (!t.handlers.empty()) tries->push_back(std::move(t));
        return;
    }
    if (s->expr) collect_calls(s->expr, out, tf);
    if (s->step_expr()) collect_calls(s->step_expr(), out, tf);
    if (s->init) collect_calls(s->init, out, tf, tries);
    if (s->body) collect_calls(s->body, out, tf, tries);
    if (Stmt* x = s->else_stmt()) collect_calls(x, out, tf, tries);
    for (Stmt* c : s->clist()) collect_calls(c, out, tf, tries);
}
static bool calls_nothing(const Expr* e) { return !e || (e->kind <= ExprKind::FuncRef && !e->a && !e->b); }
static void collect_calls(Expr* e, Vec<Func*>& out, const ThrowFilter& tf) {
    for (; e; e = e->a) {
        if (e->kind == ExprKind::Call) {
            if (tf.terminate && e->fn == tf.point && e->ival > 0 && !(*tf.catchable)[e->ival])
                e->fn = tf.terminate, tf.rewritten->push_back(e);
            Func* f = e->fn;
            while (f->link) f = f->link;
            out.push_back(f);
        } else if (e->kind == ExprKind::Syscall && asm_kind(e) == AsmOp::NakedBlob && tf.program) {
            const auto& refs = tf.program->asm_refs;
            if (auto it = refs.find(asm_arg(e)); it != refs.end())
                for (auto& ref : it->second)
                    if (Func* target = ref.fn) {
                        while (target->link) target = target->link;
                        out.push_back(target);
                    }
        } else {
            if (Expr* c = e->third()) collect_calls(c, out, tf);
            if (!calls_nothing(e->b)) collect_calls(e->b, out, tf);
            if (Stmt* s = e->body_stmt()) collect_calls(s, out, tf);
        }
        if (!Expr::has_args(e->kind)) continue;
        for (Expr* a : e->cargs())
            if (!calls_nothing(a)) collect_calls(a, out, tf);
    }
}

void Parser::finish_exceptions() {
    if (!exc_active_) return;
    for (usize k = 0, a = 0; k < static_objs_.size() || a < exc_types_.size();) {
        if (k < static_objs_.size()) {
            if (Func* d = full_dtor(static_objs_[k++].obj->ty->elem())) use(d);
        } else if (Type* t = exc_types_[a++]; t->is_owning() || (t->is_struct() && full_dtor(t))) {
            Override in_free(fn_, exc_free_);
            Override no_check(no_exc_check_, true);
            (void)destroy_any(deref(cast(var_ref(exc_free_->params[0], SrcLoc{}), ptr(t)), SrcLoc{}));
        }
        drain_lazy();
    }
    auto fnptr_conv = [&](Type* f, Type* g) {
        if (f->kind != TypeKind::Func || g->kind != TypeKind::Func || !f->nx || g->nx || f->variadic != g->variadic
            || f->params.size() != g->params.size() || !same_type(f->base, g->base))
            return false;
        for (usize i = 0; i < f->params.size(); ++i)
            if (!same_type(f->params[i], g->params[i])) return false;
        return true;
    };
    auto catches = [&](usize a, usize b) {
        Type* ta = exc_types_[a];
        Type* tb = exc_types_[b];
        bool ptrs = ta->is_ptr() && tb->is_ptr() && !tb->nullp;
        return a == b
            || (tb->is_struct() && ta->is_struct() && catchable_base(tb, ta))
            || (ptrs && ta->nullp)
            || (ta->is_ptr() && ta->nullp && tb->mem_of)
            || (ta->mem_of && tb->mem_of && !ta->is_ptr() && qual_converts(ta, tb))
            || (ptrs && !ta->nullp && qual_converts(ta, tb))
            || class_ptr_catch(ta, tb)
            || (ptrs && fnptr_conv(ta->base, tb->base));
    };
    SrcLoc loc{};
    Expr* r = int_lit(0, int_type, loc);
    Var* tv = exc_isa_->params[0];
    Var* cv = exc_isa_->params[1];
    Vec<Pair<Expr*, i64>> offset_terms;
    for (usize a = 0; a < exc_types_.size(); ++a)
        for (usize b = 0; b < exc_types_.size(); ++b) {
            if (!catches(a, b)) continue;
            Type *from = exc_types_[a], *to = exc_types_[b];
            i64 adjustment = 1;
            if (a != b && to->is_struct()) adjustment = catch_adjustment(to, from, false);
            else if (a != b && class_ptr_catch(from, to) && to->base->is_struct())
                adjustment = catch_adjustment(to->base, from->base, true);
            if (prog_.sharded) {
                prog_.matches.push_back({i32(a + 1), i32(b + 1), adjustment});
                continue;
            }
            Expr* term =
                bin(ExprKind::LogAnd, int_type,
                    bin(ExprKind::Eq, int_type, var_ref(tv, loc), symbol_lit(IR::SymKind::ExcTypeId, i64(a) + 1, int_type)),
                    bin(ExprKind::Eq, int_type, var_ref(cv, loc), symbol_lit(IR::SymKind::ExcTypeId, i64(b) + 1, int_type)));
            if (adjustment == 1) r = bin(ExprKind::LogOr, int_type, r, term);
            else offset_terms.push_back({term, adjustment});
        }
    r = cast(r, long_type);
    for (auto& [term, code] : offset_terms)
        r = cond_of({long_type, term, int_lit(code, long_type, loc), r}, loc);
    exc_isa_->body = block_of({return_of(r, loc)}, loc);
    {
        Override in_end(fn_, exc_end_);
        Override no_check(no_exc_check_, true);
        Stmt* b = mk_stmt(StmtKind::Block, loc);
        Var* rec = exc_end_->params[0];
        Expr* obj = index(var_ref(rec, loc), int_lit(0, long_type), loc);
        Expr* ty = index(var_ref(rec, loc), int_lit(1, long_type), loc);
        b->list().push_back(expr_stmt(exc_unref(obj, ty, loc), loc));
        {
            Stmt* s = mk_stmt(StmtKind::If, loc);
            s->expr = bin(ExprKind::Eq, int_type, var_ref(exc_active_, loc), int_lit(0, int_type));
            Stmt* then = mk_stmt(StmtKind::Block, loc);
            then->list().push_back(expr_stmt(
                assign(var_ref(exc_obj_, loc), cast(index(var_ref(rec, loc), int_lit(2, long_type), loc), ptr(void_type))), loc));
            then->list().push_back(expr_stmt(
                assign(var_ref(exc_type_, loc), cast(index(var_ref(rec, loc), int_lit(3, long_type), loc), int_type)), loc));
            then->list().push_back(expr_stmt(
                assign(var_ref(exc_active_, loc), cast(index(var_ref(rec, loc), int_lit(4, long_type), loc), int_type)), loc));
            s->body = then;
            b->list().push_back(s);
        }
        {
            Expr* idx5 = index(var_ref(rec, loc), int_lit(5, long_type), loc);
            Expr* idx6 = index(var_ref(rec, loc), int_lit(6, long_type), loc);
            b->list().push_back(expr_stmt(assign(var_ref(exc_hobj_, loc), cast(idx5, ptr(void_type))), loc));
            b->list().push_back(expr_stmt(assign(var_ref(exc_htype_, loc), cast(idx6, int_type)), loc));
        }
        exc_end_->body = b;
        fn_ = exc_free_;
        Stmt* fb = mk_stmt(StmtKind::Block, loc);
        Expr* fobj = var_ref(exc_free_->params[0], loc);
        Expr* fty = var_ref(exc_free_->params[1], loc);
        Stmt* sw = nullptr;
        auto release = [&](Expr* size) {
            return expr_stmt(rt_call("free", {cast(bin(ExprKind::Sub, long_type, fobj, size), ptr(void_type))}, loc), loc);
        };
        if (prog_.sharded) {
            exc_free_->rare.own().dispatch_kind = IR::SymKind::ExcTypeId;
            sw = mk_stmt(StmtKind::Switch, loc);
            sw->expr = fty;
            sw->body = mk_stmt(StmtKind::Block, loc);
            fb->list().push_back(sw);
        }
        for (usize a = 0; a < exc_types_.size(); ++a) {
            Type* t = exc_types_[a];
            bool dtor = t->is_owning() || (t->is_struct() && full_dtor(t));
            if (sw && (dtor || exc_header_size(t) != 16)) {
                Stmt* cs = mk_stmt(StmtKind::Case, loc);
                cs->case_value = i64(a) + 1;
                sw->list().push_back(cs);
                auto& list = sw->body->list();
                list.push_back(cs);
                if (dtor) list.push_back(expr_stmt(destroy_any(deref(cast(fobj, ptr(t)), loc)), loc));
                list.push_back(release(int_lit(exc_header_size(t), long_type)));
                list.push_back(return_of(nullptr, loc));
            }
            if (sw || !dtor) continue;
            Stmt* c = mk_stmt(StmtKind::If, loc);
            c->expr = bin(ExprKind::Eq, int_type, fty, symbol_lit(IR::SymKind::ExcTypeId, i64(a) + 1, long_type));
            c->body = expr_stmt(destroy_any(deref(cast(fobj, ptr(t)), loc)), loc);
            fb->list().push_back(c);
        }
        Expr* hs = int_lit(16, long_type);
        for (usize a = 0; a < exc_types_.size(); ++a) {
            if (sw || exc_header_size(exc_types_[a]) == 16) continue;
            hs = cond_of({long_type, bin(ExprKind::Eq, int_type, fty, symbol_lit(IR::SymKind::ExcTypeId, i64(a) + 1, long_type)),
                int_lit(exc_header_size(exc_types_[a]), long_type), hs}, loc);
        }
        fb->list().push_back(release(hs));
        exc_free_->body = fb;
    }
    Vec<u8> catchable(exc_types_.size() + 1, 1);
    Vec<Expr*> rewritten;
    ThrowFilter tf;
    if (prog_.sharded)
        for (Func* f : prog_.funcs)
            if (((!f->body && !f->link && !f->runtime) ||
                 f->rare.get().dispatch_kind != IR::SymKind::None || f == global_init_ || f == tls_lazy_)
                && !f->is_noexcept && !f->strict_noexcept)
                f->may_throw = f->exc_checks = true;
    if (!prog_.sharded && prog_.uncaught && !catch_all_ && !has_coro_) {
        for (usize a = 0; a < exc_types_.size(); ++a) {
            catchable[a + 1] =
                any_of(caught_types_, [&](int c) { return catches(a, usize(c) - 1); });
        }
        tf = {throw_point_, prog_.uncaught, &catchable, &rewritten};
    }
    if (has_coro_) {
        u32 co_destroy = interner().intern("__ftl_co_destroy");
        for (Func* f : prog_.funcs) {
            f->strict_noexcept = false;
            if (f->name == co_destroy && !f->body) f->exc_checks = true;
        }
    }
    Vec<Pair<Func*, Vec<Func*>>> graph;
    Vec<Pair<u32, Vec<TryCalls>>> tries;
    auto collect = [&](u32 i, ThrowFilter filter) {
        Vec<TryCalls> t;
        filter.program = &prog_;
        collect_calls(graph[i].first->body, graph[i].second, filter, has_coro_ ? nullptr : &t);
        if (!t.empty()) tries.push_back({i, std::move(t)});
    };
    for (Func* f : prog_.funcs)
        if (f->body && !f->may_throw) {
            graph.push_back({f, {}});
            collect(u32(graph.size() - 1), tf);
        }
    UnorderedMap<Func*, Vec<u32>> callers;
    auto add_callers = [&](u32 i) {
        for (Func* c : graph[i].second)
            if (Vec<u32>& v = callers[c]; v.empty() || v.back() != i) v.push_back(i);
    };
    for (u32 i = 0; i < graph.size(); ++i) add_callers(i);
    if (!rewritten.empty()) {
        UnorderedSet<Func*> seen;
        Vec<Func*> work;
        for (auto& [f, calls] : graph)
            if (contains(calls, tf.terminate)) seen.insert(f), work.push_back(f);
        bool barrier = false;
        while (!work.empty() && !barrier) {
            Func* c = work.back();
            work.pop_back();
            if (c->strict_noexcept && !c->runtime) barrier = true;
            else if (auto it = callers.find(c); it != callers.end())
                for (u32 i : it->second)
                    if (seen.insert(graph[i].first).second) work.push_back(graph[i].first);
        }
        if (barrier) {
            for (Expr* e : rewritten) e->fn = throw_point_;
            prog_.has_handlers = true;
            callers.clear();
            tries.clear();
            for (u32 i = 0; i < graph.size(); ++i) {
                graph[i].second.clear();
                collect(i, ThrowFilter{});
                add_callers(i);
            }
        }
    }
    auto spread = [&](bool Func::*flag, auto seed, auto stop) {
        Vec<Func*> work;
        for (auto& [c, _] : callers)
            if (seed(c)) work.push_back(c);
        while (!work.empty()) {
            Func* c = work.back();
            work.pop_back();
            if (auto it = callers.find(c); it != callers.end())
                for (u32 i : it->second)
                    if (Func* f = graph[i].first; !(f->*flag) && !stop(f)) {
                        f->*flag = true;
                        work.push_back(f);
                    }
        }
    };
    auto any_throws = [](const Vec<Func*>& v) { return any_of(v, [](Func* c) { return c->may_throw; }); };
    for (bool again = true; again;) {
        spread(&Func::may_throw, [](Func* c) { return c->may_throw; }, [](Func* f) { return f->strict_noexcept; });
        again = false;
        for (auto& [i, ts] : tries)
            if (Func* f = graph[i].first; !f->may_throw && !f->strict_noexcept)
                for (const TryCalls& t : ts)
                    if (any_throws(t.handlers) && any_throws(t.cond)) {
                        f->may_throw = again = true;
                        break;
                    }
    }
    for (auto& [i, ts] : tries) {
        for (const TryCalls& t : ts) graph[i].second.insert(graph[i].second.end(), t.handlers.begin(), t.handlers.end());
        add_callers(i);
    }
    spread(&Func::exc_checks, [](Func* c) { return c->may_throw || c->exc_checks; },
           [](Func* f) { return f->may_throw; });
    for (Func* f : prog_.funcs)
        if (Func* t = f->link) {
            while (t->link) t = t->link;
            f->may_throw |= t->may_throw;
            f->exc_checks |= t->exc_checks;
        }
}

}
}
