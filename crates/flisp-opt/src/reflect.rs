use flisp_ir::{BindingId, TypedExpr, TypedExprKind as Kind};

/// Preorder traversal with early exit. Binding IDs are lexical identities,
/// including the lookup IDs used when a closure reifies an environment.
pub(super) fn any_expr(expr: &TypedExpr, test: &mut impl FnMut(&TypedExpr) -> bool) -> bool {
    if test(expr) {
        return true;
    }
    let mut child = |expr: &TypedExpr| any_expr(expr, test);
    match &expr.kind {
        Kind::Lit(_) | Kind::Var { .. } | Kind::CaptureEnv { .. } => false,
        Kind::Fn { body, .. } | Kind::Vau { body, .. } | Kind::WithDelimiter { body }
        | Kind::WithTaskScope { body, .. } | Kind::Raise(body) | Kind::CallCC { func: body }
        | Kind::Expect { value: body, .. } | Kind::TryCast { value: body, .. } => child(body),
        Kind::App { callee, args } => child(callee) || args.iter().any(child),
        Kind::Intrinsic { args, .. } | Kind::Begin(args) | Kind::MakeRecord { fields: args, .. }
        | Kind::MakeVariant { fields: args, .. } => args.iter().any(child),
        Kind::If { cond, then_branch, else_branch } => {
            child(cond) || child(then_branch) || child(else_branch)
        }
        Kind::Let { init, body, .. } | Kind::Try { body, handler: init, .. }
        | Kind::WithScratch { len: init, body, .. } => child(init) || child(body),
        Kind::LetRec { bindings, body } => bindings.iter().any(|entry| child(&entry.3)) || child(body),
        Kind::FieldGet { target, .. } => child(target),
        Kind::FieldSet { target, value, .. } => child(target) || child(value),
        Kind::Match { scrutinee, arms } => child(scrutinee) || arms.iter().any(|arm| {
            arm.guard.as_ref().is_some_and(&mut child) || child(&arm.body)
        }),
        Kind::WithExtent { enter, body, exit, .. } => child(enter) || child(body) || child(exit),
        Kind::Operate { operative, env, .. } => child(operative) || child(env),
    }
}

pub(super) fn mentions_binding(
    expr: &TypedExpr,
    mut contains: impl FnMut(BindingId) -> bool,
) -> bool {
    any_expr(expr, &mut |node| match &node.kind {
        Kind::Var { id, .. } => contains(*id),
        Kind::CaptureEnv { bindings } => bindings.iter().any(|binding| contains(binding.lookup_id)),
        _ => false,
    })
}

pub(super) fn has_polymorphism(expr: &TypedExpr) -> bool {
    any_expr(expr, &mut |node| {
        node.ty.has_generic_or_var() || match &node.kind {
            Kind::Var { type_args, .. } | Kind::Intrinsic { type_args, .. }
            | Kind::MakeRecord { type_args, .. } | Kind::MakeVariant { type_args, .. } => {
                type_args.iter().any(flisp_ir::Type::has_generic_or_var)
            }
            Kind::Let { generic_params, .. } => !generic_params.is_empty(),
            Kind::Try { err_ty, .. } | Kind::WithScratch { elem_ty: err_ty, .. }
            | Kind::TryCast { target_ty: err_ty, .. } | Kind::Expect { target_ty: err_ty, .. } => {
                err_ty.has_generic_or_var()
            }
            Kind::CaptureEnv { bindings } => bindings.iter().any(|entry| entry.ty.has_generic_or_var()),
            _ => false,
        }
    })
}
