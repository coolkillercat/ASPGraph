from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from API_wrapper import ProvMeta


@dataclass
class _FunctionContext:
    name: str
    cell_index: int
    lineno: int
    node: ast.FunctionDef = field(repr=False, compare=False)


@dataclass
class CallSite:
    cell_index: int
    call_index: int
    app: str
    api: str
    node: ast.Call
    param_exprs: Dict[str, ast.AST]
    positional_exprs: List[ast.AST]
    positional_assignments: Dict[str, ast.AST] = field(default_factory=dict)
    function_context: Optional[_FunctionContext] = None


def annotate_edges(cells: Sequence[str], edges: List[Dict[str, object]]) -> None:
    """Populate bridge_var_names and bridge_snippets for each recorded edge."""
    parsed_cells = [ast.parse(cell, mode="exec") for cell in cells]
    call_sites = _collect_call_sites(parsed_cells)
    call_site_index = _group_call_sites(call_sites)
    missing_call_site = 0
    missing_param = 0
    missing_src_meta = 0
    empty_seed = 0
    annotated = 0
    total = 0

    function_call_cache: Dict[Tuple[int, int, str], List[Tuple[int, ast.Call]]] = {}

    for edge in edges:
        total += 1
        dst = edge.get("dst", {})
        call_id = dst.get("call_id")
        param_name = dst.get("param")
        src_meta = edge.get("src_meta")

        if not isinstance(param_name, str):
            missing_param += 1
            continue
        if not _is_prov_meta_like(src_meta):
            missing_src_meta += 1
            continue

        call_site = _select_call_site(
            grouped_index=call_site_index,
            app=dst.get("app"),
            api=dst.get("api"),
            param=param_name,
            call_id=dst.get("call_id"),
            cell_index=edge.get("cell_index"),
        )
        if call_site is None:
            missing_call_site += 1
            continue

        arg_expr = call_site.param_exprs.get(param_name)
        if arg_expr is None:
            arg_expr = call_site.positional_assignments.get(param_name)
        if arg_expr is None:
            next_index = len(call_site.positional_assignments)
            if next_index < len(call_site.positional_exprs):
                expr = call_site.positional_exprs[next_index]
                call_site.positional_assignments[param_name] = expr
                arg_expr = expr
        if arg_expr is None:
            missing_param += 1
            continue

        seed_vars = _names_in_expr(arg_expr)
        if not seed_vars:
            edge["bridge_var_names"] = []
            edge["bridge_snippets"] = []
            empty_seed += 1
            continue

        records = _backward_slice(
            var_names=seed_vars,
            call_site=call_site,
            parsed_cells=parsed_cells,
            cells=cells,
            function_call_cache=function_call_cache,
        )

        if not records:
            edge["bridge_var_names"] = sorted(seed_vars)
            edge["bridge_snippets"] = []
            continue

        ordered_records = sorted(records, key=lambda rec: (rec.cell_index, rec.node.lineno))
        snippets: List[str] = []
        var_names: Set[str] = set()

        for rec in ordered_records:
            snippet = ast.get_source_segment(cells[rec.cell_index], rec.node)
            if snippet is None:
                snippet = ast.unparse(rec.node) if hasattr(ast, "unparse") else ""
            snippet = snippet.strip()
            if snippet and snippet not in snippets:
                snippets.append(snippet)
            var_names.add(rec.var_name)

        edge["bridge_var_names"] = sorted(var_names)
        edge["bridge_snippets"] = snippets
        annotated += 1

    print(
        f"[static_analyser] total={total} call_sites={len(call_sites)} "
        f"missing_call_site={missing_call_site} missing_param={missing_param} "
        f"missing_src_meta={missing_src_meta} empty_seed={empty_seed} annotated={annotated}"
    )


@dataclass(frozen=True)
class _SliceRecord:
    var_name: str
    cell_index: int
    node: ast.AST


def _collect_call_sites(parsed_cells: Sequence[ast.AST]) -> List[CallSite]:
    call_sites: List[CallSite] = []
    next_index = 0

    for cell_index, tree in enumerate(parsed_cells):
        collector = _CallCollector(cell_index=cell_index, start_index=next_index)
        collector.visit(tree)
        call_sites.extend(collector.results)
        next_index += collector.matched

    return call_sites


def _group_call_sites(call_sites: Sequence[CallSite]) -> Dict[Tuple[str, str], List[CallSite]]:
    grouped: Dict[Tuple[str, str], List[CallSite]] = defaultdict(list)
    for site in call_sites:
        grouped[(site.app, site.api)].append(site)

    for candidates in grouped.values():
        candidates.sort(key=lambda site: site.call_index)

    return grouped


def _select_call_site(
    grouped_index: Dict[Tuple[str, str], List[CallSite]],
    app: Optional[str],
    api: Optional[str],
    param: str,
    call_id: Optional[int],
    cell_index: Optional[int] = None,
) -> Optional[CallSite]:
    if not isinstance(app, str) or not isinstance(api, str):
        return None

    candidates = grouped_index.get((app, api))
    if not candidates:
        return None

    scoped_candidates: List[CallSite] | None = None
    if isinstance(cell_index, int):
        scoped = [site for site in candidates if site.cell_index == cell_index]
        if scoped:
            scoped_candidates = scoped

    search_space = scoped_candidates or candidates

    param_matches = [site for site in search_space if param in site.param_exprs]
    if param_matches:
        return min(param_matches, key=lambda site: _call_site_distance(site, call_id))

    if search_space is not candidates:
        fallback_param_matches = [site for site in candidates if param in site.param_exprs]
        if fallback_param_matches:
            return min(fallback_param_matches, key=lambda site: _call_site_distance(site, call_id))
        if scoped_candidates:
            return min(scoped_candidates, key=lambda site: _call_site_distance(site, call_id))

    return min(candidates, key=lambda site: _call_site_distance(site, call_id))


def _call_site_distance(site: CallSite, call_id: Optional[int]) -> int:
    if isinstance(call_id, int):
        return abs(site.call_index - call_id)
    return site.call_index


class _CallCollector(ast.NodeVisitor):
    def __init__(self, cell_index: int, start_index: int) -> None:
        self.cell_index = cell_index
        self.current_index = start_index
        self.results: List[CallSite] = []
        self.matched = 0
        self._function_stack: List[_FunctionContext] = []

    def visit_Call(self, node: ast.Call) -> None:
        app_api = _extract_app_api(node.func)
        if app_api is not None:
            app, api = app_api
            param_exprs, positional_exprs = _collect_param_exprs(node)
            self.results.append(
                CallSite(
                    cell_index=self.cell_index,
                    call_index=self.current_index,
                    app=app,
                    api=api,
                    node=node,
                    param_exprs=param_exprs,
                    positional_exprs=positional_exprs,
                    function_context=self._function_stack[-1] if self._function_stack else None,
                )
            )
            self.current_index += 1
            self.matched += 1

        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        context = _FunctionContext(
            name=node.name,
            cell_index=self.cell_index,
            lineno=node.lineno,
            node=node,
        )
        self._function_stack.append(context)
        self.generic_visit(node)
        self._function_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        context = _FunctionContext(
            name=node.name,
            cell_index=self.cell_index,
            lineno=node.lineno,
            node=node,
        )
        self._function_stack.append(context)
        self.generic_visit(node)
        self._function_stack.pop()


def _extract_app_api(func: ast.AST) -> Optional[Tuple[str, str]]:
    if not isinstance(func, ast.Attribute):
        return None
    api = func.attr
    value = func.value

    if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name) and value.value.id == "apis":
        app = value.attr
        return app, api

    return None


def _collect_param_exprs(node: ast.Call) -> Tuple[Dict[str, ast.AST], List[ast.AST]]:
    mapping: Dict[str, ast.AST] = {}
    positional: List[ast.AST] = []
    for index, arg in enumerate(node.args):
        positional.append(arg)
        mapping[f"arg[{index}]"] = arg
    for keyword in node.keywords:
        if keyword.arg is None:
            continue
        mapping[keyword.arg] = keyword.value
    return mapping, positional


def _names_in_expr(expr: ast.AST) -> Set[str]:
    class NameCollector(ast.NodeVisitor):
        def __init__(self) -> None:
            self.names: Set[str] = set()

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load):
                self.names.add(node.id)

        def _visit_comprehension_generators(self, generators: Sequence[ast.comprehension]) -> None:
            for generator in generators:
                self.visit(generator.iter)
                for if_expr in generator.ifs:
                    self.visit(if_expr)

        def visit_ListComp(self, node: ast.ListComp) -> None:
            self._visit_comprehension_generators(node.generators)
            self.visit(node.elt)

        visit_SetComp = visit_ListComp

        def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
            self._visit_comprehension_generators(node.generators)
            self.visit(node.elt)

        def visit_DictComp(self, node: ast.DictComp) -> None:
            self._visit_comprehension_generators(node.generators)
            self.visit(node.key)
            self.visit(node.value)

    collector = NameCollector()
    collector.visit(expr)
    return collector.names


def _backward_slice(
    var_names: Set[str],
    call_site: CallSite,
    parsed_cells: Sequence[ast.AST],
    cells: Sequence[str],
    *,
    function_call_cache: Dict[Tuple[int, int, str], List[Tuple[int, ast.Call]]],
) -> List[_SliceRecord]:
    worklist = list(var_names)
    visited: Set[str] = set()
    results: List[_SliceRecord] = []

    call_lineno = call_site.node.lineno

    while worklist:
        var = worklist.pop()
        if var in visited:
            continue
        visited.add(var)

        assignment = _find_assignment(
            var_name=var,
            call_site=call_site,
            parsed_cells=parsed_cells,
            call_lineno=call_lineno,
        )
        if assignment is None:
            param_resolution = _resolve_function_param_sources(
                var_name=var,
                call_site=call_site,
                parsed_cells=parsed_cells,
                function_call_cache=function_call_cache,
            )
            if param_resolution is None:
                continue

            param_records, new_names = param_resolution
            results.extend(param_records)
            for name in new_names:
                if name not in visited:
                    worklist.append(name)
            continue

        cell_index, node = assignment
        results.append(_SliceRecord(var_name=var, cell_index=cell_index, node=node))

        rhs_expr = _extract_rhs(node)
        if rhs_expr is not None:
            for name in _names_in_expr(rhs_expr):
                if name not in visited:
                    worklist.append(name)

    return results


def _find_assignment(
    var_name: str,
    call_site: CallSite,
    parsed_cells: Sequence[ast.AST],
    call_lineno: int,
) -> Optional[Tuple[int, ast.AST]]:
    for cell_index in range(call_site.cell_index, -1, -1):
        tree = parsed_cells[cell_index]
        limit = call_lineno if cell_index == call_site.cell_index else float("inf")
        candidate: Optional[ast.AST] = None
        candidate_lineno: int = -1

        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
                lineno = getattr(node, "lineno", -1)
                if lineno < 0 or lineno >= limit:
                    continue

                targets = _assignment_targets(node)
                if var_name not in targets:
                    continue

                if lineno > candidate_lineno:
                    candidate = node
                    candidate_lineno = lineno

        if candidate is not None:
            return cell_index, candidate

    return None


def _resolve_function_param_sources(
    *,
    var_name: str,
    call_site: CallSite,
    parsed_cells: Sequence[ast.AST],
    function_call_cache: Dict[Tuple[int, int, str], List[Tuple[int, ast.Call]]],
) -> Optional[Tuple[List[_SliceRecord], Set[str]]]:
    context = call_site.function_context
    if context is None:
        return None

    if not _function_has_parameter(context.node, var_name):
        return None

    cache_key = (context.cell_index, context.lineno, context.name)
    call_nodes = function_call_cache.get(cache_key)
    if call_nodes is None:
        call_nodes = _collect_function_calls(context, parsed_cells)
        function_call_cache[cache_key] = call_nodes

    if not call_nodes:
        return None

    positional_params = _function_positional_params(context.node)
    records: List[_SliceRecord] = []
    propagated_names: Set[str] = set()
    seen_call_sites: Set[Tuple[int, int, int]] = set()

    for cell_index, call_node in call_nodes:
        arg_expr = _match_call_argument(call_node, context.node, var_name, positional_params)
        if arg_expr is None:
            continue

        signature = (cell_index, getattr(call_node, "lineno", -1), getattr(call_node, "col_offset", -1))
        if signature in seen_call_sites:
            continue
        seen_call_sites.add(signature)

        records.append(_SliceRecord(var_name=var_name, cell_index=cell_index, node=call_node))
        propagated_names.update(_names_in_expr(arg_expr))

    if not records:
        return None

    propagated_names.discard(var_name)
    return records, propagated_names


def _assignment_targets(node: ast.AST) -> Set[str]:
    targets: Set[str] = set()

    def add_target(target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            targets.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                add_target(elt)

    if isinstance(node, ast.Assign):
        for target in node.targets:
            add_target(target)
    elif isinstance(node, ast.AnnAssign):
        add_target(node.target)
    elif isinstance(node, ast.AugAssign):
        add_target(node.target)
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        add_target(node.target)

    return targets


def _extract_rhs(node: ast.AST) -> Optional[ast.AST]:
    if isinstance(node, ast.Assign):
        return node.value
    if isinstance(node, ast.AnnAssign):
        return node.value
    if isinstance(node, ast.AugAssign):
        return ast.BinOp(left=node.target, op=node.op, right=node.value)
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return node.iter
    return None


def _is_prov_meta_like(value: object) -> bool:
    if isinstance(value, ProvMeta):
        return True
    if value is None:
        return False
    required_attrs = ("app", "api", "call_id", "path")
    return all(hasattr(value, attr) for attr in required_attrs)


__all__ = ["annotate_edges", "CallSite"]


def _function_has_parameter(func: ast.FunctionDef, name: str) -> bool:
    for arg in (*func.args.posonlyargs, *func.args.args, *func.args.kwonlyargs):
        if arg.arg == name:
            return True
    if func.args.vararg and func.args.vararg.arg == name:
        return True
    if func.args.kwarg and func.args.kwarg.arg == name:
        return True
    return False


def _function_positional_params(func: ast.FunctionDef) -> List[str]:
    return [arg.arg for arg in (*func.args.posonlyargs, *func.args.args)]


def _match_call_argument(
    call_node: ast.Call,
    func: ast.FunctionDef,
    param_name: str,
    positional_params: Sequence[str],
) -> Optional[ast.AST]:
    for keyword in call_node.keywords:
        if keyword.arg == param_name:
            return keyword.value

    try:
        index = positional_params.index(param_name)
    except ValueError:
        return None

    if index < len(call_node.args):
        return call_node.args[index]
    return None


def _collect_function_calls(
    context: _FunctionContext,
    parsed_cells: Sequence[ast.AST],
) -> List[Tuple[int, ast.Call]]:
    calls: List[Tuple[int, ast.Call]] = []
    for cell_index in range(context.cell_index, len(parsed_cells)):
        tree = parsed_cells[cell_index]
        finder = _FunctionCallFinder(
            target_name=context.name,
            skip_node=context.node if cell_index == context.cell_index else None,
        )
        finder.visit(tree)
        for call in finder.matches:
            calls.append((cell_index, call))
    return calls


class _FunctionCallFinder(ast.NodeVisitor):
    def __init__(self, *, target_name: str, skip_node: Optional[ast.FunctionDef]) -> None:
        self.target_name = target_name
        self.skip_node = skip_node
        self.matches: List[ast.Call] = []

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id == self.target_name:
            self.matches.append(node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if self.skip_node is not None and node is self.skip_node:
            return
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if self.skip_node is not None and node is self.skip_node:
            return
        self.generic_visit(node)

