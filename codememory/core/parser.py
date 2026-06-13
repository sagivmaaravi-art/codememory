"""Source parsing -> CodeNodes + structural relations.

Default backends (zero extra deps):
  * PythonParser  — full ast-based extraction: functions, classes, calls, imports
  * FallbackParser — file-level node + head snippet for other code/text files

Optional (``pip install codememory[treesitter]``):
  * TreeSitterParser — function/class extraction for JS/TS/Go/Rust/Java via
    tree-sitter-language-pack. Guarded import; never required.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

from ..models import CodeNode, NodeKind, make_id
from ..utils.helpers import truncate


@dataclass
class ParseResult:
    nodes: list[CodeNode] = field(default_factory=list)
    contains: list[tuple[str, str]] = field(default_factory=list)   # (parent_id, child_id)
    calls: list[tuple[str, str]] = field(default_factory=list)      # (caller_id, callee_name)
    imports: list[tuple[str, str]] = field(default_factory=list)    # (file_id, module_top)

    def merge(self, other: "ParseResult") -> None:
        self.nodes += other.nodes
        self.contains += other.contains
        self.calls += other.calls
        self.imports += other.imports


def file_node_id(rel_path: str) -> str:
    return make_id("file", rel_path)


class PythonParser:
    language = "python"
    extensions = {".py"}

    def __init__(self, snippet_chars: int = 1500) -> None:
        self.snippet_chars = snippet_chars

    def parse(self, source: str, rel_path: str) -> ParseResult:
        result = ParseResult()
        fid = file_node_id(rel_path)
        lines = source.splitlines()
        file_node = CodeNode(
            id=fid, kind=NodeKind.FILE, name=Path(rel_path).name, path=rel_path,
            language=self.language, start_line=1, end_line=max(1, len(lines)),
            snippet=truncate(source, self.snippet_chars),
        )
        result.nodes.append(file_node)
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return result  # graceful degradation: file-level node only
        file_node.docstring = ast.get_docstring(tree) or ""
        visitor = _Visitor(self, rel_path, fid, lines, result)
        visitor.visit(tree)
        return result

    def _segment(self, lines: list[str], start: int, end: int) -> str:
        return truncate("\n".join(lines[start - 1 : end]), self.snippet_chars)


class _Visitor(ast.NodeVisitor):
    def __init__(self, parser: PythonParser, rel: str, fid: str,
                 lines: list[str], result: ParseResult) -> None:
        self.p, self.rel, self.lines, self.result = parser, rel, lines, result
        self.stack: list[tuple[str, str]] = [(fid, "")]  # (node_id, qualname)

    # -- definitions -----------------------------------------------------
    def _def(self, node: ast.AST, name: str, kind: NodeKind, signature: str) -> None:
        parent_id, parent_qual = self.stack[-1]
        qual = f"{parent_qual}.{name}" if parent_qual else name
        nid = make_id(kind.value, self.rel, qual)
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        self.result.nodes.append(CodeNode(
            id=nid, kind=kind, name=qual, path=self.rel,
            start_line=node.lineno, end_line=end, signature=signature,
            docstring=ast.get_docstring(node) or "",
            snippet=self.p._segment(self.lines, node.lineno, end),
        ))
        self.result.contains.append((parent_id, nid))
        self.stack.append((nid, qual))
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        args = ", ".join(a.arg for a in node.args.args)
        self._def(node, node.name, NodeKind.FUNCTION, f"def {node.name}({args})")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        args = ", ".join(a.arg for a in node.args.args)
        self._def(node, node.name, NodeKind.FUNCTION, f"async def {node.name}({args})")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = ", ".join(ast.unparse(b) for b in node.bases) if node.bases else ""
        self._def(node, node.name, NodeKind.CLASS, f"class {node.name}({bases})")

    # -- relations -------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        name = _callee_name(node.func)
        if name:
            self.result.calls.append((self.stack[-1][0], name))
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        fid = self.stack[0][0]
        for alias in node.names:
            self.result.imports.append((fid, alias.name.split(".")[0]))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            self.result.imports.append((self.stack[0][0], node.module.split(".")[0]))


def _callee_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


class FallbackParser:
    """File-level node for non-Python sources so they still join vector search."""
    language = "text"

    def __init__(self, snippet_chars: int = 1500) -> None:
        self.snippet_chars = snippet_chars

    def parse(self, source: str, rel_path: str) -> ParseResult:
        result = ParseResult()
        lang = Path(rel_path).suffix.lstrip(".") or "text"
        result.nodes.append(CodeNode(
            id=file_node_id(rel_path), kind=NodeKind.FILE,
            name=Path(rel_path).name, path=rel_path, language=lang,
            start_line=1, end_line=max(1, source.count("\n") + 1),
            snippet=truncate(source, self.snippet_chars),
        ))
        return result


# --------------------------------------------------------------------------
# Optional tree-sitter backend (experimental; requires [treesitter] extra)
# --------------------------------------------------------------------------
_TS_LANGS = {".js": "javascript", ".jsx": "javascript", ".ts": "typescript",
             ".tsx": "tsx", ".go": "go", ".rs": "rust", ".java": "java"}
_TS_DEF_TYPES = {
    "function_definition", "function_declaration", "method_definition",
    "method_declaration", "function_item",
}
_TS_CLASS_TYPES = {"class_definition", "class_declaration", "struct_item", "impl_item"}


class TreeSitterParser:  # pragma: no cover - exercised only with extra installed
    def __init__(self, ext: str, snippet_chars: int = 1500) -> None:
        from tree_sitter_language_pack import get_parser  # type: ignore
        self.language = _TS_LANGS[ext]
        self._parser = get_parser(self.language)
        self.snippet_chars = snippet_chars

    def parse(self, source: str, rel_path: str) -> ParseResult:
        result = FallbackParser(self.snippet_chars).parse(source, rel_path)
        result.nodes[0].language = self.language
        fid = result.nodes[0].id
        try:
            tree = self._parser.parse(source.encode("utf-8"))
        except Exception:
            return result
        src_bytes = source.encode("utf-8")
        stack = [tree.root_node]
        while stack:
            node = stack.pop()
            stack.extend(node.children)
            kind = (NodeKind.FUNCTION if node.type in _TS_DEF_TYPES
                    else NodeKind.CLASS if node.type in _TS_CLASS_TYPES else None)
            if kind is None:
                continue
            name_node = node.child_by_field_name("name")
            name = (src_bytes[name_node.start_byte:name_node.end_byte].decode("utf-8", "replace")
                    if name_node else f"anon_{node.start_point[0] + 1}")
            nid = make_id(kind.value, rel_path, f"{name}:{node.start_point[0] + 1}")
            result.nodes.append(CodeNode(
                id=nid, kind=kind, name=name, path=rel_path, language=self.language,
                start_line=node.start_point[0] + 1, end_line=node.end_point[0] + 1,
                snippet=truncate(
                    src_bytes[node.start_byte:node.end_byte].decode("utf-8", "replace"),
                    self.snippet_chars),
            ))
            result.contains.append((fid, nid))
        return result


def get_parser_for(ext: str, snippet_chars: int = 1500):
    if ext == ".py":
        return PythonParser(snippet_chars)
    if ext in _TS_LANGS:
        try:
            return TreeSitterParser(ext, snippet_chars)
        except Exception:
            pass
    return FallbackParser(snippet_chars)
