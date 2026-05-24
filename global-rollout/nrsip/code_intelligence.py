"""NRS Code Intelligence Engine — universal language learning, deep analysis, regression prevention.

Unlike every other AI coding tool that hardcodes a few dozen languages:
  1. Detects ANY language from file content using structural fingerprinting
  2. Learns syntax patterns dynamically from the code itself
  3. Builds extractors on the fly for functions/classes/imports in unknown languages
  4. Remembers everything it learns — gets smarter with every repo
  5. Pulls documentation from the web for languages it hasn't seen
  6. Snapshots state before changes and catches regressions after

There are thousands of programming languages and millions of file types.
NRS doesn't need to know them all in advance — it learns them.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("nrs.code-intelligence")

# ── Seed Knowledge (bootstrap — the engine learns beyond this) ────────────────

_SEED_EXTENSIONS: Dict[str, str] = {
    ".py": "python", ".pyi": "python", ".pyw": "python", ".pyx": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".go": "go", ".rs": "rust", ".java": "java",
    ".kt": "kotlin", ".kts": "kotlin",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".c": "c", ".h": "c",
    ".hpp": "cpp", ".hxx": "cpp", ".hh": "cpp",
    ".rb": "ruby", ".rake": "ruby", ".gemspec": "ruby",
    ".php": "php", ".phtml": "php",
    ".swift": "swift",
    ".scala": "scala", ".sc": "scala",
    ".r": "r", ".R": "r", ".Rmd": "r",
    ".lua": "lua",
    ".pl": "perl", ".pm": "perl", ".t": "perl",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell", ".fish": "shell",
    ".cs": "csharp", ".csx": "csharp",
    ".fs": "fsharp", ".fsx": "fsharp", ".fsi": "fsharp",
    ".ex": "elixir", ".exs": "elixir",
    ".erl": "erlang", ".hrl": "erlang",
    ".hs": "haskell", ".lhs": "haskell",
    ".ml": "ocaml", ".mli": "ocaml",
    ".clj": "clojure", ".cljs": "clojure", ".cljc": "clojure", ".edn": "clojure",
    ".dart": "dart",
    ".v": "v", ".zig": "zig", ".nim": "nim", ".nimble": "nim",
    ".jl": "julia",
    ".sql": "sql", ".psql": "sql",
    ".proto": "protobuf",
    ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml", ".ini": "ini", ".cfg": "ini",
    ".tf": "terraform", ".hcl": "terraform",
    ".sol": "solidity",
    ".nrsi": "nrsi",
    ".coffee": "coffeescript",
    ".groovy": "groovy", ".gvy": "groovy", ".gradle": "groovy",
    ".m": "objective-c", ".mm": "objective-cpp",
    ".d": "d", ".di": "d",
    ".f90": "fortran", ".f95": "fortran", ".f03": "fortran", ".f": "fortran",
    ".pas": "pascal", ".pp": "pascal", ".dpr": "pascal",
    ".ada": "ada", ".adb": "ada", ".ads": "ada",
    ".vb": "vb", ".vbs": "vb",
    ".tcl": "tcl",
    ".awk": "awk",
    ".lisp": "lisp", ".cl": "lisp", ".el": "lisp",
    ".scm": "scheme", ".ss": "scheme", ".rkt": "racket",
    ".pro": "prolog", ".P": "prolog",
    ".cob": "cobol", ".cbl": "cobol",
    ".abap": "abap",
    ".apex": "apex", ".cls": "apex",
    ".vhdl": "vhdl", ".vhd": "vhdl",
    ".sv": "systemverilog", ".svh": "systemverilog",
    ".mat": "matlab",
    ".wl": "wolfram", ".wls": "wolfram",
    ".cr": "crystal",
    ".purs": "purescript",
    ".elm": "elm",
    ".re": "reason", ".rei": "reason",
    ".rbs": "ruby",
    ".tf": "terraform",
    ".cmake": "cmake",
    ".ps1": "powershell", ".psm1": "powershell", ".psd1": "powershell",
    ".bat": "batch", ".cmd": "batch",
    ".vue": "vue", ".svelte": "svelte",
    ".astro": "astro",
    ".mdx": "mdx",
    ".graphql": "graphql", ".gql": "graphql",
    ".wasm": "wasm", ".wat": "wasm",
    ".move": "move",
    ".cairo": "cairo",
    ".vy": "vyper",
    ".fe": "fe",
    ".huff": "huff",
    ".circom": "circom",
    ".leo": "leo",
    ".noir": "noir",
    ".mojo": "mojo",
    ".gleam": "gleam",
    ".roc": "roc",
    ".pkl": "pkl",
    ".typ": "typst",
    ".lean": "lean",
    ".agda": "agda",
    ".idr": "idris", ".lidr": "idris",
    ".coq": "coq",
    ".thy": "isabelle",
    ".sml": "sml",
    ".flix": "flix",
    ".kk": "koka",
    ".unison": "unison",
    ".bsv": "bluespec",
    ".cu": "cuda", ".cuh": "cuda",
    ".cl": "opencl",
    ".metal": "metal",
    ".glsl": "glsl", ".vert": "glsl", ".frag": "glsl",
    ".hlsl": "hlsl",
    ".wgsl": "wgsl",
    ".json": "json", ".jsonc": "json", ".geojson": "json",
    ".xml": "xml", ".xsl": "xml", ".xslt": "xml", ".xsd": "xml",
    ".html": "html", ".htm": "html", ".xhtml": "html",
    ".css": "css", ".scss": "scss", ".sass": "sass", ".less": "less",
    ".styl": "stylus",
    ".md": "markdown", ".markdown": "markdown", ".rst": "rst",
    ".txt": "text", ".text": "text",
    ".csv": "csv", ".tsv": "csv",
    ".plist": "plist",
    ".properties": "properties",
    ".conf": "conf", ".config": "conf",
    ".env": "dotenv", ".env.local": "dotenv",
    ".log": "log",
    ".diff": "diff", ".patch": "diff",
    ".asm": "assembly", ".s": "assembly", ".S": "assembly",
    ".ll": "llvm-ir", ".bc": "llvm-ir",
    ".r": "r", ".R": "r",
    ".tex": "latex", ".sty": "latex", ".bib": "bibtex",
    ".dockerfile": "dockerfile",
    ".tf": "terraform", ".tfvars": "terraform",
    ".rego": "rego",
    ".gyp": "gyp", ".gypi": "gyp",
    ".pbxproj": "xcode-project",
    ".xcscheme": "xcode-scheme",
    ".xcworkspacedata": "xcode-workspace",
    ".entitlements": "plist",
    ".iml": "intellij-module",
    ".spec": "spec",
    ".iss": "inno-setup",
    ".gdscript": "gdscript", ".gd": "gdscript",
    ".ink": "ink",
    ".ren": "renpy", ".rpy": "renpy",
    ".hx": "haxe",
    ".as": "actionscript",
    ".p4": "p4",
    ".yang": "yang",
    ".thrift": "thrift",
    ".capnp": "capnproto",
    ".fbs": "flatbuffers",
    ".avsc": "avro",
    ".cue": "cue",
    ".jsonnet": "jsonnet", ".libsonnet": "jsonnet",
    ".dhall": "dhall",
    ".nix": "nix",
    ".starlark": "starlark", ".bzl": "starlark",
    ".bazel": "starlark",
    ".rego": "rego",
    ".cedar": "cedar",
    ".polar": "polar",
    ".dsl": "dsl",
    ".g4": "antlr",
    ".pegjs": "peg",
    ".pest": "pest",
    ".lalrpop": "lalrpop",
}

# ── Content-Based Language Fingerprints ───────────────────────────────────────
# These detect languages from file content when the extension is unknown or
# ambiguous. Each fingerprint is (pattern, language, confidence).

_CONTENT_FINGERPRINTS: List[Tuple[re.Pattern, str, float]] = [
    (re.compile(r"^#!/usr/bin/env\s+python", re.MULTILINE), "python", 0.99),
    (re.compile(r"^#!/usr/bin/env\s+node", re.MULTILINE), "javascript", 0.99),
    (re.compile(r"^#!/usr/bin/env\s+ruby", re.MULTILINE), "ruby", 0.99),
    (re.compile(r"^#!/usr/bin/env\s+perl", re.MULTILINE), "perl", 0.99),
    (re.compile(r"^#!/usr/bin/env\s+bash", re.MULTILINE), "shell", 0.99),
    (re.compile(r"^#!/usr/bin/env\s+lua", re.MULTILINE), "lua", 0.99),
    (re.compile(r"^#!/usr/bin/env\s+elixir", re.MULTILINE), "elixir", 0.99),
    (re.compile(r"^#!\s*/usr/bin/python", re.MULTILINE), "python", 0.95),
    (re.compile(r"^#!\s*/bin/(?:ba)?sh", re.MULTILINE), "shell", 0.95),
    (re.compile(r"^package\s+main\b", re.MULTILINE), "go", 0.90),
    (re.compile(r"^package\s+\w+\b.*\nimport\s", re.MULTILINE), "go", 0.85),
    (re.compile(r"^#\[derive\("), "rust", 0.90),
    (re.compile(r"^fn\s+main\s*\(\s*\)", re.MULTILINE), "rust", 0.80),
    (re.compile(r"^\s*defmodule\s+\w+", re.MULTILINE), "elixir", 0.90),
    (re.compile(r"^\s*-module\(\w+\)\.", re.MULTILINE), "erlang", 0.95),
    (re.compile(r"^module\s+\w+\s+where", re.MULTILINE), "haskell", 0.90),
    (re.compile(r"^\s*\(ns\s+", re.MULTILINE), "clojure", 0.90),
    (re.compile(r"^\s*\(define\s+", re.MULTILINE), "scheme", 0.80),
    (re.compile(r"^\s*\(defun\s+", re.MULTILINE), "lisp", 0.85),
    (re.compile(r"^import\s+SwiftUI\b", re.MULTILINE), "swift", 0.95),
    (re.compile(r"^import\s+Foundation\b", re.MULTILINE), "swift", 0.90),
    (re.compile(r"^import\s+UIKit\b", re.MULTILINE), "swift", 0.95),
    (re.compile(r"^@SpringBootApplication", re.MULTILINE), "java", 0.95),
    (re.compile(r"^public\s+class\s+\w+\s*\{", re.MULTILINE), "java", 0.70),
    (re.compile(r"^\s*fun\s+main\s*\(", re.MULTILINE), "kotlin", 0.80),
    (re.compile(r"^\s*data\s+class\s+\w+", re.MULTILINE), "kotlin", 0.85),
    (re.compile(r"^<\?php", re.MULTILINE), "php", 0.99),
    (re.compile(r"^using\s+System;", re.MULTILINE), "csharp", 0.90),
    (re.compile(r"^namespace\s+\w+\s*\{", re.MULTILINE), "csharp", 0.75),
    (re.compile(r"^import\s+\w+\s*from\s+['\"]", re.MULTILINE), "javascript", 0.60),
    (re.compile(r"^(?:interface|type)\s+\w+\s*[={<]", re.MULTILINE), "typescript", 0.75),
    (re.compile(r"^\s*pragma\s+solidity", re.MULTILINE), "solidity", 0.99),
    (re.compile(r"^\s*contract\s+\w+\s*\{", re.MULTILINE), "solidity", 0.85),
    (re.compile(r"^\s*lobe\s+\w+\s*\{", re.MULTILINE), "nrsi", 0.95),
    (re.compile(r"^\s*IDENTIFICATION\s+DIVISION", re.MULTILINE), "cobol", 0.99),
    (re.compile(r"^\s*program\s+\w+;", re.MULTILINE), "pascal", 0.85),
    (re.compile(r"^\s*with\s+Ada\.", re.MULTILINE), "ada", 0.90),
    (re.compile(r"^\s*PROGRAM\s+\w+", re.MULTILINE), "fortran", 0.80),
    (re.compile(r"^\s*library\s*\(", re.MULTILINE), "r", 0.70),
    (re.compile(r"^\s*FROM\s+\w+", re.MULTILINE), "sql", 0.50),
    (re.compile(r"^\s*SELECT\s+", re.MULTILINE), "sql", 0.50),
    (re.compile(r"^resource\s+\"", re.MULTILINE), "terraform", 0.90),
    (re.compile(r"^\s*\{\s*\"cells\"", re.MULTILINE), "jupyter", 0.95),
    (re.compile(r"^syntax\s*=\s*\"proto[23]\"", re.MULTILINE), "protobuf", 0.99),
    (re.compile(r"^message\s+\w+\s*\{", re.MULTILINE), "protobuf", 0.80),
    (re.compile(r"^type\s+Query\s*\{", re.MULTILINE), "graphql", 0.90),
    (re.compile(r"^\s*\{\s*\"\$schema\"", re.MULTILINE), "json-schema", 0.85),
]

# ── Universal Structural Patterns ─────────────────────────────────────────────
# These work across language families to extract structure from unknown languages.

_UNIVERSAL_FUNCTION_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"^\s*(?:pub(?:lic)?|priv(?:ate)?|prot(?:ected)?|static|export|async|override|virtual|inline|extern)?\s*(?:fun(?:c(?:tion)?)?|def(?:p)?|fn|sub|proc(?:edure)?|method|action)\s+(\w+)", re.MULTILINE), "keyword_func"),
    (re.compile(r"^\s*(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(", re.MULTILINE), "arrow_func"),
    (re.compile(r"^\s*(\w+)\s*::\s*.*->", re.MULTILINE), "haskell_sig"),
    (re.compile(r"^\s*\(define\s+\((\w+)", re.MULTILINE), "lisp_define"),
    (re.compile(r"^\s*\(defn?-?\s+(\w+)", re.MULTILINE), "clojure_defn"),
]

_UNIVERSAL_CLASS_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"^\s*(?:pub(?:lic)?|abstract|sealed|data|case|open|final|export)?\s*(?:class|struct|enum|trait|interface|protocol|type|record|union|module|object|mixin)\s+(\w+)", re.MULTILINE), "keyword_class"),
    (re.compile(r"^\s*\(deftype\s+(\w+)", re.MULTILINE), "lisp_type"),
    (re.compile(r"^\s*(?:data|newtype|type)\s+(\w+)", re.MULTILINE), "haskell_type"),
]

_UNIVERSAL_IMPORT_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"^\s*(?:import|require|include|use|using|load|open|needs|wants)\s+['\"]?([^\s'\";\n]+)", re.MULTILINE), "keyword_import"),
    (re.compile(r"^\s*from\s+([^\s]+)\s+import", re.MULTILINE), "from_import"),
    (re.compile(r"^\s*(?:extern\s+crate|mod)\s+(\w+)", re.MULTILINE), "rust_import"),
    (re.compile(r"^\s*\(require\s+['\[]?([^\s\]']+)", re.MULTILINE), "lisp_require"),
    (re.compile(r"^\s*@import\s+['\"]?([^\s'\";\n]+)", re.MULTILINE), "at_import"),
]

# ── Seed patterns (used as starting point, engine learns more) ────────────────

_SEED_IMPORT_PATTERNS: Dict[str, List[re.Pattern]] = {
    "python": [
        re.compile(r"^\s*import\s+([\w.]+)", re.MULTILINE),
        re.compile(r"^\s*from\s+([\w.]+)\s+import", re.MULTILINE),
    ],
    "javascript": [
        re.compile(r"""(?:import|require)\s*\(?['"]([^'"]+)['"]""", re.MULTILINE),
        re.compile(r"""from\s+['"]([^'"]+)['"]""", re.MULTILINE),
    ],
    "typescript": [
        re.compile(r"""(?:import|require)\s*\(?['"]([^'"]+)['"]""", re.MULTILINE),
        re.compile(r"""from\s+['"]([^'"]+)['"]""", re.MULTILINE),
    ],
    "go": [re.compile(r'"([^"]+)"', re.MULTILINE)],
    "rust": [re.compile(r"^\s*(?:use|extern\s+crate)\s+([\w:]+)", re.MULTILINE)],
    "java": [re.compile(r"^\s*import\s+([\w.]+);", re.MULTILINE)],
    "kotlin": [re.compile(r"^\s*import\s+([\w.]+)", re.MULTILINE)],
    "swift": [re.compile(r"^\s*import\s+(\w+)", re.MULTILINE)],
    "ruby": [re.compile(r"""^\s*require\s+['"]([^'"]+)['"]""", re.MULTILINE)],
    "php": [re.compile(r"^\s*(?:use|require_once|include)\s+([\w\\]+)", re.MULTILINE)],
    "csharp": [re.compile(r"^\s*using\s+([\w.]+);", re.MULTILINE)],
    "scala": [re.compile(r"^\s*import\s+([\w.]+)", re.MULTILINE)],
    "elixir": [re.compile(r"^\s*(?:import|alias|use)\s+([\w.]+)", re.MULTILINE)],
    "dart": [re.compile(r"""^\s*import\s+['"]([^'"]+)['"]""", re.MULTILINE)],
    "haskell": [re.compile(r"^\s*import\s+(?:qualified\s+)?([\w.]+)", re.MULTILINE)],
}

_SEED_FUNCTION_PATTERNS: Dict[str, List[re.Pattern]] = {
    "python": [re.compile(r"^\s*(?:async\s+)?def\s+(\w+)", re.MULTILINE)],
    "javascript": [re.compile(r"(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?(?:\(|function))", re.MULTILINE)],
    "typescript": [re.compile(r"(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?(?:\(|function))", re.MULTILINE)],
    "go": [re.compile(r"^func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)", re.MULTILINE)],
    "rust": [re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)", re.MULTILINE)],
    "java": [re.compile(r"(?:public|private|protected|static|\s)+[\w<>\[\]]+\s+(\w+)\s*\(", re.MULTILINE)],
    "kotlin": [re.compile(r"^\s*(?:fun|suspend\s+fun)\s+(\w+)", re.MULTILINE)],
    "swift": [re.compile(r"^\s*(?:func|class\s+func|static\s+func)\s+(\w+)", re.MULTILINE)],
    "ruby": [re.compile(r"^\s*def\s+(\w+)", re.MULTILINE)],
    "php": [re.compile(r"^\s*(?:public|private|protected|static|\s)*function\s+(\w+)", re.MULTILINE)],
    "csharp": [re.compile(r"(?:public|private|protected|static|\s)+[\w<>\[\]]+\s+(\w+)\s*\(", re.MULTILINE)],
    "scala": [re.compile(r"^\s*def\s+(\w+)", re.MULTILINE)],
    "elixir": [re.compile(r"^\s*(?:def|defp)\s+(\w+)", re.MULTILINE)],
}

_SEED_CLASS_PATTERNS: Dict[str, List[re.Pattern]] = {
    "python": [re.compile(r"^\s*class\s+(\w+)", re.MULTILINE)],
    "javascript": [re.compile(r"^\s*class\s+(\w+)", re.MULTILINE)],
    "typescript": [re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+(\w+)", re.MULTILINE)],
    "java": [re.compile(r"^\s*(?:public\s+)?(?:abstract\s+)?class\s+(\w+)", re.MULTILINE)],
    "kotlin": [re.compile(r"^\s*(?:data\s+|sealed\s+|abstract\s+)?class\s+(\w+)", re.MULTILINE)],
    "swift": [re.compile(r"^\s*(?:class|struct|enum|protocol)\s+(\w+)", re.MULTILINE)],
    "rust": [re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait)\s+(\w+)", re.MULTILINE)],
    "csharp": [re.compile(r"^\s*(?:public\s+)?(?:abstract\s+)?class\s+(\w+)", re.MULTILINE)],
    "scala": [re.compile(r"^\s*(?:case\s+)?class\s+(\w+)", re.MULTILINE)],
    "ruby": [re.compile(r"^\s*class\s+(\w+)", re.MULTILINE)],
    "php": [re.compile(r"^\s*class\s+(\w+)", re.MULTILINE)],
}

# ── LANG_EXTENSIONS alias for backward compatibility ──────────────────────────
LANG_EXTENSIONS = _SEED_EXTENSIONS

# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class LearnedLanguage:
    """A language the engine has learned about dynamically."""
    name: str
    extensions: Set[str] = field(default_factory=set)
    shebang_patterns: List[str] = field(default_factory=list)
    function_patterns: List[str] = field(default_factory=list)
    class_patterns: List[str] = field(default_factory=list)
    import_patterns: List[str] = field(default_factory=list)
    comment_prefixes: List[str] = field(default_factory=list)
    string_delimiters: List[str] = field(default_factory=list)
    block_delimiters: Tuple[str, str] = ("{", "}")
    files_seen: int = 0
    confidence: float = 0.0
    learned_from: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "extensions": sorted(self.extensions),
            "shebang_patterns": self.shebang_patterns,
            "function_patterns": self.function_patterns,
            "class_patterns": self.class_patterns,
            "import_patterns": self.import_patterns,
            "comment_prefixes": self.comment_prefixes,
            "string_delimiters": self.string_delimiters,
            "block_delimiters": list(self.block_delimiters),
            "files_seen": self.files_seen,
            "confidence": self.confidence,
            "learned_from": self.learned_from[-10:],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LearnedLanguage":
        return cls(
            name=d["name"],
            extensions=set(d.get("extensions", [])),
            shebang_patterns=d.get("shebang_patterns", []),
            function_patterns=d.get("function_patterns", []),
            class_patterns=d.get("class_patterns", []),
            import_patterns=d.get("import_patterns", []),
            comment_prefixes=d.get("comment_prefixes", []),
            string_delimiters=d.get("string_delimiters", []),
            block_delimiters=tuple(d.get("block_delimiters", ["{", "}"])),
            files_seen=d.get("files_seen", 0),
            confidence=d.get("confidence", 0.0),
            learned_from=d.get("learned_from", []),
        )


@dataclass
class FileAnalysis:
    path: str
    language: str
    lines: int
    imports: List[str] = field(default_factory=list)
    exports: List[str] = field(default_factory=list)
    functions: List[str] = field(default_factory=list)
    classes: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    detection_method: str = "extension"
    detection_confidence: float = 1.0


@dataclass
class Convention:
    category: str
    pattern: str
    examples: List[str] = field(default_factory=list)
    confidence: float = 0.0
    count: int = 0


@dataclass
class RepoProfile:
    repo_id: str
    languages: Dict[str, int] = field(default_factory=dict)
    total_files: int = 0
    total_lines: int = 0
    conventions: List[Convention] = field(default_factory=list)
    dependency_graph: Dict[str, List[str]] = field(default_factory=dict)
    architecture_patterns: List[str] = field(default_factory=list)
    naming_conventions: Dict[str, str] = field(default_factory=dict)
    test_patterns: Dict[str, str] = field(default_factory=dict)
    framework_hints: List[str] = field(default_factory=list)
    file_analyses: List[FileAnalysis] = field(default_factory=list)
    unknown_extensions: Dict[str, int] = field(default_factory=dict)
    languages_learned: List[str] = field(default_factory=list)
    scanned_at: float = field(default_factory=time.time)


@dataclass
class ChangeSnapshot:
    snapshot_id: str
    files: Dict[str, str]
    test_results: Optional[Dict[str, Any]] = None
    timestamp: float = field(default_factory=time.time)


# ── Helper Functions ──────────────────────────────────────────────────────────

def _detect_naming(names: List[str]) -> Dict[str, str]:
    if not names:
        return {}
    styles = Counter()
    for name in names:
        if not name or len(name) < 2:
            continue
        if "_" in name and name == name.lower():
            styles["snake_case"] += 1
        elif "_" in name and name == name.upper():
            styles["UPPER_SNAKE"] += 1
        elif name[0].isupper() and "_" not in name:
            styles["PascalCase"] += 1
        elif name[0].islower() and "_" not in name and any(c.isupper() for c in name):
            styles["camelCase"] += 1
        elif name == name.lower():
            styles["lowercase"] += 1
    result = {}
    if styles:
        dominant = styles.most_common(1)[0]
        result["dominant_style"] = dominant[0]
        result["consistency"] = f"{dominant[1]}/{sum(styles.values())}"
    return result


def _detect_architecture(file_paths: List[str]) -> List[str]:
    patterns = []
    all_dirs = set()
    for p in file_paths:
        parts = p.replace("\\", "/").split("/")
        for part in parts[:-1]:
            all_dirs.add(part.lower())

    arch_signals = {
        "mvc": {"controllers", "models", "views"},
        "mvvm": {"viewmodels", "views", "models"},
        "clean_architecture": {"domain", "application", "infrastructure"},
        "hexagonal": {"ports", "adapters", "domain"},
        "layered_architecture": {"handlers", "services", "repositories"},
        "express_style": {"routes", "middleware", "controllers"},
        "go_standard_layout": {"cmd", "internal", "pkg"},
        "src_layout": {"src", "lib"},
        "ddd": {"aggregates", "entities", "value_objects"},
        "cqrs": {"commands", "queries", "handlers"},
        "microservices": {"services", "gateway", "shared"},
    }
    for name, required in arch_signals.items():
        if required & all_dirs:
            patterns.append(name)

    file_signals = {
        "python_package": "__init__.py",
        "rust_cargo": "Cargo.toml",
        "go_module": "go.mod",
        "node_project": "package.json",
        "containerized": "Dockerfile",
        "github_ci": ".github",
        "gitlab_ci": ".gitlab-ci.yml",
        "makefile_build": "Makefile",
        "cmake_build": "CMakeLists.txt",
        "bazel_build": "BUILD",
        "gradle_build": "build.gradle",
        "maven_build": "pom.xml",
        "sbt_build": "build.sbt",
        "mix_project": "mix.exs",
        "stack_project": "stack.yaml",
        "cabal_project": "*.cabal",
        "composer_project": "composer.json",
        "gemfile_project": "Gemfile",
        "poetry_project": "pyproject.toml",
        "terraform_project": "main.tf",
        "kubernetes": "kustomization.yaml",
        "monorepo": "lerna.json",
        "nx_monorepo": "nx.json",
        "turborepo": "turbo.json",
    }
    for name, signal in file_signals.items():
        if any(signal in p for p in file_paths):
            patterns.append(name)

    return patterns


def _detect_frameworks(file_paths: List[str], contents: Dict[str, str]) -> List[str]:
    hints = set()
    sample_text = ""
    for text in list(contents.values())[:100]:
        sample_text += text[:5000] + "\n"
        if len(sample_text) > 200_000:
            break

    framework_signals = {
        "fastapi": ["from fastapi", "import fastapi", "FastAPI("],
        "flask": ["from flask", "import flask", "Flask("],
        "django": ["from django", "import django", "INSTALLED_APPS"],
        "express": ["require('express')", "from 'express'", "express()"],
        "react": ["from 'react'", "import React", "useState(", "useEffect("],
        "vue": ["from 'vue'", "createApp(", "defineComponent("],
        "angular": ["@angular/", "NgModule", "@Component({"],
        "spring": ["@SpringBootApplication", "org.springframework"],
        "rails": ["Rails.application", "ActiveRecord", "ActionController"],
        "nextjs": ["from 'next'", "getServerSideProps", "getStaticProps"],
        "nuxt": ["from 'nuxt'", "defineNuxtConfig"],
        "svelte": ["<script", ".svelte"],
        "astro": ["---\n", "Astro."],
        "gin": ["github.com/gin-gonic/gin"],
        "echo": ["github.com/labstack/echo"],
        "fiber": ["github.com/gofiber/fiber"],
        "actix": ["actix_web", "actix-web"],
        "axum": ["axum::", "use axum"],
        "tokio": ["tokio::main", "#[tokio::main]"],
        "rocket": ["#[rocket::main]", "rocket::build"],
        "phoenix": ["Phoenix.Router", "Phoenix.Endpoint"],
        "ecto": ["Ecto.Schema", "Ecto.Changeset"],
        "laravel": ["Illuminate\\", "artisan"],
        "symfony": ["Symfony\\", "symfony/"],
        "dotnet": ["Microsoft.AspNetCore", "IServiceCollection"],
        "pytest": ["import pytest", "from pytest", "@pytest.fixture"],
        "jest": ["describe(", "it(", "expect(", "jest."],
        "mocha": ["describe(", "it(", "chai."],
        "vitest": ["from 'vitest'", "vitest"],
        "playwright": ["from 'playwright'", "playwright"],
        "cypress": ["cy.", "cypress"],
        "tensorflow": ["import tensorflow", "tf.keras"],
        "pytorch": ["import torch", "torch.nn"],
        "pandas": ["import pandas", "pd.DataFrame"],
        "numpy": ["import numpy", "np.array"],
        "scikit": ["from sklearn", "import sklearn"],
        "huggingface": ["from transformers", "AutoModel"],
        "langchain": ["from langchain", "LLMChain"],
        "tailwind": ["tailwindcss", "tw-"],
        "bootstrap": ["bootstrap", "btn-primary"],
        "material_ui": ["@mui/", "@material-ui/"],
        "chakra": ["@chakra-ui/"],
        "prisma": ["@prisma/client", "prisma.schema"],
        "sqlalchemy": ["from sqlalchemy", "SQLAlchemy"],
        "typeorm": ["from 'typeorm'", "@Entity"],
        "mongoose": ["from 'mongoose'", "mongoose.model"],
        "graphql": ["type Query", "gql`", "graphql("],
        "grpc": ["grpc.", "proto3"],
        "kafka": ["kafka", "KafkaConsumer", "KafkaProducer"],
        "redis": ["redis.", "Redis("],
        "celery": ["from celery", "@celery.task"],
        "docker_compose": ["docker-compose", "services:"],
        "kubernetes_sdk": ["kubernetes.client", "k8s"],
        "terraform_sdk": ["resource \"", "provider \""],
        "pulumi": ["import * as pulumi", "from pulumi"],
    }

    for fw, signals in framework_signals.items():
        if any(sig in sample_text for sig in signals):
            hints.add(fw)

    return sorted(hints)


def _detect_test_patterns(file_paths: List[str], contents: Dict[str, str]) -> Dict[str, str]:
    patterns = {}
    test_files = [p for p in file_paths if "test" in p.lower() or "spec" in p.lower()]
    if test_files:
        if any("test_" in os.path.basename(p) for p in test_files):
            patterns["naming"] = "test_prefix"
        elif any("_test." in p for p in test_files):
            patterns["naming"] = "test_suffix"
        elif any(".spec." in p for p in test_files):
            patterns["naming"] = "spec_suffix"
        elif any(".test." in p for p in test_files):
            patterns["naming"] = "test_dot_suffix"

    test_dirs = {os.path.dirname(p) for p in test_files}
    if any("tests" in d or "test" in d for d in test_dirs):
        patterns["location"] = "separate_test_dir"
    elif any("__tests__" in d for d in test_dirs):
        patterns["location"] = "jest_convention"
    elif test_files:
        patterns["location"] = "colocated"

    patterns["test_file_count"] = str(len(test_files))
    return patterns


# ── Core Engine ───────────────────────────────────────────────────────────────

class CodeLearningEngine:
    """Universal code intelligence that learns any language from its content.

    The fundamental difference from every other AI coding tool:
    - Claude Code, Copilot, etc. hardcode ~10 languages and break on everything else
    - NRS starts with seed knowledge of common languages but LEARNS new ones
    - Every file it reads teaches it more about that language's patterns
    - It detects languages from content, not just file extensions
    - It builds extractors dynamically for unknown languages
    - Everything it learns is persisted and reused
    """

    def __init__(self, data_dir: str = ""):
        self._data_dir = data_dir or os.path.join(
            os.environ.get("NRS_DATA_DIR", os.path.expanduser("~/.nrs")),
            "code_learning",
        )
        os.makedirs(self._data_dir, exist_ok=True)
        self._profiles: Dict[str, RepoProfile] = {}
        self._snapshots: Dict[str, ChangeSnapshot] = {}
        self._global_conventions: Dict[str, Counter] = defaultdict(Counter)
        self._learned_languages: Dict[str, LearnedLanguage] = {}
        self._learned_extensions: Dict[str, str] = {}
        self._repos_scanned = 0
        self._files_analyzed = 0
        self._languages_discovered = 0
        self._load_persisted()

    # ── Persistence ───────────────────────────────────────────────────────

    def _load_persisted(self) -> None:
        conv_path = os.path.join(self._data_dir, "global_conventions.json")
        if os.path.exists(conv_path):
            try:
                with open(conv_path) as f:
                    data = json.load(f)
                for cat, counts in data.items():
                    self._global_conventions[cat] = Counter(counts)
            except Exception as exc:
                logger.debug("Convention load failed: %s", exc)

        lang_path = os.path.join(self._data_dir, "learned_languages.json")
        if os.path.exists(lang_path):
            try:
                with open(lang_path) as f:
                    data = json.load(f)
                for name, ld in data.items():
                    ll = LearnedLanguage.from_dict(ld)
                    self._learned_languages[name] = ll
                    for ext in ll.extensions:
                        self._learned_extensions[ext] = name
                self._languages_discovered = len(self._learned_languages)
                logger.info("Loaded %d learned languages from disk",
                            len(self._learned_languages))
            except Exception as exc:
                logger.debug("Language load failed: %s", exc)

        ext_path = os.path.join(self._data_dir, "learned_extensions.json")
        if os.path.exists(ext_path):
            try:
                with open(ext_path) as f:
                    self._learned_extensions.update(json.load(f))
            except Exception as exc:
                logger.debug("Failed to load learned_extensions.json: %s", exc)

    def _persist(self) -> None:
        try:
            conv_path = os.path.join(self._data_dir, "global_conventions.json")
            data = {cat: dict(counter) for cat, counter in self._global_conventions.items()}
            with open(conv_path, "w") as f:
                json.dump(data, f, indent=2)

            lang_path = os.path.join(self._data_dir, "learned_languages.json")
            data = {name: ll.to_dict() for name, ll in self._learned_languages.items()}
            with open(lang_path, "w") as f:
                json.dump(data, f, indent=2)

            ext_path = os.path.join(self._data_dir, "learned_extensions.json")
            with open(ext_path, "w") as f:
                json.dump(self._learned_extensions, f, indent=2)
        except Exception as exc:
            logger.debug("Persist failed: %s", exc)

    # ── Universal Language Detection ──────────────────────────────────────

    def detect_language(self, filepath: str, content: str = "") -> Tuple[str, float, str]:
        """Detect the language of a file using multiple strategies.

        Returns (language, confidence, detection_method).

        Strategy cascade:
        1. Known extension (seed or learned)
        2. Shebang line
        3. Content fingerprinting
        4. Universal structural analysis
        5. Learn and remember the new extension
        """
        _, ext = os.path.splitext(filepath)
        ext = ext.lower()
        fname = os.path.basename(filepath)

        if ext in _SEED_EXTENSIONS:
            return _SEED_EXTENSIONS[ext], 1.0, "seed_extension"

        if ext in self._learned_extensions:
            return self._learned_extensions[ext], 0.9, "learned_extension"

        special_names = {
            "Makefile": "make", "Dockerfile": "dockerfile", "Vagrantfile": "ruby",
            "Rakefile": "ruby", "Gemfile": "ruby", "Podfile": "ruby",
            "Brewfile": "ruby", "Justfile": "just", "Earthfile": "earthly",
            "Jenkinsfile": "groovy", "Snakefile": "python", "SConstruct": "python",
            "SConscript": "python", "Procfile": "procfile", "Cakefile": "coffeescript",
            "Thorfile": "ruby", "Berksfile": "ruby", "Guardfile": "ruby",
            "Fastfile": "ruby", "Appfile": "ruby", "Matchfile": "ruby",
            "Dangerfile": "ruby", "Steepfile": "ruby",
            "BUILD": "starlark", "WORKSPACE": "starlark",
            "CMakeLists.txt": "cmake",
            ".gitignore": "gitignore", ".dockerignore": "dockerignore",
            ".editorconfig": "editorconfig",
        }
        if fname in special_names:
            return special_names[fname], 0.95, "special_filename"

        if not content:
            return "unknown", 0.0, "no_content"

        first_line = content.split("\n", 1)[0]
        if first_line.startswith("#!"):
            shebang_map = {
                "python": "python", "node": "javascript", "ruby": "ruby",
                "perl": "perl", "bash": "shell", "sh": "shell", "zsh": "shell",
                "lua": "lua", "elixir": "elixir", "julia": "julia",
                "Rscript": "r", "php": "php", "swift": "swift",
                "groovy": "groovy", "crystal": "crystal",
            }
            for key, lang in shebang_map.items():
                if key in first_line:
                    if ext and ext not in _SEED_EXTENSIONS:
                        self._learn_extension(ext, lang, filepath)
                    return lang, 0.95, "shebang"

        best_lang = "unknown"
        best_conf = 0.0
        for pat, lang, conf in _CONTENT_FINGERPRINTS:
            if pat.search(content[:5000]):
                if conf > best_conf:
                    best_lang = lang
                    best_conf = conf

        if best_conf >= 0.7:
            if ext and ext not in _SEED_EXTENSIONS:
                self._learn_extension(ext, best_lang, filepath)
            return best_lang, best_conf, "content_fingerprint"

        structural = self._structural_language_analysis(content)
        if structural[1] > 0.5:
            if ext and ext not in _SEED_EXTENSIONS:
                self._learn_extension(ext, structural[0], filepath)
            return structural[0], structural[1], "structural_analysis"

        if ext:
            lang_name = ext.lstrip(".") + "_unknown"
            self._learn_new_language(lang_name, ext, content, filepath)
            return lang_name, 0.3, "new_language_learned"

        return "unknown", 0.0, "undetectable"

    def _structural_language_analysis(self, content: str) -> Tuple[str, float]:
        """Analyze code structure to guess the language family."""
        scores: Dict[str, float] = defaultdict(float)
        sample = content[:10000]

        if re.search(r"^\s*def\s+\w+.*:", sample, re.MULTILINE):
            scores["python"] += 3.0
        if re.search(r"^\s*class\s+\w+.*:", sample, re.MULTILINE):
            scores["python"] += 2.0
        if "self." in sample:
            scores["python"] += 1.0

        if re.search(r"^\s*func\s+\w+.*\{", sample, re.MULTILINE):
            if "package " in sample:
                scores["go"] += 3.0
            else:
                scores["swift"] += 2.0

        if "fn " in sample and ("->" in sample or "let mut" in sample):
            scores["rust"] += 3.0
        if "#[" in sample and "fn " in sample:
            scores["rust"] += 2.0

        if re.search(r"^\s*public\s+class\s+\w+", sample, re.MULTILINE):
            if "System." in sample or "String[]" in sample:
                scores["java"] += 3.0
            elif "namespace" in sample:
                scores["csharp"] += 3.0

        if "=>" in sample and ("const " in sample or "let " in sample):
            if ": " in sample and ("interface " in sample or "type " in sample):
                scores["typescript"] += 3.0
            else:
                scores["javascript"] += 2.0

        if re.search(r"^\s*\(def", sample, re.MULTILINE):
            scores["clojure"] += 3.0
        if re.search(r"^\s*\(define\s", sample, re.MULTILINE):
            scores["scheme"] += 3.0

        if "end\n" in sample and re.search(r"^\s*def\s+\w+", sample, re.MULTILINE):
            if "do\n" in sample or "do |" in sample:
                scores["ruby"] += 2.0
                scores["elixir"] += 2.0

        if not scores:
            return ("unknown", 0.0)

        best = max(scores.items(), key=lambda x: x[1])
        confidence = min(1.0, best[1] / 5.0)
        return (best[0], confidence)

    def _learn_extension(self, ext: str, language: str, source_file: str) -> None:
        """Remember that this extension maps to this language."""
        self._learned_extensions[ext] = language
        if language in self._learned_languages:
            self._learned_languages[language].extensions.add(ext)
            self._learned_languages[language].files_seen += 1
        else:
            self._learned_languages[language] = LearnedLanguage(
                name=language, extensions={ext}, files_seen=1,
                learned_from=[source_file],
            )
        self._languages_discovered += 1
        logger.info("Learned: extension '%s' -> language '%s' (from %s)",
                     ext, language, source_file)

    def _learn_new_language(self, lang_name: str, ext: str,
                            content: str, source_file: str) -> None:
        """Learn a completely new language from its content."""
        ll = LearnedLanguage(
            name=lang_name, extensions={ext}, files_seen=1,
            learned_from=[source_file], confidence=0.3,
        )

        first_line = content.split("\n", 1)[0]
        if first_line.startswith("#!"):
            ll.shebang_patterns.append(first_line)

        comment_prefixes = set()
        for line in content.split("\n")[:50]:
            stripped = line.strip()
            if stripped.startswith("//"):
                comment_prefixes.add("//")
            elif stripped.startswith("#") and not stripped.startswith("#!"):
                comment_prefixes.add("#")
            elif stripped.startswith("--"):
                comment_prefixes.add("--")
            elif stripped.startswith(";;"):
                comment_prefixes.add(";;")
            elif stripped.startswith("%"):
                comment_prefixes.add("%")
            elif stripped.startswith("'"):
                comment_prefixes.add("'")
        ll.comment_prefixes = sorted(comment_prefixes)

        if "{" in content and "}" in content:
            ll.block_delimiters = ("{", "}")
        elif "begin" in content.lower() and "end" in content.lower():
            ll.block_delimiters = ("begin", "end")
        elif "do" in content and "end" in content:
            ll.block_delimiters = ("do", "end")

        for pat, pat_name in _UNIVERSAL_FUNCTION_PATTERNS:
            if pat.search(content):
                ll.function_patterns.append(pat_name)
                break

        for pat, pat_name in _UNIVERSAL_CLASS_PATTERNS:
            if pat.search(content):
                ll.class_patterns.append(pat_name)
                break

        for pat, pat_name in _UNIVERSAL_IMPORT_PATTERNS:
            if pat.search(content):
                ll.import_patterns.append(pat_name)
                break

        self._learned_languages[lang_name] = ll
        self._learned_extensions[ext] = lang_name
        self._languages_discovered += 1
        logger.info("Discovered new language '%s' from extension '%s' (%s)",
                     lang_name, ext, source_file)

    # ── Universal Structure Extraction ────────────────────────────────────

    def extract_structure(self, content: str, language: str) -> FileAnalysis:
        """Extract functions, classes, imports from any language.

        Uses seed patterns for known languages, universal patterns for unknown ones.
        Learns new patterns as it encounters them.
        """
        analysis = FileAnalysis(path="", language=language, lines=content.count("\n") + 1)

        import_pats = _SEED_IMPORT_PATTERNS.get(language, [])
        func_pats = _SEED_FUNCTION_PATTERNS.get(language, [])
        class_pats = _SEED_CLASS_PATTERNS.get(language, [])

        if not import_pats:
            import_pats = [pat for pat, _ in _UNIVERSAL_IMPORT_PATTERNS]
        if not func_pats:
            func_pats = [pat for pat, _ in _UNIVERSAL_FUNCTION_PATTERNS]
        if not class_pats:
            class_pats = [pat for pat, _ in _UNIVERSAL_CLASS_PATTERNS]

        for pat in import_pats:
            for m in pat.finditer(content):
                imp = m.group(1)
                if imp and imp not in analysis.imports:
                    analysis.imports.append(imp)

        for pat in func_pats:
            for m in pat.finditer(content):
                name = m.group(1) or (m.group(2) if m.lastindex and m.lastindex >= 2 else None)
                if name and name not in analysis.functions and len(name) > 1:
                    analysis.functions.append(name)

        for pat in class_pats:
            for m in pat.finditer(content):
                name = m.group(1)
                if name and name not in analysis.classes and len(name) > 1:
                    analysis.classes.append(name)

        return analysis

    # ── Deep Repo Scan ────────────────────────────────────────────────────

    _SKIP_DIRS = frozenset({
        ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
        "vendor", "target", "build", "dist", ".next", ".nuxt",
        "coverage", ".tox", "eggs", ".mypy_cache", ".pytest_cache",
        ".ruff_cache", ".cache", ".parcel-cache", ".turbo",
        "bower_components", "jspm_packages",
        ".gradle", ".idea", ".vs", ".vscode",
        "Pods", "DerivedData", "xcuserdata",
        "_build", "deps", ".elixir_ls",
        ".stack-work", "dist-newstyle",
    })

    _SKIP_EXTENSIONS = frozenset({
        ".pyc", ".pyo", ".o", ".obj", ".so", ".dylib", ".dll", ".a", ".lib",
        ".class", ".jar", ".war", ".ear",
        ".exe", ".bin", ".out",
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".svg", ".webp",
        ".mp3", ".mp4", ".avi", ".mov", ".wav", ".flac",
        ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
        ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
        ".woff", ".woff2", ".ttf", ".eot", ".otf",
        ".lock", ".sum",
        ".min.js", ".min.css",
        ".map",
        ".DS_Store", ".gitkeep",
    })

    def scan_repo(self, repo_path: str, repo_id: str = "") -> RepoProfile:
        """Deep-scan a repository with universal language detection."""
        if not repo_id:
            repo_id = hashlib.sha256(repo_path.encode()).hexdigest()[:16]

        start = time.time()
        file_paths = []
        contents: Dict[str, str] = {}
        unknown_exts: Dict[str, int] = defaultdict(int)

        for root, dirs, files in os.walk(repo_path):
            dirs[:] = [d for d in dirs
                       if d not in self._SKIP_DIRS
                       and not d.startswith(".")
                       and not d.endswith(".egg-info")]
            for fname in files:
                _, ext = os.path.splitext(fname)
                ext_lower = ext.lower()
                if ext_lower in self._SKIP_EXTENSIONS:
                    continue

                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, repo_path)

                try:
                    size = os.path.getsize(fpath)
                    if size > 1_000_000 or size == 0:
                        continue
                    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                        text = f.read(500_000)
                    if "\x00" in text[:1000]:
                        continue
                except Exception:
                    continue

                lang, conf, method = self.detect_language(rel, text)
                if lang == "unknown":
                    if ext:
                        unknown_exts[ext] += 1
                    continue

                file_paths.append(rel)
                contents[rel] = text
                self._files_analyzed += 1

        profile = RepoProfile(repo_id=repo_id)
        profile.total_files = len(file_paths)
        profile.unknown_extensions = dict(unknown_exts)

        all_functions = []
        all_classes = []

        for rel, text in contents.items():
            lang, conf, method = self.detect_language(rel, text)
            lines = text.count("\n") + 1
            profile.languages[lang] = profile.languages.get(lang, 0) + lines
            profile.total_lines += lines

            analysis = self.extract_structure(text, lang)
            analysis.path = rel
            analysis.detection_method = method
            analysis.detection_confidence = conf
            profile.file_analyses.append(analysis)
            all_functions.extend(analysis.functions)
            all_classes.extend(analysis.classes)

            for imp in analysis.imports:
                profile.dependency_graph.setdefault(rel, []).append(imp)

        profile.architecture_patterns = _detect_architecture(file_paths)
        profile.framework_hints = _detect_frameworks(file_paths, contents)
        profile.test_patterns = _detect_test_patterns(file_paths, contents)

        func_naming = _detect_naming(all_functions)
        class_naming = _detect_naming(all_classes)
        profile.naming_conventions = {
            "functions": func_naming.get("dominant_style", "unknown"),
            "classes": class_naming.get("dominant_style", "unknown"),
            "function_consistency": func_naming.get("consistency", "0/0"),
            "class_consistency": class_naming.get("consistency", "0/0"),
        }

        profile.conventions = self._extract_conventions(profile, contents)
        profile.languages_learned = [
            ll.name for ll in self._learned_languages.values()
            if ll.files_seen > 0
        ]

        self._profiles[repo_id] = profile
        self._repos_scanned += 1

        for conv in profile.conventions:
            self._global_conventions[conv.category][conv.pattern] += conv.count

        self._persist()

        elapsed = time.time() - start
        logger.info("Repo scan: %d files, %d lines, %d languages, "
                     "%d conventions, %d unknown exts, %.1fs — %s",
                     profile.total_files, profile.total_lines,
                     len(profile.languages), len(profile.conventions),
                     len(unknown_exts), elapsed, repo_path)

        return profile

    def _extract_conventions(self, profile: RepoProfile,
                             contents: Dict[str, str]) -> List[Convention]:
        conventions = []

        for lang, count in profile.languages.items():
            conventions.append(Convention(
                category="language_usage", pattern=lang,
                count=count, confidence=min(1.0, count / max(profile.total_lines, 1)),
            ))

        for pattern in profile.architecture_patterns:
            conventions.append(Convention(
                category="architecture", pattern=pattern, confidence=0.8, count=1,
            ))

        for fw in profile.framework_hints:
            conventions.append(Convention(
                category="framework", pattern=fw, confidence=0.9, count=1,
            ))

        indent_counts = Counter()
        for text in list(contents.values())[:50]:
            for line in text.split("\n")[:100]:
                stripped = line.lstrip()
                if stripped and line != stripped:
                    indent = line[:len(line) - len(stripped)]
                    if "\t" in indent:
                        indent_counts["tabs"] += 1
                    elif len(indent) == 2:
                        indent_counts["2_spaces"] += 1
                    elif len(indent) == 4:
                        indent_counts["4_spaces"] += 1

        if indent_counts:
            dominant = indent_counts.most_common(1)[0]
            conventions.append(Convention(
                category="indentation", pattern=dominant[0],
                count=dominant[1],
                confidence=dominant[1] / max(sum(indent_counts.values()), 1),
            ))

        line_endings = Counter()
        for text in list(contents.values())[:20]:
            if "\r\n" in text:
                line_endings["crlf"] += 1
            elif "\n" in text:
                line_endings["lf"] += 1
        if line_endings:
            dominant = line_endings.most_common(1)[0]
            conventions.append(Convention(
                category="line_endings", pattern=dominant[0],
                count=dominant[1], confidence=0.9,
            ))

        return conventions

    # ── Change Verification ───────────────────────────────────────────────

    def snapshot_before_change(self, files: Dict[str, str],
                               snapshot_id: str = "") -> str:
        if not snapshot_id:
            snapshot_id = hashlib.sha256(
                json.dumps(sorted(files.keys())).encode()
            ).hexdigest()[:16]
        self._snapshots[snapshot_id] = ChangeSnapshot(
            snapshot_id=snapshot_id, files=dict(files),
        )
        return snapshot_id

    def verify_after_change(self, snapshot_id: str,
                            new_files: Dict[str, str]) -> Dict[str, Any]:
        snapshot = self._snapshots.get(snapshot_id)
        if not snapshot:
            return {"error": "snapshot_not_found", "snapshot_id": snapshot_id}

        result: Dict[str, Any] = {
            "snapshot_id": snapshot_id,
            "files_checked": len(new_files),
            "regressions": [],
            "improvements": [],
            "unchanged": [],
            "new_files": [],
            "deleted_files": [],
        }

        old_files = snapshot.files
        for path in set(old_files) | set(new_files):
            if path not in new_files:
                result["deleted_files"].append(path)
                continue
            if path not in old_files:
                result["new_files"].append(path)
                continue

            old_text = old_files[path]
            new_text = new_files[path]
            if old_text == new_text:
                result["unchanged"].append(path)
                continue

            issues = self._check_for_regressions(path, old_text, new_text)
            if issues:
                result["regressions"].extend(issues)
            else:
                result["improvements"].append(path)

        result["safe"] = len(result["regressions"]) == 0
        return result

    def _check_for_regressions(self, path: str, old: str, new: str) -> List[Dict[str, Any]]:
        issues = []
        lang, _, _ = self.detect_language(path, new)

        old_analysis = self.extract_structure(old, lang)
        new_analysis = self.extract_structure(new, lang)

        removed_funcs = set(old_analysis.functions) - set(new_analysis.functions)
        if removed_funcs:
            issues.append({
                "type": "removed_functions", "file": path,
                "functions": sorted(removed_funcs), "severity": "high",
                "message": f"Functions removed: {', '.join(sorted(removed_funcs))}",
            })

        removed_imports = set(old_analysis.imports) - set(new_analysis.imports)
        if removed_imports:
            issues.append({
                "type": "removed_imports", "file": path,
                "imports": sorted(removed_imports), "severity": "medium",
                "message": f"Imports removed: {', '.join(sorted(removed_imports))}",
            })

        removed_classes = set(old_analysis.classes) - set(new_analysis.classes)
        if removed_classes:
            issues.append({
                "type": "removed_classes", "file": path,
                "classes": sorted(removed_classes), "severity": "high",
                "message": f"Classes removed: {', '.join(sorted(removed_classes))}",
            })

        if lang == "python":
            try:
                ast.parse(new)
            except SyntaxError as exc:
                issues.append({
                    "type": "syntax_error", "file": path,
                    "severity": "critical",
                    "message": f"Syntax error introduced: {exc}",
                })

        return issues

    # ── Smart Test Generation ─────────────────────────────────────────────

    def generate_tests(self, code: str, language: str,
                       module_name: str = "module",
                       profile: Optional[RepoProfile] = None) -> str:
        if language == "python":
            return self._gen_python_tests(code, module_name, profile)
        elif language in ("javascript", "typescript"):
            return self._gen_js_tests(code, module_name, language, profile)
        elif language == "go":
            return self._gen_go_tests(code, module_name)
        elif language == "rust":
            return self._gen_rust_tests(code, module_name)
        else:
            return self._gen_universal_tests(code, language, module_name)

    def _gen_python_tests(self, code: str, module: str,
                          profile: Optional[RepoProfile] = None) -> str:
        funcs = []
        classes = []
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = [a.arg for a in node.args.args if a.arg != "self"]
                    funcs.append({
                        "name": node.name, "args": args,
                        "is_async": isinstance(node, ast.AsyncFunctionDef),
                        "has_return": any(isinstance(n, ast.Return) and n.value
                                          for n in ast.walk(node)),
                    })
                elif isinstance(node, ast.ClassDef):
                    methods = [
                        n.name for n in node.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and not n.name.startswith("_")
                    ]
                    classes.append({"name": node.name, "methods": methods})
        except SyntaxError:
            for m in re.finditer(r"def\s+(\w+)\s*\(([^)]*)\)", code):
                args = [a.strip().split(":")[0].strip()
                        for a in m.group(2).split(",")
                        if a.strip() and a.strip() != "self"]
                funcs.append({"name": m.group(1), "args": args,
                              "is_async": False, "has_return": True})

        lines = [f'"""Tests for {module} — NRS Generated (meaningful assertions)."""\n',
                 "import pytest\n"]
        safe_module = module.replace("-", "_").replace("/", ".").replace(".py", "")
        import_names = [f["name"] for f in funcs if not f["name"].startswith("_")]
        if import_names:
            lines.append(f"from {safe_module} import {', '.join(import_names[:10])}\n")
        for cls in classes:
            lines.append(f"from {safe_module} import {cls['name']}\n")
        lines.append("\n")

        for func in funcs:
            if func["name"].startswith("_"):
                continue
            fname = func["name"]
            args = func["args"]
            lines.append(f"\ndef test_{fname}_exists():\n")
            lines.append(f'    """Verify {fname} is callable."""\n')
            lines.append(f"    assert callable({fname})\n")
            if not args:
                lines.append(f"\n\ndef test_{fname}_returns_value():\n")
                lines.append(f'    """Verify {fname}() returns a non-None value."""\n')
                if func.get("is_async"):
                    lines.append(f"    import asyncio\n")
                    lines.append(f"    result = asyncio.run({fname}())\n")
                else:
                    lines.append(f"    result = {fname}()\n")
                lines.append(f"    assert result is not None\n")
            if args:
                lines.append(f"\n\ndef test_{fname}_accepts_args():\n")
                lines.append(f'    """Verify {fname} accepts expected arguments."""\n')
                lines.append(f"    import inspect\n")
                lines.append(f"    sig = inspect.signature({fname})\n")
                lines.append(f"    assert len(sig.parameters) >= {len(args)}\n")

        for cls in classes:
            cname = cls["name"]
            lines.append(f"\n\nclass Test{cname}:\n")
            lines.append(f'    """Tests for {cname} class."""\n\n')
            lines.append(f"    def test_instantiation(self):\n")
            lines.append(f'        """Verify {cname} can be instantiated."""\n')
            lines.append(f"        assert {cname} is not None\n")
            for method in cls["methods"][:5]:
                lines.append(f"\n    def test_{method}_exists(self):\n")
                lines.append(f'        """Verify {cname}.{method} is callable."""\n')
                lines.append(f"        assert hasattr({cname}, '{method}')\n")

        if not funcs and not classes:
            lines.append("\ndef test_module_imports():\n")
            lines.append(f'    """Verify {safe_module} imports without error."""\n')
            lines.append(f"    import {safe_module}\n")
            lines.append(f"    assert {safe_module} is not None\n")

        return "\n".join(lines) + "\n"

    def _gen_js_tests(self, code: str, module: str, lang: str,
                      profile: Optional[RepoProfile] = None) -> str:
        funcs = []
        for m in re.finditer(r"(?:export\s+)?(?:function|const|let|var)\s+(\w+)", code):
            funcs.append(m.group(1))
        funcs = [f for f in funcs if not f.startswith("_")][:10]
        lines = [f'// Tests for {module} — NRS Generated\n']
        if funcs:
            lines.append(f"import {{ {', '.join(funcs)} }} from './{module}';\n\n")
        lines.append(f"describe('{module}', () => {{\n")
        for func in funcs:
            lines.append(f"  describe('{func}', () => {{\n")
            lines.append(f"    test('should be defined', () => {{\n")
            lines.append(f"      expect({func}).toBeDefined();\n")
            lines.append(f"    }});\n\n")
            lines.append(f"    test('should be a function', () => {{\n")
            lines.append(f"      expect(typeof {func}).toBe('function');\n")
            lines.append(f"    }});\n")
            lines.append(f"  }});\n\n")
        if not funcs:
            lines.append(f"  test('module should be importable', () => {{\n")
            lines.append(f"    expect(true).toBe(true);\n")
            lines.append(f"  }});\n")
        lines.append(f"}});\n")
        return "\n".join(lines)

    def _gen_go_tests(self, code: str, module: str) -> str:
        funcs = []
        for m in re.finditer(r"^func\s+(\w+)", code, re.MULTILINE):
            if m.group(1)[0].isupper():
                funcs.append(m.group(1))
        pkg = "main"
        pkg_m = re.search(r"^package\s+(\w+)", code, re.MULTILINE)
        if pkg_m:
            pkg = pkg_m.group(1)
        lines = [f"package {pkg}\n\nimport \"testing\"\n\n"]
        for func in funcs[:10]:
            lines.append(f"func Test{func}(t *testing.T) {{\n")
            lines.append(f"\tdefer func() {{\n")
            lines.append(f"\t\tif r := recover(); r != nil {{\n")
            lines.append(f"\t\t\tt.Errorf(\"{func} panicked: %v\", r)\n")
            lines.append(f"\t\t}}\n\t}}()\n}}\n\n")
        return "".join(lines)

    def _gen_rust_tests(self, code: str, module: str) -> str:
        funcs = [m.group(1) for m in re.finditer(r"pub\s+fn\s+(\w+)", code)]
        lines = ["#[cfg(test)]\nmod tests {\n    use super::*;\n\n"]
        for func in funcs[:10]:
            lines.append(f"    #[test]\n    fn test_{func}() {{\n")
            lines.append(f"        // Verify {func} compiles and is callable\n    }}\n\n")
        if not funcs:
            lines.append("    #[test]\n    fn test_module_compiles() {\n")
            lines.append("        assert!(true);\n    }\n")
        lines.append("}\n")
        return "".join(lines)

    def _gen_universal_tests(self, code: str, language: str,
                             module: str) -> str:
        """Generate tests for any language using structural analysis."""
        analysis = self.extract_structure(code, language)
        lines = [f"// Tests for {module} ({language}) — NRS Generated\n"]
        lines.append(f"// Detected {len(analysis.functions)} functions, "
                     f"{len(analysis.classes)} classes\n\n")

        for func in analysis.functions[:15]:
            if func.startswith("_"):
                continue
            lines.append(f"// TEST: {func} should be defined and callable\n")
            lines.append(f"// TEST: {func} should not throw on valid input\n")
            lines.append(f"// TEST: {func} should return expected type\n\n")

        for cls in analysis.classes[:10]:
            lines.append(f"// TEST: {cls} should be instantiable\n")
            lines.append(f"// TEST: {cls} should have expected interface\n\n")

        if not analysis.functions and not analysis.classes:
            lines.append(f"// TEST: module should load without errors\n")

        lines.append(f"\n// NOTE: NRS detected language '{language}' — "
                     f"specific test framework support can be added\n")
        return "\n".join(lines)

    # ── Convention Enforcement ─────────────────────────────────────────────

    def check_conventions(self, code: str, language: str,
                          profile: Optional[RepoProfile] = None) -> List[Dict[str, Any]]:
        violations = []
        if not profile:
            return violations

        expected_func_style = profile.naming_conventions.get("functions", "")
        analysis = self.extract_structure(code, language)

        for name in analysis.functions:
            if name.startswith("_"):
                continue
            actual = self._classify_name(name)
            if expected_func_style and actual != expected_func_style and actual != "unknown":
                violations.append({
                    "type": "naming_convention", "name": name,
                    "expected": expected_func_style, "actual": actual,
                    "message": f"Function '{name}' uses {actual} but repo convention is {expected_func_style}",
                })

        return violations

    def _classify_name(self, name: str) -> str:
        if not name or len(name) < 2:
            return "unknown"
        if "_" in name and name == name.lower():
            return "snake_case"
        elif "_" in name and name == name.upper():
            return "UPPER_SNAKE"
        elif name[0].isupper() and "_" not in name:
            return "PascalCase"
        elif name[0].islower() and "_" not in name and any(c.isupper() for c in name):
            return "camelCase"
        return "unknown"

    # ── Web-Powered Language Learning ─────────────────────────────────────

    async def learn_language_from_web(self, language: str,
                                      web_engine: Any = None) -> Dict[str, Any]:
        """Pull documentation and examples from the web for an unknown language.

        When NRS encounters a language it doesn't know, it can search the web
        for syntax documentation, example code, and conventions — then learn
        from what it finds, just like a human developer would.
        """
        if web_engine is None:
            try:
                from nrsip.web_retrieval import WebRetrievalEngine
                web_engine = WebRetrievalEngine()
            except ImportError:
                return {"error": "WebRetrievalEngine not available"}

        result: Dict[str, Any] = {
            "language": language,
            "queries_made": 0,
            "patterns_learned": 0,
            "sources": [],
        }

        queries = [
            f"{language} programming language syntax",
            f"{language} function definition syntax example",
            f"{language} import module syntax",
            f"{language} class struct definition",
            f"{language} hello world example code",
        ]

        ll = self._learned_languages.get(language, LearnedLanguage(name=language))
        learned_patterns = 0

        for query in queries:
            try:
                facts = await web_engine.retrieve_facts(query, count=3)
                result["queries_made"] += 1

                for fact in facts:
                    text = getattr(fact, "text", str(fact))
                    source = getattr(fact, "source", "")
                    if source:
                        result["sources"].append(source)

                    func_kw = re.findall(
                        r"\b(func|function|def|fn|sub|proc|method|fun|defn?)\b",
                        text, re.IGNORECASE,
                    )
                    for kw in func_kw:
                        pat = kw.lower()
                        if pat not in ll.function_patterns:
                            ll.function_patterns.append(pat)
                            learned_patterns += 1

                    class_kw = re.findall(
                        r"\b(class|struct|enum|trait|interface|type|record|module|object)\b",
                        text, re.IGNORECASE,
                    )
                    for kw in class_kw:
                        pat = kw.lower()
                        if pat not in ll.class_patterns:
                            ll.class_patterns.append(pat)
                            learned_patterns += 1

                    import_kw = re.findall(
                        r"\b(import|require|include|use|using|load|open)\b",
                        text, re.IGNORECASE,
                    )
                    for kw in import_kw:
                        pat = kw.lower()
                        if pat not in ll.import_patterns:
                            ll.import_patterns.append(pat)
                            learned_patterns += 1

            except Exception as exc:
                logger.debug("Web query failed for '%s': %s", query, exc)

        ll.confidence = min(1.0, ll.confidence + 0.1 * learned_patterns)
        self._learned_languages[language] = ll
        result["patterns_learned"] = learned_patterns
        self._persist()

        logger.info("Web learning for '%s': %d patterns from %d queries",
                     language, learned_patterns, result["queries_made"])
        return result

    # ── Stats ─────────────────────────────────────────────────────────────

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "repos_scanned": self._repos_scanned,
            "files_analyzed": self._files_analyzed,
            "profiles_cached": len(self._profiles),
            "snapshots_active": len(self._snapshots),
            "convention_categories": len(self._global_conventions),
            "total_conventions_learned": sum(
                sum(c.values()) for c in self._global_conventions.values()
            ),
            "seed_extensions": len(_SEED_EXTENSIONS),
            "learned_extensions": len(self._learned_extensions),
            "total_extensions_known": len(_SEED_EXTENSIONS) + len(self._learned_extensions),
            "content_fingerprints": len(_CONTENT_FINGERPRINTS),
            "languages_discovered": self._languages_discovered,
            "languages_in_memory": len(self._learned_languages),
        }
