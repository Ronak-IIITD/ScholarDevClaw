"""
Mapping engine — maps research specs to real code locations.

Uses AST-extracted elements from tree-sitter analysis to find exact code
locations (classes, functions, methods, imports) that match a research spec's
target_patterns.  Provides three match tiers:

1. **Exact match** — element name equals a target pattern
2. **Fuzzy match** — substring, case-insensitive, or code-snippet matching
3. **Import match** — imported module/names matching target patterns

When an ``llm_assistant`` is provided, an optional fourth tier performs
LLM-powered semantic matching for cases where naming conventions differ
from the target patterns.

All public dataclasses (``InsertionPoint``, ``MappingResult``, etc.) and
the ``MappingEngine`` constructor signature are fully backward-compatible
with existing callers in ``pipeline.py``, ``cli.py``, ``server.py``,
``experiment/__init__.py``, and ``critic/__init__.py``.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes — fully backward-compatible
# ---------------------------------------------------------------------------


@dataclass
class InsertionPoint:
    file: str
    line: int
    current_code: str
    replacement_required: bool
    context: dict = field(default_factory=dict)


@dataclass
class CompatibilityIssue:
    location: str
    issue: str
    severity: str


@dataclass
class ValidationResult:
    passed: bool
    issues: list[CompatibilityIssue] = field(default_factory=list)


@dataclass
class MappingResult:
    targets: list[InsertionPoint]
    strategy: str
    confidence: int
    research_spec: dict
    confidence_breakdown: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pattern matching helpers
# ---------------------------------------------------------------------------

# Patterns that indicate a code snippet contains a specific construct
# (used for fuzzy matching when element names don't directly match).
_CODE_PATTERN_ALIASES: dict[str, list[str]] = {
    "layernorm": ["LayerNorm", "layer_norm", "nn.LayerNorm", "LlamaRMSNorm", "RMSNorm"],
    "nn.layernorm": ["LayerNorm", "layer_norm", "nn.LayerNorm"],
    "nn.gelu": ["GELU", "gelu", "nn.GELU"],
    "gelu": ["GELU", "gelu", "nn.GELU"],
    "self.ln_1": ["ln_1", "self.ln_1", "layer_norm_1", "norm1"],
    "self.ln_2": ["ln_2", "self.ln_2", "layer_norm_2", "norm2"],
    # Normalized twins (lookup strips "self." — without these the self.* keys are dead).
    "ln_1": ["ln_1", "self.ln_1", "layer_norm_1", "norm1", "ln_f", "final_norm"],
    "ln_2": ["ln_2", "self.ln_2", "layer_norm_2", "norm2"],
    "self.c_attn": ["c_attn", "self.c_attn", "qkv_proj"],
    "c_attn": ["c_attn", "self.c_attn", "qkv_proj", "qkv", "wqkv"],
    "self.q_proj": ["q_proj", "self.q_proj", "query_proj"],
    "self.k_proj": ["k_proj", "self.k_proj", "key_proj"],
    # Generic Llama-style projections (qknorm/gqa map the whole attention block).
    "q_proj": ["q_proj", "self.q_proj", "query_proj", "wq", "v_proj", "o_proj"],
    "k_proj": ["k_proj", "self.k_proj", "key_proj", "wk", "v_proj", "o_proj"],
    "v_proj": ["v_proj", "value_proj", "wv", "q_proj", "k_proj", "o_proj"],
    "self.wpe": ["wpe", "position_embedding", "pos_embed"],
    "wpe": ["wpe", "position_embedding", "pos_embed", "wte", "rotary", "rope"],
    "nn.embedding": ["nn.Embedding", "Embedding"],
    "nn.dropout": ["nn.Dropout", "Dropout"],
    "self.drop": ["self.drop", "dropout", "self.attn_dropout", "self.resid_dropout"],
    "self.flash": ["flash", "flash_attn", "flash_attention"],
    "flash_attn": ["flash", "flash_attn", "flash_attention", "sdpa", "scaled_dot_product"],
    "self.gelu = nn.gelu()": ["GELU", "gelu", "nn.GELU"],
    "self.mlp": ["mlp", "self.mlp", "feedforward", "ffn"],
    # Llama-style MLP sublayers map to the MLP block for swiglu/geglu.
    "mlp": ["mlp", "self.mlp", "feedforward", "ffn", "gate_proj", "up_proj", "down_proj"],
    "c_fc": ["c_fc", "gate_proj", "up_proj", "fc_in"],
    "n_head": ["n_head", "n_heads", "num_heads", "n_kv_heads", "num_key_value_heads"],
    # NOTE: no "configure_optimizers" alias — it is the method that *creates*
    # the optimizer, not an AdamW reference, and it caused the lion spec to
    # rename GPT.configure_optimizers while train.py still called it.
    "adamw": ["adamw", "adam", "fused_adamw"],
    "get_lr": ["get_lr", "get_learning_rate", "lr_schedule"],
    # NOTE: no broad "learning_rate" alias — "scheduler" matched
    # build_scheduler() in the cosine benchmark fixture and regressed
    # benchmarks/runner.py (candidate train.py instead of new module).
}


def _alias_lookup(norm_pattern: str) -> list[str]:
    """Look up aliases by normalized pattern.

    Legacy keys are stored with ``self.`` prefixes but lookup normalizes
    them away, so resolve against both raw and normalized keys.
    """
    seen: set[str] = set()
    merged: list[str] = []
    for key in (norm_pattern, f"self.{norm_pattern}"):
        for alias in _CODE_PATTERN_ALIASES.get(key, []):
            if alias not in seen:
                seen.add(alias)
                merged.append(alias)
    return merged


def _normalise(s: str) -> str:
    """Lower-case and strip common prefixes like 'class ', 'self.'."""
    return s.lower().replace("class ", "").replace("self.", "").strip()


def _exact_match(element_name: str, pattern: str) -> bool:
    """Return *True* when *element_name* exactly equals *pattern* (case-sensitive)."""
    return element_name == pattern


def _fuzzy_match(element_name: str, pattern: str) -> bool:
    """Return *True* when *element_name* matches *pattern* via case-insensitive
    substring or known alias expansion.

    Matching is deliberately one-directional: the pattern (or one of its
    aliases) must appear inside the element name, never the reverse.  The
    reverse direction let short element names match long patterns — e.g.
    ``step`` matched ``StepLR`` and renamed Lion's ``step`` method to
    ``CosineAnnealingWarmup``.  Empty patterns match nothing.
    """
    norm_name = _normalise(element_name)
    norm_pat = _normalise(pattern)
    if not norm_name or not norm_pat:
        return False

    # Direct substring (case-insensitive)
    if norm_pat in norm_name:
        return True

    # Alias expansion — check if any alias of the pattern matches the name
    aliases = _alias_lookup(norm_pat)
    for alias in aliases:
        norm_alias = _normalise(alias)
        if norm_alias and norm_alias in norm_name:
            return True

    return False


def _snippet_match(code_snippet: str, pattern: str) -> bool:
    """Return *True* when *pattern* appears inside a code snippet."""
    if not code_snippet:
        return False
    return pattern.lower() in code_snippet.lower()


def _import_matches(module: str, names: Sequence[str], pattern: str) -> bool:
    """Return *True* when an import statement references *pattern*."""
    norm_pat = pattern.lower()
    if norm_pat in module.lower():
        return True
    for name in names:
        if norm_pat in name.lower():
            return True
    return False


# ---------------------------------------------------------------------------
# Element accessor helpers — handle both CodeElement dataclass instances
# and raw dicts (from API server's request.repoAnalysis).
# ---------------------------------------------------------------------------


def _el_attr(element: Any, key: str, default: Any = "") -> Any:
    if isinstance(element, dict):
        return element.get(key, default)
    return getattr(element, key, default)


# ---------------------------------------------------------------------------
# Mapping engine
# ---------------------------------------------------------------------------


class MappingEngine:
    """Maps a research spec onto real code locations in a repository.

    Parameters
    ----------
    repo_analysis : dict
        The ``__dict__`` of a ``RepoAnalysis`` dataclass (from tree-sitter
        analyzer).  Expected keys: ``elements``, ``imports``, ``patterns``,
        ``frameworks``.  Missing keys are tolerated gracefully.
    research_spec : dict
        A spec dict from ``PAPER_SPECS`` or ``ResearchExtractor.get_spec()``.
        Expected shape: ``{"changes": {"target_patterns": [...], "replacement": ...}, ...}``.
    llm_assistant : optional
        An ``LLMResearchAssistant`` instance for semantic matching fallback.
        When ``None``, LLM matching is skipped.
    """

    def __init__(
        self,
        repo_analysis: dict,
        research_spec: dict,
        *,
        llm_assistant: Any = None,
    ):
        self.repo_analysis = repo_analysis
        self.research_spec = research_spec
        self.llm_assistant = llm_assistant

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def map(self) -> MappingResult:
        targets = self._find_target_locations()
        validation = self._validate_compatibility(targets)
        strategy = self._select_strategy(targets, validation)
        confidence_breakdown = self._calculate_confidence_breakdown(validation, targets)
        confidence = int(confidence_breakdown.get("total", 0))

        return MappingResult(
            targets=targets,
            strategy=strategy,
            confidence=confidence,
            research_spec=self.research_spec,
            confidence_breakdown=confidence_breakdown,
        )

    # ------------------------------------------------------------------
    # Target location finding — the core rewrite
    # ------------------------------------------------------------------

    def _find_target_locations(self) -> list[InsertionPoint]:
        """Find code locations that match the spec's ``target_patterns``.

        Search order:
        1. Exact element name matches (highest confidence)
        2. Fuzzy element name / snippet matches
        3. Import-statement matches (for patterns like ``nn.LayerNorm``)
        4. LLM semantic matching (if assistant available, no matches yet)
        5. Graceful empty return (never fabricates locations)
        """
        changes = self.research_spec.get("changes", {})
        target_patterns: list[str] = changes.get("target_patterns", [])
        replacement: str = changes.get("replacement", "")

        if not target_patterns:
            return []

        elements = self.repo_analysis.get("elements", [])
        imports = self.repo_analysis.get("imports", [])

        # Separate patterns into class-like (start with uppercase or "class ")
        # and reference-like (e.g. "self.ln_1", "nn.GELU").
        class_patterns: list[str] = []
        ref_patterns: list[str] = []
        for pat in target_patterns:
            stripped = pat.replace("class ", "").strip()
            if stripped and stripped[0].isupper() and "." not in pat:
                class_patterns.append(pat)
            else:
                ref_patterns.append(pat)

        seen: set[tuple[str, int]] = set()  # (file, line) dedup
        targets: list[InsertionPoint] = []

        # ---- Tier 1: Exact matches on elements ----
        for element in elements:
            el_name = _el_attr(element, "name", "")
            el_type = _el_attr(element, "type", "")
            el_file = _el_attr(element, "file", "")
            el_line = _el_attr(element, "line", 0)
            el_parent = _el_attr(element, "parent_class")

            for pattern in target_patterns:
                if _exact_match(el_name, pattern) or _exact_match(f"class {el_name}", pattern):
                    key = (el_file, el_line)
                    if key not in seen:
                        seen.add(key)
                        targets.append(
                            self._make_insertion_point(
                                file=el_file,
                                line=el_line,
                                current_code=el_name,
                                replacement=replacement,
                                component_type=el_type,
                                match_tier="exact",
                                pattern=pattern,
                                parent_class=el_parent,
                            )
                        )

        # ---- Tier 2: Fuzzy matches on elements ----
        for element in elements:
            el_name = _el_attr(element, "name", "")
            el_type = _el_attr(element, "type", "")
            el_file = _el_attr(element, "file", "")
            el_line = _el_attr(element, "line", 0)
            el_parent = _el_attr(element, "parent_class")
            el_snippet = _el_attr(element, "code_snippet", "")

            key = (el_file, el_line)
            if key in seen:
                continue

            for pattern in target_patterns:
                if _fuzzy_match(el_name, pattern):
                    seen.add(key)
                    targets.append(
                        self._make_insertion_point(
                            file=el_file,
                            line=el_line,
                            current_code=el_name,
                            replacement=replacement,
                            component_type=el_type,
                            match_tier="fuzzy_name",
                            pattern=pattern,
                            parent_class=el_parent,
                        )
                    )
                    break
                if el_snippet and _snippet_match(el_snippet, pattern):
                    seen.add(key)
                    targets.append(
                        self._make_insertion_point(
                            file=el_file,
                            line=el_line,
                            current_code=el_name,
                            replacement=replacement,
                            component_type=el_type,
                            match_tier="fuzzy_snippet",
                            pattern=pattern,
                            parent_class=el_parent,
                        )
                    )
                    break

        # ---- Tier 3: Import matches ----
        for imp in imports:
            imp_module = _el_attr(imp, "module", "")
            imp_names = _el_attr(imp, "names", [])
            imp_file = _el_attr(imp, "file", "")
            imp_line = _el_attr(imp, "line", 0)

            key = (imp_file, imp_line)
            if key in seen:
                continue

            for pattern in target_patterns:
                if _import_matches(imp_module, imp_names, pattern):
                    seen.add(key)
                    targets.append(
                        self._make_insertion_point(
                            file=imp_file,
                            line=imp_line,
                            current_code=f"import {imp_module}"
                            + (f" ({', '.join(imp_names)})" if imp_names else ""),
                            replacement=replacement,
                            component_type="import",
                            match_tier="import",
                            pattern=pattern,
                        )
                    )
                    break

        # ---- Tier 3.5: Text scan for usage patterns (self.*, nn.*) ----
        # Some target patterns (e.g. "self.wpe", "nn.GELU") are usage
        # patterns inside method bodies that don't appear as element names
        # or imports.  Do a lightweight text scan when we have a root_path.
        usage_patterns = [
            p
            for p in target_patterns
            if "." in p and p not in {t.context.get("matched_pattern") for t in targets}
        ]
        if usage_patterns:
            text_targets = self._text_scan_for_patterns(usage_patterns, replacement, seen)
            targets.extend(text_targets)

        # ---- Tier 4: Legacy architecture.models path (backward compat) ----
        # Some callers (tests, API) may provide an ``architecture`` dict with
        # ``models[].components`` instead of real AST elements.  Check this
        # path so those callers keep working.
        if not targets:
            legacy_targets = self._search_legacy_architecture(target_patterns, replacement)
            targets.extend(legacy_targets)

        # ---- Tier 5: LLM semantic matching (optional) ----
        if not targets and self.llm_assistant is not None:
            llm_targets = self._llm_semantic_match(elements, target_patterns, replacement)
            targets.extend(llm_targets)

        if targets:
            logger.info(
                "Mapping found %d target(s) across %d unique file(s)",
                len(targets),
                len({t.file for t in targets}),
            )
        else:
            logger.warning(
                "Mapping found no targets for patterns: %s",
                target_patterns,
            )

        return targets

    # ------------------------------------------------------------------
    # Text scan for usage patterns (self.*, nn.*, etc.)
    # ------------------------------------------------------------------

    def _text_scan_for_patterns(
        self,
        patterns: list[str],
        replacement: str,
        seen: set,
    ) -> list[InsertionPoint]:
        """Scan source files for usage patterns that appear inside method bodies.

        This covers patterns like ``self.wpe``, ``nn.GELU``, ``nn.Embedding``
        that aren't element names or imports but do appear in source code.
        Uses the ``root_path`` from repo_analysis if available.
        """
        targets: list[InsertionPoint] = []
        root_path = self.repo_analysis.get("root_path")
        if root_path is None:
            return targets

        root = Path(root_path) if not isinstance(root_path, Path) else root_path
        if not root.is_dir():
            return targets

        # Determine which files to scan from elements
        element_files: set[str] = set()
        for el in self.repo_analysis.get("elements", []):
            f = _el_attr(el, "file", "")
            if f:
                element_files.add(f)

        # If no element files, scan .py files in root
        if not element_files:
            for py_file in root.rglob("*.py"):
                if "__pycache__" not in str(py_file):
                    try:
                        rel = str(py_file.relative_to(root))
                        element_files.add(rel)
                    except ValueError:
                        pass

        # Keep scanning until each pattern has at least one insertion point.
        patterns_to_find = list(patterns)

        for rel_file in element_files:
            if not patterns_to_find:
                break

            full_path = root / rel_file
            if not full_path.is_file():
                continue

            try:
                content = full_path.read_text(errors="replace")
            except OSError:
                continue

            lines = content.split("\n")
            matched_this_file: set[str] = set()

            # Single pass over lines, checking all remaining patterns.
            for i, line in enumerate(lines, 1):
                if len(matched_this_file) == len(patterns_to_find):
                    break

                for pattern in patterns_to_find:
                    if pattern in matched_this_file or pattern not in line:
                        continue

                    key = (rel_file, i)
                    if key in seen:
                        continue

                    seen.add(key)
                    targets.append(
                        self._make_insertion_point(
                            file=rel_file,
                            line=i,
                            current_code=line.strip(),
                            replacement=replacement,
                            component_type="usage",
                            match_tier="text_scan",
                            pattern=pattern,
                        )
                    )
                    # Only report the first non-seen occurrence per pattern.
                    matched_this_file.add(pattern)

            # Do not look for already matched patterns in subsequent files.
            patterns_to_find = [p for p in patterns_to_find if p not in matched_this_file]

        return targets

    # ------------------------------------------------------------------
    # LLM semantic matching
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Legacy architecture.models backward compatibility
    # ------------------------------------------------------------------

    def _search_legacy_architecture(
        self, target_patterns: list[str], replacement: str
    ) -> list[InsertionPoint]:
        """Search the old-style ``architecture.models[].components`` dict.

        This preserves backward compatibility with callers that provide an
        ``architecture`` key instead of real ``elements``.
        """
        targets: list[InsertionPoint] = []
        models = self.repo_analysis.get("architecture", {}).get("models", [])

        for model in models:
            model_file = model.get("file", "")
            components = model.get("components", {})

            # Check individual component fields
            for comp_key, comp_val in components.items():
                if not isinstance(comp_val, str):
                    # Could be a list (e.g. custom_norms)
                    if isinstance(comp_val, list):
                        for item in comp_val:
                            if not isinstance(item, str):
                                continue
                            for pattern in target_patterns:
                                if pattern.lower() in item.lower():
                                    targets.append(
                                        self._make_insertion_point(
                                            file=model_file,
                                            line=1,
                                            current_code=item,
                                            replacement=replacement,
                                            component_type=comp_key,
                                            match_tier="legacy_architecture",
                                            pattern=pattern,
                                        )
                                    )
                    continue

                for pattern in target_patterns:
                    if pattern.lower() in comp_val.lower():
                        targets.append(
                            self._make_insertion_point(
                                file=model_file,
                                line=1,
                                current_code=comp_val,
                                replacement=replacement,
                                component_type=comp_key,
                                match_tier="legacy_architecture",
                                pattern=pattern,
                            )
                        )

        return targets

    # ------------------------------------------------------------------
    # LLM semantic matching
    # ------------------------------------------------------------------

    def _llm_semantic_match(
        self,
        elements: list[Any],
        target_patterns: list[str],
        replacement: str,
    ) -> list[InsertionPoint]:
        """Use LLM to semantically match elements to target patterns.

        Sends the element list and target patterns to the LLM and asks it to
        identify which elements are semantically related to the patterns even
        if the names don't overlap lexically.
        """
        targets: list[InsertionPoint] = []
        if not elements:
            return targets

        try:
            spec_name = self.research_spec.get("algorithm", {}).get("name", replacement)
            spec_replaces = self.research_spec.get("algorithm", {}).get("replaces", "")
            spec_category = self.research_spec.get("algorithm", {}).get("category", "")
            repo_analysis = {
                "elements": [
                    {
                        "index": i,
                        "name": _el_attr(el, "name", ""),
                        "type": _el_attr(el, "type", ""),
                        "file": _el_attr(el, "file", ""),
                        "line": _el_attr(el, "line", 0),
                        "parent_class": _el_attr(el, "parent_class"),
                        "snippet": str(_el_attr(el, "code_snippet", "") or "")[:160],
                    }
                    for i, el in enumerate(elements[:200])
                ]
            }
            paper_spec = {
                "algorithm": {
                    "name": spec_name,
                    "replaces": spec_replaces,
                    "category": spec_category,
                },
                "changes": {
                    "target_patterns": target_patterns,
                    "replacement": replacement,
                },
            }
            system = (
                "You are a code mapping engine. Given a paper spec and a codebase, identify "
                "the EXACT file paths and line ranges to modify. Return JSON only."
            )
            prompt = (
                f"Paper: {json.dumps(paper_spec, ensure_ascii=True)}\n"
                f"Codebase analysis: {json.dumps(repo_analysis, ensure_ascii=True)}\n\n"
                'Return JSON with the shape {"targets": [{"index": <int>, "file": <str>, '
                '"start_line": <int>, "end_line": <int>, "reason": <str>, "confidence": <0-1>}]}.\n'
                "Only use file paths and line numbers that already appear in the supplied codebase analysis. "
                "Confidence below 0.7 means the mapping is uncertain. Return an empty targets array when nothing matches."
            )

            matches: list[dict[str, Any]] = []
            if hasattr(self.llm_assistant, "generate_json"):
                payload = self.llm_assistant.generate_json(
                    prompt,
                    system=system,
                    max_tokens=2048,
                    temperature=0.0,
                )
                if isinstance(payload, dict):
                    raw_targets = payload.get("targets", [])
                    if isinstance(raw_targets, list):
                        matches = [match for match in raw_targets if isinstance(match, dict)]
                elif isinstance(payload, list):
                    matches = [match for match in payload if isinstance(match, dict)]

            if not matches:
                analysis = self.llm_assistant.analyse_code(
                    prompt,
                    focus="Return JSON only with mapping targets and confidence scores.",
                )
                raw = getattr(analysis, "raw_response", "")
                matches = self._parse_llm_matches(raw)

            for match in matches:
                idx = match.get("index")
                reason = match.get("reason", "LLM semantic match")
                confidence = float(match.get("confidence", 0.5))
                if idx is None or not isinstance(idx, int):
                    continue
                if idx < 0 or idx >= len(elements):
                    continue

                el = elements[idx]
                start_line = int(match.get("start_line") or _el_attr(el, "line", 0))
                end_line = int(match.get("end_line") or start_line)
                targets.append(
                    self._make_insertion_point(
                        file=_el_attr(el, "file", ""),
                        line=start_line,
                        current_code=_el_attr(el, "name", ""),
                        replacement=replacement,
                        component_type=_el_attr(el, "type", ""),
                        match_tier="llm_semantic",
                        pattern=", ".join(target_patterns),
                        parent_class=_el_attr(el, "parent_class"),
                        extra_context={
                            "llm_reason": reason,
                            "llm_confidence": confidence,
                            "end_line": end_line,
                        },
                    )
                )

            if targets:
                logger.info("LLM semantic matching found %d target(s)", len(targets))

        except Exception as exc:
            logger.warning("LLM semantic matching failed: %s", exc)

        return targets

    @staticmethod
    def _parse_llm_matches(raw: str) -> list[dict[str, Any]]:
        """Extract a JSON array from LLM output, tolerating fenced blocks."""
        import json

        if not raw:
            return []

        parsed_object = None
        try:
            parsed_object = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            parsed_object = None
        if isinstance(parsed_object, dict):
            targets = parsed_object.get("targets", [])
            if isinstance(targets, list):
                return [item for item in targets if isinstance(item, dict)]
        if isinstance(parsed_object, list):
            return [item for item in parsed_object if isinstance(item, dict)]

        # Try to find a JSON array in the response
        # Handle ```json ... ``` fenced blocks
        fenced_object = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if fenced_object:
            try:
                payload = json.loads(fenced_object.group(1))
                targets = payload.get("targets", []) if isinstance(payload, dict) else []
                if isinstance(targets, list):
                    return [item for item in targets if isinstance(item, dict)]
            except (json.JSONDecodeError, ValueError, AttributeError):
                pass
        fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", raw, re.DOTALL)
        if fenced:
            try:
                payload = json.loads(fenced.group(1))
                if isinstance(payload, list):
                    return cast(list[dict[str, Any]], payload)
            except (json.JSONDecodeError, ValueError):
                pass

        brace = re.search(r"\{.*\}", raw, re.DOTALL)
        if brace:
            try:
                payload = json.loads(brace.group(0))
                targets = payload.get("targets", []) if isinstance(payload, dict) else []
                if isinstance(targets, list) and targets:
                    return [item for item in targets if isinstance(item, dict)]
            except (json.JSONDecodeError, ValueError, AttributeError):
                pass

        # Try to find a bare JSON array
        bracket = re.search(r"\[.*?\]", raw, re.DOTALL)
        if bracket:
            try:
                payload = json.loads(bracket.group(0))
                if isinstance(payload, list):
                    return cast(list[dict[str, Any]], payload)
            except (json.JSONDecodeError, ValueError):
                pass

        return []

    # ------------------------------------------------------------------
    # Helper to build InsertionPoint with rich context
    # ------------------------------------------------------------------

    @staticmethod
    def _make_insertion_point(
        *,
        file: str,
        line: int,
        current_code: str,
        replacement: str,
        component_type: str,
        match_tier: str,
        pattern: str,
        parent_class: str | None = None,
        extra_context: dict | None = None,
    ) -> InsertionPoint:
        context: dict[str, Any] = {
            "component_type": component_type,
            "replacement": replacement,
            "original": current_code,
            "match_tier": match_tier,
            "matched_pattern": pattern,
        }
        if parent_class:
            context["parent_class"] = parent_class
        if extra_context:
            context.update(extra_context)

        return InsertionPoint(
            file=file,
            line=line,
            current_code=current_code,
            replacement_required=True,
            context=context,
        )

    # ------------------------------------------------------------------
    # Compatibility validation
    # ------------------------------------------------------------------

    def _validate_compatibility(self, targets: list[InsertionPoint]) -> ValidationResult:
        issues: list[CompatibilityIssue] = []

        for target in targets:
            original = target.context.get("original", "")
            replacement = target.context.get("replacement", "")

            # Same-name replacement is a no-op
            if original and replacement and original == replacement:
                issues.append(
                    CompatibilityIssue(
                        location=f"{target.file}:{target.line}",
                        issue=f"Same replacement: {original} -> {replacement}",
                        severity="error",
                    )
                )

            # Warn if replacing inside a test file
            if target.file and (
                target.file.startswith("test_")
                or "/tests/" in target.file
                or "/test/" in target.file
            ):
                issues.append(
                    CompatibilityIssue(
                        location=f"{target.file}:{target.line}",
                        issue=f"Target is in a test file: {target.file}",
                        severity="warning",
                    )
                )

        return ValidationResult(
            passed=all(i.severity != "error" for i in issues),
            issues=issues,
        )

    # ------------------------------------------------------------------
    # Strategy selection
    # ------------------------------------------------------------------

    def _select_strategy(self, targets: list[InsertionPoint], validation: ValidationResult) -> str:
        if not targets:
            return "none"

        if not validation.passed:
            return "manual_review"

        for target in targets:
            if target.context.get("match_tier") != "llm_semantic":
                continue
            try:
                if float(target.context.get("llm_confidence", 1.0)) < 0.7:
                    return "manual_review"
            except (TypeError, ValueError):
                return "manual_review"

        changes = self.research_spec.get("changes", {})
        change_type = changes.get("type", "replace")
        return str(change_type)

    # ------------------------------------------------------------------
    # Confidence scoring
    # ------------------------------------------------------------------

    def _calculate_confidence_breakdown(
        self, validation: ValidationResult, targets: list[InsertionPoint]
    ) -> dict[str, Any]:
        """Compute additive confidence scoring details.

        Scoring components:
        - Base: 35
        - +20 if any targets found
        - +10 per exact-match target (up to +40)
        - +10 for any fuzzy match
        - +10 for any import match
        - +5 per unique text_scan pattern (up to +15)
        - +5 for LLM semantic matches
        - +10 if validation passed
        - +10 if spec has a code template
        - -10 per validation error
        """
        base = 35

        target_count = len(targets)
        exact_count = sum(1 for t in targets if t.context.get("match_tier") == "exact")
        fuzzy_count = sum(1 for t in targets if t.context.get("match_tier", "").startswith("fuzzy"))
        import_count = sum(1 for t in targets if t.context.get("match_tier") == "import")
        llm_count = sum(1 for t in targets if t.context.get("match_tier") == "llm_semantic")

        # Count unique text_scan patterns (not just matches)
        text_scan_patterns: set[str] = set()
        for t in targets:
            if t.context.get("match_tier") == "text_scan":
                pat = t.context.get("matched_pattern", "")
                if pat:
                    text_scan_patterns.add(pat)
        text_scan_pattern_count = len(text_scan_patterns)

        llm_low_confidence_count = sum(
            1
            for t in targets
            if t.context.get("match_tier") == "llm_semantic"
            and float(t.context.get("llm_confidence", 1.0)) < 0.7
        )
        error_count = sum(1 for i in validation.issues if i.severity == "error")

        awards = {
            "has_targets": 20 if target_count > 0 else 0,
            "exact_match_points": min(exact_count * 10, 40),
            "fuzzy_bonus": 10 if fuzzy_count > 0 else 0,
            "import_bonus": 10 if import_count > 0 else 0,
            "text_scan_bonus": min(text_scan_pattern_count * 5, 15),
            "llm_semantic_bonus": 5 if llm_count > 0 else 0,
            "validation_pass_bonus": 10 if validation.passed else 0,
            "code_template_bonus": 10
            if self.research_spec.get("implementation", {}).get("code_template")
            else 0,
        }
        penalties = {
            "validation_error_points": 0 if validation.passed else error_count * 10,
        }

        raw_total = base + sum(awards.values()) - penalties["validation_error_points"]
        total = max(0, min(raw_total, 100))

        return {
            "version": "2",
            "total": int(total),
            "approval_required": bool(total < 70 or llm_low_confidence_count > 0),
            "base": int(base),
            "awards": {k: int(v) for k, v in awards.items()},
            "penalties": {k: int(v) for k, v in penalties.items()},
            "counts": {
                "targets": int(target_count),
                "exact": int(exact_count),
                "fuzzy": int(fuzzy_count),
                "import": int(import_count),
                "text_scan_patterns": int(text_scan_pattern_count),
                "llm_semantic": int(llm_count),
                "llm_low_confidence": int(llm_low_confidence_count),
                "validation_errors": int(error_count),
            },
        }

    def _calculate_confidence(
        self, validation: ValidationResult, targets: list[InsertionPoint]
    ) -> int:
        """Calculate a 0-100 confidence score.

        Scoring (v2):
        - Base: 35
        - +20 if any targets found
        - +10 per exact-match target (up to +40)
        - +10 for any fuzzy match
        - +10 for any import match
        - +5 per unique text_scan pattern (up to +15)
        - +5 for LLM semantic matches
        - +10 if validation passed
        - +10 if spec has a code template
        - -10 per validation error
        """
        breakdown = self._calculate_confidence_breakdown(validation, targets)
        return int(breakdown.get("total", 0))


# ---------------------------------------------------------------------------
# Standalone repo-pattern search (unchanged public API)
# ---------------------------------------------------------------------------


def analyze_repo_for_pattern(repo_path: str, pattern: str) -> list[dict]:
    """Scan Python files in *repo_path* for lines containing *pattern*."""
    results: list[dict] = []
    path = Path(repo_path)

    for py_file in path.rglob("*.py"):
        if "__pycache__" in str(py_file):
            continue

        try:
            content = py_file.read_text()
            lines = content.split("\n")

            for i, line in enumerate(lines, 1):
                if pattern.lower() in line.lower():
                    results.append(
                        {
                            "file": str(py_file.relative_to(path)),
                            "line": i,
                            "content": line.strip(),
                        }
                    )
        except Exception:
            continue

    return results
