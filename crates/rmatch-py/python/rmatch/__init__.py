"""Python bindings for rmatch — zero-copy Arrow Entity Resolution engine for PyArrow, Polars, and DuckDB."""

from __future__ import annotations

import copy
import html
import json
import math
import numbers
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from . import _rmatch

PathArg = str | os.PathLike[str]
ModelArg = "Model | str | None"

__version__: str = _rmatch.__version__
__all__ = [
    "Explanation",
    "Index",
    "Model",
    "ModelBuilder",
    "ResolutionResult",
    "TrainResult",
    "__version__",
    "dedupe",
    "explain",
    "link",
    "normalize_text",
    "train",
    "validate_id",
    "validate_iin_bin",
]


class _CapsuleWrapper:
    """Expose a raw Arrow C Stream PyCapsule via the standard `__arrow_c_stream__` protocol."""

    def __init__(self, capsule: Any) -> None:
        self._capsule = capsule

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self._capsule


def _to_arrow_streamable(table: Any) -> Any:
    """Return an object implementing `__arrow_c_stream__` for PyArrow, Polars, DuckDB, or Pandas."""
    if hasattr(table, "__arrow_c_stream__"):
        return table
    if hasattr(table, "to_arrow"):
        return table.to_arrow()
    if hasattr(table, "arrow"):
        return table.arrow()
    import pyarrow as pa  # type: ignore[import-not-found]

    return pa.Table.from_pandas(table)


def _to_arrow_stream_capsule(table: Any) -> Any:
    """Extract an Arrow C Data Interface stream PyCapsule from PyArrow, Polars, DuckDB, or Pandas."""
    return _to_arrow_streamable(table).__arrow_c_stream__()


def _capsule_to_arrow_output(capsule: Any) -> Any:
    wrapper = _CapsuleWrapper(capsule)
    try:
        import pyarrow as pa  # type: ignore[import-not-found]

        return pa.table(wrapper)
    except ImportError:
        try:
            import polars as pl  # type: ignore[import-not-found]

            return pl.from_arrow(wrapper)
        except ImportError:
            return wrapper


_MAX_NESTED_DEPTH = 32
_MAX_NESTED_NODES = 65_536


def _unwrap_scalar(v: Any) -> Any:
    if v is None:
        return None
    # Unwrap NumPy / PyArrow scalar types (e.g., np.float32('nan'), np.int64, np.bool_)
    item_fn = getattr(v, "item", None)
    if callable(item_fn) and not isinstance(v, (dict, list, tuple, set, bytes, str)):
        try:
            return item_fn()
        except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
            return v
    return v


def _clean_primitive(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, bool):
        return v
    if isinstance(v, numbers.Integral):
        return int(v)
    if isinstance(v, Decimal):
        if not v.is_finite():
            return ""
        f = float(v)
        if not math.isfinite(f):
            return ""
        return int(v) if v == v.to_integral_value() else f
    if isinstance(v, numbers.Real):
        f = float(v)
        if not math.isfinite(f):
            return ""
        if f.is_integer():
            return int(f)
        return f
    if isinstance(v, str):
        return v
    s = str(v)
    if s in ("<NA>", "NaT"):
        return ""
    return s


def _clean_nested(
    v: Any,
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
    _nodes: list[int] | None = None,
) -> Any:
    if _nodes is None:
        _nodes = [0]
    _nodes[0] += 1
    if _nodes[0] > _MAX_NESTED_NODES:
        raise ValueError(f"nested value exceeds maximum element count of {_MAX_NESTED_NODES}")

    v = _unwrap_scalar(v)
    if isinstance(v, (list, tuple, dict)):
        if _depth >= _MAX_NESTED_DEPTH:
            raise ValueError(f"nested value exceeds maximum depth of {_MAX_NESTED_DEPTH}")
        if _seen is None:
            _seen = set()
        obj_id = id(v)
        if obj_id in _seen:
            raise ValueError("cyclic reference detected in nested record value")
        _seen.add(obj_id)
        try:
            if isinstance(v, (list, tuple)):
                cleaned = [
                    _clean_nested(elem, _depth=_depth + 1, _seen=_seen, _nodes=_nodes)
                    for elem in v
                ]
                return [x for x in cleaned if x != ""]
            return {
                str(k): _clean_nested(val, _depth=_depth + 1, _seen=_seen, _nodes=_nodes)
                for k, val in v.items()
            }
        finally:
            _seen.remove(obj_id)
    return _clean_primitive(v)


def _clean_scalar(v: Any) -> Any:
    v = _unwrap_scalar(v)
    if isinstance(v, (list, tuple)):
        cleaned = _clean_nested(v)
        return json.dumps(cleaned, ensure_ascii=False, allow_nan=False) if cleaned else ""
    if isinstance(v, dict):
        if not v:
            return ""
        cleaned_map = _clean_nested(v)
        return json.dumps(cleaned_map, ensure_ascii=False, allow_nan=False)
    return _clean_primitive(v)


def _clean_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {str(k): _clean_scalar(v) for k, v in record.items()}


def _opt_fspath(p: PathArg | None) -> str | None:
    return None if p is None else os.fspath(p)


def _default_levels_for(comparator: str) -> list[dict[str, Any]]:
    c = comparator.strip().lower()
    if c == "exact":
        return [
            {"label": "exact", "threshold": 1.0, "m": 0.90, "u": 0.01, "tf_adjustment": True},
            {"label": "else", "threshold": None, "m": 0.10, "u": 0.99},
        ]
    if c == "iin_bin":
        return [
            {"label": "exact_id", "threshold": 1.0, "m": 0.95, "u": 1e-6},
            {"label": "else", "threshold": None, "m": 0.05, "u": 0.999999},
        ]
    if c == "date_tolerance_days":
        return [
            {"label": "exact_date", "threshold": 0.0, "m": 0.90, "u": 0.002},
            {"label": "within_31d", "threshold": 31.0, "m": 0.07, "u": 0.03},
            {"label": "else", "threshold": None, "m": 0.03, "u": 0.968},
        ]
    if c == "relative_numeric_tolerance":
        return [
            {"label": "within_1pct", "threshold": 0.01, "m": 0.85, "u": 0.01},
            {"label": "within_5pct", "threshold": 0.05, "m": 0.10, "u": 0.04},
            {"label": "else", "threshold": None, "m": 0.05, "u": 0.95},
        ]
    if c == "numeric_tolerance":
        return [
            {"label": "exact", "threshold": 0.0, "m": 0.85, "u": 0.01},
            {"label": "near", "threshold": 1.0, "m": 0.10, "u": 0.04},
            {"label": "else", "threshold": None, "m": 0.05, "u": 0.95},
        ]
    if c == "geo_haversine_km":
        return [
            {"label": "within_1km", "threshold": 1.0, "m": 0.85, "u": 0.01},
            {"label": "within_10km", "threshold": 10.0, "m": 0.10, "u": 0.05},
            {"label": "else", "threshold": None, "m": 0.05, "u": 0.94},
        ]
    return [
        {"label": "exact", "threshold": 1.0, "m": 0.72, "u": 0.003, "tf_adjustment": True},
        {"label": "high_sim", "threshold": 0.90, "m": 0.18, "u": 0.01},
        {"label": "med_sim", "threshold": 0.80, "m": 0.07, "u": 0.03},
        {"label": "else", "threshold": None, "m": 0.03, "u": 0.957},
    ]


class Model:
    """Fluent declarative Entity Resolution model builder and specification wrapper.

    Start from a built-in domain preset (`Model.person_global()`, `Model.person_kz()`,
    `Model.company()`, `Model.product()`) or from scratch via `Model.builder("custom")`.
    All mutating builder methods return a new `Model` copy so presets stay immutable.
    """

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self._spec: dict[str, Any] = copy.deepcopy(dict(spec))

    @classmethod
    def builder(cls, name: str = "custom") -> Model:
        """Create an empty custom model builder ready for `.block_*()` and `.compare()` calls."""
        return cls(
            {
                "name": name,
                "link_mode": "dedupe",
                "prior_lambda": 0.001,
                "match_threshold": 0.85,
                "review_threshold": 0.50,
                "anti_chaining": True,
                "anti_chaining_cut_threshold": 0.65,
                "anti_chaining_missing_edge_penalty": 0.10,
                "blocking": [],
                "comparisons": [],
                "survivorship": {},
                "rgraph_attribute_columns": [],
                "rgraph_emit_cannot_link": False,
            }
        )

    @classmethod
    def person_global(cls) -> Model:
        """Return the international person-resolution preset (first_name, surname, dob, email)."""
        return cls(json.loads(_rmatch.preset_model_json("person_global")))

    @classmethod
    def person_kz(cls) -> Model:
        """Return the KZ/RU/Latin person-resolution preset (IIN/BIN cannot-link + Cyrillic/Latin)."""
        return cls(json.loads(_rmatch.preset_model_json("person_kz")))

    @classmethod
    def company(cls) -> Model:
        """Return the organization/company-resolution preset (OPF stripping + BIN + LSH/Monge-Elkan)."""
        return cls(json.loads(_rmatch.preset_model_json("company")))

    @classmethod
    def product(cls) -> Model:
        """Return the catalog/SKU product-resolution preset (brand + SKU + LSH + relative price)."""
        return cls(json.loads(_rmatch.preset_model_json("product")))

    @classmethod
    def from_toml(cls, toml_str: str) -> Model:
        """Parse and validate a `model.toml` string into a `Model`."""
        return cls(json.loads(_rmatch.model_toml_to_json(toml_str)))

    @classmethod
    def from_dict(cls, spec: Mapping[str, Any]) -> Model:
        """Create a validated and normalized `Model` from a dictionary."""
        toml_str = cls(spec).to_toml()
        return cls(json.loads(_rmatch.model_toml_to_json(toml_str)))

    def _clone(self) -> Model:
        return Model(self._spec)

    def name(self, model_name: str) -> Model:
        out = self._clone()
        out._spec["name"] = str(model_name)
        return out

    def id_column(self, column: str | None) -> Model:
        out = self._clone()
        out._spec["id_column"] = column
        return out

    def display_column(self, column: str | None) -> Model:
        out = self._clone()
        out._spec["display_column"] = column
        return out

    def thresholds(
        self,
        *,
        match: float | None = None,
        review: float | None = None,
        prior_lambda: float | None = None,
    ) -> Model:
        out = self._clone()
        if match is not None:
            out._spec["match_threshold"] = float(match)
        if review is not None:
            out._spec["review_threshold"] = float(review)
        if prior_lambda is not None:
            out._spec["prior_lambda"] = float(prior_lambda)
        return out

    def link_mode(self, mode: str) -> Model:
        """Set resolution mode (`'dedupe'` or `'link_only'`)."""
        norm = str(mode).strip().lower()
        if norm not in ("dedupe", "link_only"):
            raise ValueError(f"invalid link_mode {mode!r}: expected 'dedupe' or 'link_only'")
        out = self._clone()
        out._spec["link_mode"] = norm
        return out

    def anti_chaining(
        self,
        *,
        enabled: bool = True,
        cut_threshold: float | None = None,
        missing_edge_penalty: float | None = None,
    ) -> Model:
        out = self._clone()
        out._spec["anti_chaining"] = bool(enabled)
        if cut_threshold is not None:
            out._spec["anti_chaining_cut_threshold"] = float(cut_threshold)
        if missing_edge_penalty is not None:
            out._spec["anti_chaining_missing_edge_penalty"] = float(missing_edge_penalty)
        return out

    def block_equi(
        self,
        name: str,
        fields: Sequence[str | Mapping[str, Any]],
        *,
        normalizer: str = "kz_ru_lat",
        max_block_size: int = 1000,
    ) -> Model:
        """Append a composite equality blocking pass."""
        out = self._clone()
        parsed_fields: list[dict[str, Any]] = []
        for f in fields:
            if isinstance(f, str):
                parsed_fields.append({"column": f, "normalizer": normalizer})
            else:
                fd = dict(f)
                fd.setdefault("normalizer", normalizer)
                parsed_fields.append(fd)
        out._spec.setdefault("blocking", []).append(
            {
                "kind": "equi",
                "name": name,
                "fields": parsed_fields,
                "max_block_size": int(max_block_size),
            }
        )
        return out

    def block_snm(
        self,
        name: str,
        column: str,
        *,
        normalizer: str = "kz_ru_lat",
        window: int = 8,
        max_block_size: int = 1000,
        stop_tokens: Sequence[str] = (),
    ) -> Model:
        """Append a Sorted Neighborhood Method (SNM) blocking pass."""
        out = self._clone()
        out._spec.setdefault("blocking", []).append(
            {
                "kind": "sorted_neighborhood",
                "name": name,
                "column": column,
                "normalizer": normalizer,
                "window": int(window),
                "max_block_size": int(max_block_size),
                "stop_tokens": [str(t) for t in stop_tokens],
            }
        )
        return out

    def block_lsh(
        self,
        name: str,
        column: str,
        *,
        normalizer: str = "kz_ru_lat",
        num_hashes: int = 32,
        bands: int = 8,
        shingle_k: int = 3,
        max_block_size: int = 1000,
        stop_tokens: Sequence[str] = (),
    ) -> Model:
        """Append a MinHash LSH banding blocking pass."""
        out = self._clone()
        out._spec.setdefault("blocking", []).append(
            {
                "kind": "minhash_lsh",
                "name": name,
                "column": column,
                "normalizer": normalizer,
                "num_hashes": int(num_hashes),
                "bands": int(bands),
                "shingle_k": int(shingle_k),
                "max_block_size": int(max_block_size),
                "stop_tokens": [str(t) for t in stop_tokens],
            }
        )
        return out

    def compare(
        self,
        name: str,
        column: str,
        *,
        comparator: str = "jaro_winkler",
        normalizer: str = "kz_ru_lat",
        levels: Sequence[Mapping[str, Any]] | None = None,
        cannot_link_on_mismatch: bool = False,
        swap_column: str | None = None,
        alias_separator: str | None = None,
    ) -> Model:
        """Append a Fellegi-Sunter field comparison rule."""
        out = self._clone()
        rule: dict[str, Any] = {
            "name": name,
            "column": column,
            "normalizer": normalizer,
            "comparator": comparator,
            "cannot_link_on_mismatch": bool(cannot_link_on_mismatch),
            "levels": [dict(lv) for lv in levels] if levels is not None else _default_levels_for(comparator),
        }
        if swap_column is not None:
            rule["swap_column"] = swap_column
        if alias_separator is not None:
            rule["alias_separator"] = alias_separator
        out._spec.setdefault("comparisons", []).append(rule)
        return out

    def survivorship(
        self,
        column: str,
        strategy: str = "most_frequent",
        *,
        sources: Sequence[str] | None = None,
    ) -> Model:
        """Configure Golden Record survivorship for a column."""
        out = self._clone()
        entry: dict[str, Any] = {"strategy": strategy}
        if sources is not None:
            entry["sources"] = [str(s) for s in sources]
        out._spec.setdefault("survivorship", {})[column] = entry
        return out

    def rgraph_attributes(
        self,
        columns: Sequence[str],
        *,
        emit_cannot_link: bool | None = None,
    ) -> Model:
        """Configure shared `Attribute` nodes and optional `CANNOT_LINK` edges for `RGRAPH01` export."""
        out = self._clone()
        out._spec["rgraph_attribute_columns"] = [str(c) for c in columns]
        if emit_cannot_link is not None:
            out._spec["rgraph_emit_cannot_link"] = bool(emit_cannot_link)
        return out

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._spec)

    def to_toml(self) -> str:
        """Validate this model via the Rust kernel and serialize to `model.toml`."""
        return str(_rmatch.model_json_to_toml(json.dumps(self._spec)))

    def build(self) -> Model:
        """Validate this model specification via the Rust kernel and return `self`."""
        _ = self.to_toml()
        return self

    def diagnostics(self) -> list[str]:
        """Return correlated-column / configuration diagnostics from `ModelSpec::diagnostics()`."""
        return list(_rmatch.model_diagnostics(self.to_toml()))

    def __repr__(self) -> str:
        n_blk = len(self._spec.get("blocking", []))
        n_cmp = len(self._spec.get("comparisons", []))
        return f"Model(name={self._spec.get('name', 'custom')!r}, blocking={n_blk}, comparisons={n_cmp})"


ModelBuilder = Model


def _resolve_model_toml(model: Model | str | None, model_toml: str | None) -> str | None:
    if model is not None and model_toml is not None:
        raise ValueError("pass either `model` or `model_toml`, not both")
    if model is not None:
        if isinstance(model, Model):
            return model.to_toml()
        if isinstance(model, str):
            return model
        raise TypeError(f"expected Model or str for `model`, got {type(model).__name__}")
    return model_toml


class Explanation(dict[str, Any]):
    """Pairwise Fellegi-Sunter Waterfall explanation with Jupyter HTML rendering (`_repr_html_`)."""

    def to_dict(self) -> dict[str, Any]:
        return dict(self)

    def _repr_html_(self) -> str:
        decision = html.escape(str(self.get("decision", "Unknown")))
        prob = float(self.get("match_probability", 0.0))
        weight = float(self.get("match_weight", self.get("total_log2_odds", 0.0)))
        prior_w = float(self.get("prior_log2_odds", 0.0))
        decision_lower = decision.lower()
        vetoed = bool(self.get("veto_reason")) or decision_lower == "vetoed" or bool(self.get("vetoed", False))
        left_id = html.escape(str(self.get("left_id", "A")))
        right_id = html.escape(str(self.get("right_id", "B")))

        badge_color = (
            "#16a34a"
            if decision_lower == "match"
            else "#d97706"
            if decision_lower in ("possible_match", "possiblematch")
            else "#dc2626"
        )
        rows = [
            (
                "<tr><td><b>Prior</b></td><td>-</td><td>-</td><td>prior_lambda</td>"
                f"<td style='text-align:right;font-family:monospace'>{prior_w:+.2f}</td></tr>"
            )
        ]
        for step in self.get("steps", []):
            rule = html.escape(str(step.get("comparison", step.get("rule_name", ""))))
            la = html.escape(str(step.get("left_value", "")))
            rb = html.escape(str(step.get("right_value", "")))
            lvl = html.escape(str(step.get("level_label", "")))
            delta = float(step.get("bayes_factor_log2", step.get("final_log2_bf", 0.0)))
            tf_adj = float(step.get("tf_adjustment_log2", step.get("tf_log2_adjustment", 0.0)))
            tf_tag = f" (TF {tf_adj:+.2f})" if abs(tf_adj) > 1e-6 else ""
            veto_tag = " [VETO]" if step.get("vetoed") else ""
            color = "#15803d" if delta > 0 else "#b91c1c" if delta < 0 else "#52525b"
            rows.append(
                f"<tr><td>{rule}</td><td><code>{la}</code></td><td><code>{rb}</code></td>"
                f"<td>{lvl}{tf_tag}{veto_tag}</td>"
                f"<td style='text-align:right;font-family:monospace;color:{color}'>{delta:+.2f}</td></tr>"
            )

        veto_banner = " <b>(HARD VETO)</b>" if vetoed else ""
        return (
            "<div style='font-family:system-ui,sans-serif;border:1px solid #e4e4e7;border-radius:8px;padding:12px;max-width:860px'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px'>"
            f"<div><b>rmatch Waterfall</b> &mdash; <code>{left_id}</code> vs <code>{right_id}</code></div>"
            f"<span style='background:{badge_color};color:white;padding:2px 8px;border-radius:12px;font-size:12px'>"
            f"{decision}{veto_banner} &bull; P={prob:.4f} &bull; log2={weight:+.2f}</span></div>"
            "<table style='width:100%;border-collapse:collapse;font-size:13px'>"
            "<thead><tr style='border-bottom:1px solid #d4d4d8;text-align:left'>"
            "<th>Rule</th><th>Left</th><th>Right</th><th>Level</th><th style='text-align:right'>&Delta; log2 BF</th>"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )


@dataclass(frozen=True)
class ResolutionResult:
    """Zero-copy Arrow outputs (`clusters`, `pairs`, `golden`) plus structured telemetry summary."""

    clusters: Any
    pairs: Any
    golden: Any
    summary: dict[str, Any]


@dataclass(frozen=True)
class TrainResult:
    """Multi-Pass Expectation-Maximization training result with Jupyter HTML rendering (`_repr_html_`)."""

    model: Model
    u_pairs_sampled: int
    passes: list[dict[str, Any]]
    validation_f1: float | None
    calibrated_threshold: float | None
    diagnostics: list[str]

    def _repr_html_(self) -> str:
        rows = []
        for p in self.passes:
            rows.append(
                f"<tr><td>{html.escape(str(p.get('pass_name', '')))}</td>"
                f"<td style='text-align:right'>{int(p.get('pairs_used', 0)):,}</td>"
                f"<td style='text-align:right'>{int(p.get('iterations', 0))}</td>"
                f"<td style='text-align:right;font-family:monospace'>{float(p.get('final_delta', 0.0)):.2e}</td>"
                f"<td style='text-align:right;font-family:monospace'>{float(p.get('estimated_lambda', 0.0)):.5f}</td></tr>"
            )
        extra = ""
        if self.validation_f1 is not None:
            extra += f" &bull; val_F1={self.validation_f1:.4f}"
        if self.calibrated_threshold is not None:
            extra += f" &bull; calibrated_threshold={self.calibrated_threshold:.3f}"
        return (
            "<div style='font-family:system-ui,sans-serif;border:1px solid #e4e4e7;border-radius:8px;padding:12px;max-width:780px'>"
            f"<div style='margin-bottom:8px'><b>rmatch EM Training</b> &mdash; "
            f"u_pairs={self.u_pairs_sampled:,}{extra}</div>"
            "<table style='width:100%;border-collapse:collapse;font-size:13px'>"
            "<thead><tr style='border-bottom:1px solid #d4d4d8;text-align:left'>"
            "<th>Blocking Pass</th><th style='text-align:right'>Pairs</th><th style='text-align:right'>Iters</th>"
            "<th style='text-align:right'>Final &Delta;</th><th style='text-align:right'>&lambda;</th>"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )


def dedupe(
    table: Any,
    *,
    model: Model | str | None = None,
    model_toml: str | None = None,
    run_em: bool = False,
    memory_budget_mb: int = 512,
    emit_rgraph_path: PathArg | None = None,
    out_index_path: PathArg | None = None,
    dataset: str | None = None,
    force_external_spill: bool = False,
    build_golden: bool = True,
) -> ResolutionResult:
    """Deduplicate a PyArrow Table, Polars DataFrame, DuckDB relation, or Pandas DataFrame via zero-copy Arrow C Stream."""
    resolved_toml = _resolve_model_toml(model, model_toml)
    cap = _to_arrow_stream_capsule(table)
    cl_cap, pr_cap, gr_cap, summary_str = _rmatch.dedupe_arrow_stream(
        cap,
        model_toml=resolved_toml,
        run_em=run_em,
        memory_budget_mb=memory_budget_mb,
        emit_rgraph_path=_opt_fspath(emit_rgraph_path),
        out_index_path=_opt_fspath(out_index_path),
        dataset=dataset,
        force_external_spill=force_external_spill,
        build_golden=build_golden,
    )
    return ResolutionResult(
        clusters=_capsule_to_arrow_output(cl_cap),
        pairs=_capsule_to_arrow_output(pr_cap),
        golden=_capsule_to_arrow_output(gr_cap),
        summary=json.loads(summary_str),
    )


def link(
    left: Any,
    right: Any,
    *,
    model: Model | str | None = None,
    model_toml: str | None = None,
    run_em: bool = False,
    memory_budget_mb: int = 512,
    emit_rgraph_path: PathArg | None = None,
    out_index_path: PathArg | None = None,
    dataset: str | None = None,
    force_external_spill: bool = False,
    build_golden: bool = True,
) -> ResolutionResult:
    """Link two Arrow-compatible tables (`left` and `right`) strictly across sources."""
    resolved_toml = _resolve_model_toml(model, model_toml)
    l_obj = _to_arrow_streamable(left)
    r_obj = _to_arrow_streamable(right)
    cl_cap, pr_cap, gr_cap, summary_str = _rmatch.link_arrow_streams(
        l_obj,
        r_obj,
        model_toml=resolved_toml,
        run_em=run_em,
        memory_budget_mb=memory_budget_mb,
        emit_rgraph_path=_opt_fspath(emit_rgraph_path),
        out_index_path=_opt_fspath(out_index_path),
        dataset=dataset,
        force_external_spill=force_external_spill,
        build_golden=build_golden,
    )
    return ResolutionResult(
        clusters=_capsule_to_arrow_output(cl_cap),
        pairs=_capsule_to_arrow_output(pr_cap),
        golden=_capsule_to_arrow_output(gr_cap),
        summary=json.loads(summary_str),
    )


def train(
    table: Any,
    *,
    model: Model | str | None = None,
    model_toml: str | None = None,
    max_iters: int = 25,
    u_sample_pairs: int = 200_000,
    memory_budget_mb: int = 512,
    labeled_pairs: Sequence[tuple[str, str, bool]] | None = None,
    labeled_weight: float = 1.0,
) -> TrainResult:
    """Train Fellegi-Sunter `m`/`u` probabilities via unsupervised or semi-supervised Multi-Pass EM."""
    resolved_toml = _resolve_model_toml(model, model_toml)
    labels_json: str | None = None
    if labeled_pairs is not None:
        labels_json = json.dumps([[str(a), str(b), bool(m)] for a, b, m in labeled_pairs])
    cap = _to_arrow_stream_capsule(table)
    raw = _rmatch.train_arrow_stream(
        cap,
        model_toml=resolved_toml,
        max_iters=max_iters,
        u_sample_pairs=u_sample_pairs,
        memory_budget_mb=memory_budget_mb,
        labeled_pairs_json=labels_json,
        labeled_weight=labeled_weight,
    )
    data = json.loads(raw)
    return TrainResult(
        model=Model(data["trained_model"]),
        u_pairs_sampled=int(data["u_pairs_sampled"]),
        passes=list(data["passes"]),
        validation_f1=data.get("validation_f1"),
        calibrated_threshold=data.get("calibrated_threshold"),
        diagnostics=list(data.get("diagnostics", [])),
    )


def explain(
    record_a: Mapping[str, Any],
    record_b: Mapping[str, Any],
    *,
    model: Model | str | None = None,
    model_toml: str | None = None,
) -> Explanation:
    """Explain the Fellegi-Sunter Waterfall score between two in-memory record dicts."""
    resolved_toml = _resolve_model_toml(model, model_toml)
    a_json = json.dumps(_clean_record(record_a), allow_nan=False)
    b_json = json.dumps(_clean_record(record_b), allow_nan=False)
    raw = _rmatch.explain_records_json(a_json, b_json, model_toml=resolved_toml)
    return Explanation(json.loads(raw))


class Index:
    """Read-only zero-copy `mmap` RMATCH01 index for sub-millisecond Python matching."""

    def __init__(self, native: Any) -> None:
        self._native: Any | None = native

    def _require_open(self) -> Any:
        if self._native is None:
            raise ValueError("rmatch.Index is closed")
        return self._native

    @property
    def closed(self) -> bool:
        return self._native is None

    def close(self) -> None:
        """Release the underlying memory-mapped RMATCH01 index handle."""
        self._native = None

    def __enter__(self) -> Index:  # noqa: PYI034
        self._require_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @classmethod
    def open(cls, path: PathArg, *, verify_mode: str = "structural") -> Index:
        return cls(_rmatch._NativeIndex.open(os.fspath(path), verify_mode=verify_mode))

    @classmethod
    def open_bytes(cls, data: bytes, *, verify_mode: str = "structural") -> Index:
        return cls(_rmatch._NativeIndex.open_bytes(data, verify_mode=verify_mode))

    def warm(self) -> Index:
        """Prefault all pages of the memory-mapped index into OS page cache."""
        self._require_open().warm()
        return self

    def warm_hybrid(self) -> Index:
        """Advise `MADV_RANDOM` on large demand-paged sections and prefault compact hot fence/TF headers."""
        self._require_open().warm_hybrid()
        return self

    @property
    def record_count(self) -> int:
        return int(self._require_open().record_count)

    @property
    def cluster_count(self) -> int:
        return int(self._require_open().cluster_count)

    def stats(self) -> dict[str, Any]:
        return json.loads(self._require_open().stats_json())

    def match(
        self,
        record: Mapping[str, Any],
        *,
        top_k: int = 10,
        min_probability: float = 0.5,
        group_by_cluster: bool = False,
    ) -> dict[str, Any]:
        payload = json.dumps(_clean_record(record), allow_nan=False)
        return json.loads(
            self._require_open().match_json(
                payload,
                top_k=top_k,
                min_probability=min_probability,
                group_by_cluster=group_by_cluster,
            )
        )

    def match_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        top_k: int = 10,
        min_probability: float = 0.5,
        group_by_cluster: bool = False,
    ) -> list[dict[str, Any]]:
        """Score a batch of query records in parallel across CPU cores (releasing the GIL)."""
        payload = json.dumps([_clean_record(r) for r in records], allow_nan=False)
        return list(
            json.loads(
                self._require_open().match_batch_json(
                    payload,
                    top_k=top_k,
                    min_probability=min_probability,
                    group_by_cluster=group_by_cluster,
                )
            )
        )

    def top_clusters(self, *, limit: int = 25, min_size: int = 2) -> list[dict[str, Any]]:
        """Return the largest resolved entity clusters (at least `min_size` members)."""
        return list(json.loads(self._require_open().top_clusters_json(limit=limit, min_size=min_size)))

    def explain_ids(self, left_key: str, right_key: str) -> Explanation:
        return Explanation(json.loads(self._require_open().explain_ids_json(left_key, right_key)))

    def explain_records(self, record_a: Mapping[str, Any], record_b: Mapping[str, Any]) -> Explanation:
        """Explain two inline records using this index's model and zero-copy POD TF table."""
        a_json = json.dumps(_clean_record(record_a), allow_nan=False)
        b_json = json.dumps(_clean_record(record_b), allow_nan=False)
        return Explanation(json.loads(self._require_open().explain_records_json(a_json, b_json)))

    def get_entity(self, key_or_id: str) -> dict[str, Any]:
        return json.loads(self._require_open().get_entity_json(key_or_id))

    def get_cluster(self, cluster_id: int) -> dict[str, Any]:
        return json.loads(self._require_open().get_cluster_json(int(cluster_id)))

    def match_arrow_stream(
        self,
        table: Any,
        *,
        top_k: int = 10,
        min_probability: float = 0.5,
        group_by_cluster: bool = False,
    ) -> Any:
        """Match an Arrow-compatible query table against this index via zero-copy Arrow C Stream."""
        cap = _to_arrow_stream_capsule(table)
        out_cap = self._require_open().match_arrow_stream(
            cap,
            top_k=top_k,
            min_probability=min_probability,
            group_by_cluster=group_by_cluster,
        )
        return _capsule_to_arrow_output(out_cap)


def normalize_text(mode: str, text: str) -> str:
    return str(_rmatch.normalize_text(mode, text))


def validate_id(kind: str, text: str) -> bool:
    """Validate a regional/financial identifier (`kz_iin_bin`, `ru_inn`, `ru_ogrn`, `ua_edrpou`, `ua_rnokpp`, `eu_vat`, `lei`, `iban`, `bic`)."""
    return bool(_rmatch.validate_id(kind, text))


def validate_iin_bin(text: str) -> dict[str, Any]:
    return json.loads(_rmatch.validate_iin_bin_json(text))
