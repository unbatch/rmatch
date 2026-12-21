"""Zero-copy Polars integration for ``rmatch`` via the Arrow C Data Interface.

Polars is imported lazily so ``import rmatch`` and ``import rmatch.polars`` succeed
without ``polars`` installed; calling any integration function raises a clear
:class:`ImportError` with installation instructions when Polars is absent.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final
from weakref import WeakSet

import rmatch
from rmatch import Index, Model, ResolutionResult

if TYPE_CHECKING:
    import polars as pl  # ty: ignore[import-not-found]

__all__ = [
    "PolarsResolutionResult",
    "RmatchDataFrameNamespace",
    "dedupe",
    "link",
    "match_df",
    "register_polars_namespace",
]

_REGISTERED_DF_CLASSES: WeakSet[type[Any]] = WeakSet()
_NAMESPACE_LOCK = threading.Lock()
_AUTO_ID_COLUMNS: Final[frozenset[str]] = frozenset({"id", "record_id", "rec_id", "key", "uid"})
_ATTACH_COLUMNS: Final[tuple[str, ...]] = ("cluster_id", "cluster_size", "cluster_confidence")


def _require_polars() -> Any:
    try:
        import polars as pl  # type: ignore[import-not-found]  # ty: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "polars is required for rmatch.polars; install with `pip install 'rmatch-py[polars]'`"
        ) from exc
    return pl


def _check_index_open(index: Any) -> None:
    if bool(getattr(index, "closed", False)) or bool(getattr(index, "_closed", False)):
        raise ValueError("rmatch.Index is closed")


def _check_auto_id_conflicts(columns: Sequence[str], key_col: str) -> None:
    conflicts = [c for c in columns if c != key_col and c.lower() in _AUTO_ID_COLUMNS]
    if conflicts:
        raise ValueError(
            f"pass an explicit `model` when `key_col={key_col!r}` is used alongside "
            f"auto-detected ID column(s) {conflicts}"
        )


def _polars_to_arrow_input(df: Any) -> Any:
    """Convert a Polars DataFrame to a zero-copy Arrow object for ``rmatch``."""
    to_arrow = getattr(df, "to_arrow", None)
    if callable(to_arrow):
        try:
            return to_arrow()
        except ImportError:
            if hasattr(df, "__arrow_c_stream__"):
                return df
            raise
    if hasattr(df, "__arrow_c_stream__"):
        return df
    raise TypeError(f"expected a polars.DataFrame, got {type(df).__name__}")


def _as_polars_df(pl: Any, obj: Any) -> pl.DataFrame:
    """Convert a PyArrow table, Arrow stream, PyCapsule, or Polars DataFrame to ``pl.DataFrame``."""
    if isinstance(obj, pl.DataFrame):
        return obj
    if not hasattr(obj, "__arrow_c_stream__") and type(obj).__name__ == "PyCapsule":
        obj = rmatch._CapsuleWrapper(obj)
    out = pl.from_arrow(obj)
    if isinstance(out, pl.DataFrame):
        return out
    raise TypeError(f"expected tabular Arrow output convertible to polars.DataFrame, got {type(out).__name__}")


def _resolve_model_with_key(
    model: Model | str | None,
    key_col: str | None,
    kwargs: dict[str, Any],
) -> tuple[Model | str | None, dict[str, Any]]:
    """Apply ``key_col`` onto ``model`` (or ``model_toml`` in ``kwargs``) without mutating caller dicts."""
    clean_kwargs = dict(kwargs)
    model_toml = clean_kwargs.pop("model_toml", None)
    if model is not None and model_toml is not None:
        raise ValueError("pass either `model` or `model_toml`, not both")

    effective_model: Model | str | None = model if model is not None else model_toml
    if key_col is None or effective_model is None:
        return effective_model, clean_kwargs

    if isinstance(effective_model, Model):
        return effective_model.id_column(key_col), clean_kwargs
    if isinstance(effective_model, str):
        return Model.from_toml(effective_model).id_column(key_col), clean_kwargs
    raise TypeError(f"expected Model or str for `model`, got {type(effective_model).__name__}")


def _model_referenced_columns(model: Model | str | None) -> set[str]:
    """Return all column names referenced by a ``Model`` (blocking, comparisons, survivorship, display, rgraph)."""
    if model is None:
        return set()
    spec = model.to_dict() if isinstance(model, Model) else Model.from_toml(model).to_dict()
    referenced: set[str] = set()
    display_col = spec.get("display_column")
    if isinstance(display_col, str):
        referenced.add(display_col)
    for blk in spec.get("blocking", ()):
        if isinstance(blk, dict):
            col = blk.get("column")
            if isinstance(col, str):
                referenced.add(col)
            for field in blk.get("fields", ()):
                if isinstance(field, str):
                    referenced.add(field)
                elif isinstance(field, dict) and isinstance(field.get("column"), str):
                    referenced.add(field["column"])
    for cmp_rule in spec.get("comparisons", ()):
        if isinstance(cmp_rule, dict):
            for key in ("column", "swap_column"):
                val = cmp_rule.get(key)
                if isinstance(val, str):
                    referenced.add(val)
    surv = spec.get("survivorship")
    if isinstance(surv, dict):
        referenced.update(str(k) for k in surv)
    for attr_col in spec.get("rgraph_attribute_columns", ()):
        if isinstance(attr_col, str):
            referenced.add(attr_col)
    return referenced


def _synthesize_empty_model(
    columns: Sequence[str],
    *,
    link_mode: str = "dedupe",
    id_column: str | None = None,
) -> Model | None:
    """Build a minimal valid schema-derived ``Model`` so 0-row tables never fail auto-model validation."""
    unique_cols: list[str] = []
    seen: set[str] = set()
    for col in columns:
        if col not in seen:
            seen.add(col)
            unique_cols.append(col)
    if not unique_cols:
        return None
    non_id_cols = [c for c in unique_cols if c != id_column and c.lower() not in _AUTO_ID_COLUMNS]
    target_col = non_id_cols[0] if non_id_cols else unique_cols[0]
    m = (
        Model.builder("auto_empty")
        .link_mode(link_mode)
        .block_equi("by_first_col", [target_col], normalizer="lower_trim")
        .compare(target_col, target_col, comparator="exact", normalizer="lower_trim")
    )
    if id_column is not None:
        m = m.id_column(id_column)
    return m


def _empty_polars_resolution(
    pl: Any,
    df: pl.DataFrame | None,
    columns: Sequence[str],
    *,
    attach: bool,
    overwrite: bool,
) -> PolarsResolutionResult:
    clusters = pl.DataFrame(
        {
            "record_id": pl.Series("record_id", [], dtype=pl.UInt32),
            "record_key": pl.Series("record_key", [], dtype=pl.String),
            "source": pl.Series("source", [], dtype=pl.String),
            "cluster_id": pl.Series("cluster_id", [], dtype=pl.UInt32),
            "cluster_size": pl.Series("cluster_size", [], dtype=pl.UInt32),
            "cluster_confidence": pl.Series("cluster_confidence", [], dtype=pl.Float32),
        }
    )
    pairs = pl.DataFrame(
        {
            "left_id": pl.Series("left_id", [], dtype=pl.UInt32),
            "right_id": pl.Series("right_id", [], dtype=pl.UInt32),
            "left_key": pl.Series("left_key", [], dtype=pl.String),
            "right_key": pl.Series("right_key", [], dtype=pl.String),
            "match_weight": pl.Series("match_weight", [], dtype=pl.Float32),
            "match_probability": pl.Series("match_probability", [], dtype=pl.Float32),
            "vetoed": pl.Series("vetoed", [], dtype=pl.Boolean),
        }
    )
    golden_cols: dict[str, Any] = {
        "cluster_id": pl.Series("cluster_id", [], dtype=pl.UInt32),
        "member_count": pl.Series("member_count", [], dtype=pl.UInt32),
        "confidence": pl.Series("confidence", [], dtype=pl.Float32),
    }
    used = {"cluster_id", "member_count", "confidence"}
    for col in columns:
        name = col
        while name in used:
            name = f"attr_{name}"
        used.add(name)
        golden_cols[name] = pl.Series(name, [], dtype=pl.String)
    golden = pl.DataFrame(golden_cols)
    raw = ResolutionResult(
        clusters=clusters,
        pairs=pairs,
        golden=golden,
        summary={
            "cluster_summary": {
                "record_count": 0,
                "cluster_count": 0,
                "multi_record_clusters": 0,
                "largest_cluster": 0,
            },
            "blocking_stats": [],
            "pairs_kept": 0,
            "golden_count": 0,
            "diagnostics": [],
        },
    )
    attached = _attach_clusters(pl, df, clusters, overwrite=overwrite) if (attach and df is not None) else None
    return PolarsResolutionResult(df=attached, clusters=clusters, golden=golden, raw=raw, pairs=pairs)


def _is_integer_dtype(dtype: Any) -> bool:
    is_int = getattr(dtype, "is_integer", None)
    if callable(is_int):
        return bool(is_int())
    return str(dtype) in {
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "Int128",
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
    }


def _attach_clusters(
    pl: Any,
    df: pl.DataFrame,
    clusters: pl.DataFrame,
    *,
    overwrite: bool = False,
) -> pl.DataFrame:
    """Attach ``cluster_id``, ``cluster_size``, and ``cluster_confidence`` onto ``df``."""
    attach_names = [c for c in _ATTACH_COLUMNS if c in clusters.columns] if df.height > 0 else list(_ATTACH_COLUMNS)
    collisions = [c for c in attach_names if c in df.columns]
    if collisions and not overwrite:
        raise ValueError(
            f"DataFrame already contains column(s) {collisions}; "
            "pass `overwrite=True` or `attach=False` to avoid overwriting existing columns"
        )
    base_df = df.drop(collisions) if collisions else df

    if df.height == 0:
        return base_df.with_columns(
            pl.Series("cluster_id", [], dtype=pl.UInt32),
            pl.Series("cluster_size", [], dtype=pl.UInt32),
            pl.Series("cluster_confidence", [], dtype=pl.Float32),
        )

    has_record_id = "record_id" in clusters.columns
    if not has_record_id:
        if clusters.height != df.height:
            raise ValueError(
                f"cannot attach clusters of height {clusters.height} to DataFrame of height {df.height} without 'record_id'"
            )
        return base_df.with_columns([clusters[c] for c in attach_names])

    record_id_series = clusters["record_id"]
    record_id_dtype = record_id_series.dtype
    if not _is_integer_dtype(record_id_dtype):
        raise ValueError(f"clusters['record_id'] must have an integer dtype, got {record_id_dtype}")
    if record_id_series.null_count() > 0:
        raise ValueError("clusters['record_id'] must not contain null values")

    if clusters.height == df.height:
        is_sequential = bool(
            clusters.select(
                (pl.col("record_id") == pl.arange(0, pl.len(), eager=False, dtype=record_id_dtype)).all(
                    ignore_nulls=False
                )
            ).item()
        )
        if is_sequential:
            return base_df.with_columns([clusters[c] for c in attach_names])

    if record_id_series.n_unique() != clusters.height:
        raise ValueError("clusters['record_id'] contains duplicate values; cannot safely attach via left join")

    row_idx_col = "__rmatch_row_idx"
    while row_idx_col in base_df.columns or row_idx_col in clusters.columns:
        row_idx_col = f"_{row_idx_col}"

    indexed_df = base_df.with_row_index(row_idx_col).with_columns(pl.col(row_idx_col).cast(pl.UInt64))
    right_df = clusters.select(["record_id", *attach_names]).with_columns(pl.col("record_id").cast(pl.UInt64))
    return indexed_df.join(right_df, left_on=row_idx_col, right_on="record_id", how="left").drop(row_idx_col)


def _hits_to_polars_df(pl: Any, responses: list[dict[str, Any]]) -> pl.DataFrame:
    """Flatten ``Index.match_batch`` responses into a strongly typed Polars DataFrame."""
    query_indices: list[int] = []
    ranks: list[int] = []
    record_ids: list[int] = []
    record_keys: list[str] = []
    sources: list[str] = []
    cluster_ids: list[int] = []
    cluster_sizes: list[int] = []
    cluster_confidences: list[float] = []
    match_weights: list[float] = []
    match_probabilities: list[float] = []
    decisions: list[str] = []

    for q_idx, resp in enumerate(responses):
        for rank_idx, hit in enumerate(resp.get("hits", ()), start=1):
            query_indices.append(q_idx)
            ranks.append(rank_idx)
            record_ids.append(int(hit["record_id"]))
            record_keys.append(str(hit["record_key"]))
            sources.append(str(hit["source"]))
            cluster_ids.append(int(hit["cluster_id"]))
            cluster_sizes.append(int(hit["cluster_size"]))
            cluster_confidences.append(float(hit["cluster_confidence"]))
            match_weights.append(float(hit["match_weight"]))
            match_probabilities.append(float(hit["match_probability"]))
            decisions.append(str(hit["decision"]))

    return pl.DataFrame(
        {
            "query_index": pl.Series("query_index", query_indices, dtype=pl.UInt32),
            "rank": pl.Series("rank", ranks, dtype=pl.UInt32),
            "record_id": pl.Series("record_id", record_ids, dtype=pl.UInt32),
            "record_key": pl.Series("record_key", record_keys, dtype=pl.String),
            "source": pl.Series("source", sources, dtype=pl.String),
            "cluster_id": pl.Series("cluster_id", cluster_ids, dtype=pl.UInt32),
            "cluster_size": pl.Series("cluster_size", cluster_sizes, dtype=pl.UInt32),
            "cluster_confidence": pl.Series("cluster_confidence", cluster_confidences, dtype=pl.Float32),
            "match_weight": pl.Series("match_weight", match_weights, dtype=pl.Float64),
            "match_probability": pl.Series("match_probability", match_probabilities, dtype=pl.Float64),
            "decision": pl.Series("decision", decisions, dtype=pl.String),
        }
    )


@dataclass(frozen=True)
class PolarsResolutionResult:
    """Zero-copy Polars Entity Resolution result with native Polars DataFrames."""

    df: pl.DataFrame | None
    clusters: pl.DataFrame
    golden: pl.DataFrame
    raw: ResolutionResult
    pairs: pl.DataFrame | None = None


def dedupe(
    df: pl.DataFrame,
    model: Model | str | None = None,
    *,
    key_col: str | None = None,
    attach: bool = True,
    overwrite: bool = False,
    **kwargs: Any,
) -> PolarsResolutionResult:
    """Deduplicate a Polars DataFrame via zero-copy Arrow C Stream interop.

    Parameters
    ----------
    df:
        Input ``polars.DataFrame``.
    model:
        Optional :class:`rmatch.Model` or TOML string. When ``None``, ``rmatch``
        infers a model automatically from the DataFrame columns.
    key_col:
        Optional column name to use as ``record_key`` (sets ``id_column`` on ``model``).
    attach:
        When ``True`` (default), attaches ``cluster_id``, ``cluster_size``, and
        ``cluster_confidence`` onto ``df`` and exposes it on ``result.df``.
    overwrite:
        When ``True``, allows replacing existing ``cluster_id`` / ``cluster_size`` /
        ``cluster_confidence`` columns on ``df`` when ``attach=True``.
    **kwargs:
        Additional keyword arguments forwarded to :func:`rmatch.dedupe`.
    """
    pl = _require_polars()
    if key_col is not None and key_col not in df.columns:
        raise ValueError(f"key_col {key_col!r} not found in DataFrame columns: {list(df.columns)}")

    effective_model, forward_kwargs = _resolve_model_with_key(model, key_col, kwargs)
    input_df = df
    effective_id_col = key_col
    if key_col is not None and effective_model is None:
        _check_auto_id_conflicts(df.columns, key_col)
        if key_col != "id":
            input_df = df.rename({key_col: "id"})
            effective_id_col = "id"

    has_side_effects = bool(forward_kwargs.get("emit_rgraph_path") or forward_kwargs.get("out_index_path"))
    if df.height == 0 and effective_model is None:
        if not input_df.columns:
            if has_side_effects:
                raise ValueError(
                    "cannot emit rgraph or index from a 0-column empty DataFrame without an explicit `model`"
                )
            return _empty_polars_resolution(pl, df, (), attach=attach, overwrite=overwrite)
        effective_model = _synthesize_empty_model(input_df.columns, link_mode="dedupe", id_column=effective_id_col)

    raw = rmatch.dedupe(_polars_to_arrow_input(input_df), model=effective_model, **forward_kwargs)
    clusters_df = _as_polars_df(pl, raw.clusters)
    pairs_df = _as_polars_df(pl, raw.pairs)
    golden_df = _as_polars_df(pl, raw.golden)
    attached_df = _attach_clusters(pl, df, clusters_df, overwrite=overwrite) if attach else None

    return PolarsResolutionResult(
        df=attached_df,
        clusters=clusters_df,
        golden=golden_df,
        raw=raw,
        pairs=pairs_df,
    )


def link(
    left: pl.DataFrame,
    right: pl.DataFrame,
    model: Model | str | None = None,
    *,
    left_key_col: str | None = None,
    right_key_col: str | None = None,
    **kwargs: Any,
) -> PolarsResolutionResult:
    """Link two Polars DataFrames strictly across sources via zero-copy Arrow streams."""
    pl = _require_polars()
    if left_key_col is not None and left_key_col not in left.columns:
        raise ValueError(f"left_key_col {left_key_col!r} not found in left DataFrame columns: {list(left.columns)}")
    if right_key_col is not None and right_key_col not in right.columns:
        raise ValueError(f"right_key_col {right_key_col!r} not found in right DataFrame columns: {list(right.columns)}")

    base_model, forward_kwargs = _resolve_model_with_key(model, None, kwargs)
    left_in = left
    right_in = right
    synthetic_key: str | None = None
    target_key: str | None = None

    if left_key_col is not None or right_key_col is not None:
        if left_key_col is not None and right_key_col is not None:
            if left_key_col == right_key_col:
                target_key = left_key_col
            elif base_model is None:
                _check_auto_id_conflicts(left_in.columns, left_key_col)
                _check_auto_id_conflicts(right_in.columns, right_key_col)
                if left_key_col != "id":
                    left_in = left_in.rename({left_key_col: "id"})
                if right_key_col != "id":
                    right_in = right_in.rename({right_key_col: "id"})
                target_key = "id"
            else:
                referenced = _model_referenced_columns(base_model)
                synthetic_key = "__rmatch_link_key"
                while synthetic_key in left_in.columns or synthetic_key in right_in.columns:
                    synthetic_key = f"_{synthetic_key}"
                if left_key_col in referenced:
                    left_in = left_in.with_columns(pl.col(left_key_col).alias(synthetic_key))
                else:
                    left_in = left_in.rename({left_key_col: synthetic_key})
                if right_key_col in referenced:
                    right_in = right_in.with_columns(pl.col(right_key_col).alias(synthetic_key))
                else:
                    right_in = right_in.rename({right_key_col: synthetic_key})
                target_key = synthetic_key
        elif left_key_col is not None:
            target_key = left_key_col
        else:
            target_key = right_key_col

    effective_model, forward_kwargs = _resolve_model_with_key(base_model, target_key, forward_kwargs)
    effective_id_col = target_key
    if target_key is not None and effective_model is None:
        if target_key in left_in.columns:
            _check_auto_id_conflicts(left_in.columns, target_key)
        if target_key in right_in.columns:
            _check_auto_id_conflicts(right_in.columns, target_key)
        if target_key != "id":
            if target_key in left_in.columns:
                left_in = left_in.rename({target_key: "id"})
            if target_key in right_in.columns:
                right_in = right_in.rename({target_key: "id"})
            effective_id_col = "id"

    has_side_effects = bool(forward_kwargs.get("emit_rgraph_path") or forward_kwargs.get("out_index_path"))
    if left_in.height == 0 and right_in.height == 0 and effective_model is None:
        combined_cols = list(dict.fromkeys([*left_in.columns, *right_in.columns]))
        if not combined_cols:
            if has_side_effects:
                raise ValueError(
                    "cannot emit rgraph or index from 0-column empty DataFrames without an explicit `model`"
                )
            return _empty_polars_resolution(pl, None, (), attach=False, overwrite=False)
        effective_model = _synthesize_empty_model(combined_cols, link_mode="link_only", id_column=effective_id_col)

    raw = rmatch.link(
        _polars_to_arrow_input(left_in),
        _polars_to_arrow_input(right_in),
        model=effective_model,
        **forward_kwargs,
    )
    clusters_df = _as_polars_df(pl, raw.clusters)
    pairs_df = _as_polars_df(pl, raw.pairs)
    golden_df = _as_polars_df(pl, raw.golden)
    if synthetic_key is not None and synthetic_key in golden_df.columns:
        golden_df = golden_df.drop(synthetic_key)

    return PolarsResolutionResult(
        df=None,
        clusters=clusters_df,
        golden=golden_df,
        raw=raw,
        pairs=pairs_df,
    )


def match_df(
    df: pl.DataFrame,
    index: Index,
    *,
    top_k: int = 5,
    min_probability: float = 0.5,
    group_by_cluster: bool = False,
) -> pl.DataFrame:
    """Match every row in a Polars DataFrame against a memory-mapped :class:`rmatch.Index`.

    Uses zero-copy ``index.match_arrow_stream(...)`` when supported by the native
    extension, falling back transparently to parallel ``index.match_batch(...)``.
    """
    pl = _require_polars()
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    if not math.isfinite(min_probability) or not (0.0 <= min_probability <= 1.0):
        raise ValueError("min_probability must be finite and within [0.0, 1.0]")
    _check_index_open(index)

    match_arrow = getattr(index, "match_arrow_stream", None)
    if callable(match_arrow):
        arrow_out = match_arrow(
            _polars_to_arrow_input(df),
            top_k=top_k,
            min_probability=min_probability,
            group_by_cluster=group_by_cluster,
        )
        return _as_polars_df(pl, arrow_out)

    if df.height == 0 or top_k == 0:
        return _hits_to_polars_df(pl, [])

    responses = index.match_batch(
        df.to_dicts(),
        top_k=top_k,
        min_probability=min_probability,
        group_by_cluster=group_by_cluster,
    )
    return _hits_to_polars_df(pl, responses)


class RmatchDataFrameNamespace:
    """Polars DataFrame namespace registered under ``df.rmatch``."""

    def __init__(self, df: pl.DataFrame) -> None:
        self._df = df

    def dedupe(
        self,
        model: Model | str | None = None,
        *,
        key_col: str | None = None,
        attach: bool = True,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> PolarsResolutionResult:
        """Deduplicate this DataFrame using :func:`rmatch.polars.dedupe`."""
        return dedupe(self._df, model=model, key_col=key_col, attach=attach, overwrite=overwrite, **kwargs)

    def link(
        self,
        right: pl.DataFrame,
        model: Model | str | None = None,
        *,
        left_key_col: str | None = None,
        right_key_col: str | None = None,
        **kwargs: Any,
    ) -> PolarsResolutionResult:
        """Link this DataFrame against ``right`` using :func:`rmatch.polars.link`."""
        return link(
            self._df,
            right,
            model=model,
            left_key_col=left_key_col,
            right_key_col=right_key_col,
            **kwargs,
        )

    def match(
        self,
        index: Index,
        *,
        top_k: int = 5,
        min_probability: float = 0.5,
        group_by_cluster: bool = False,
    ) -> pl.DataFrame:
        """Match rows in this DataFrame against ``index`` using :func:`rmatch.polars.match_df`."""
        return match_df(
            self._df,
            index,
            top_k=top_k,
            min_probability=min_probability,
            group_by_cluster=group_by_cluster,
        )


def register_polars_namespace() -> None:
    """Register the ``df.rmatch`` DataFrame namespace on Polars (idempotent and thread-safe)."""
    pl = _require_polars()
    df_cls = pl.DataFrame
    with _NAMESPACE_LOCK:
        if df_cls in _REGISTERED_DF_CLASSES:
            return
        pl.api.register_dataframe_namespace("rmatch")(RmatchDataFrameNamespace)
        _REGISTERED_DF_CLASSES.add(df_cls)
