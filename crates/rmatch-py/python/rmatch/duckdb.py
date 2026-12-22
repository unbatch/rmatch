"""Zero-copy DuckDB integration and Arrow-vectorized SQL UDFs for ``rmatch``.

DuckDB is imported lazily so ``import rmatch`` and ``import rmatch.duckdb`` succeed
without ``duckdb`` installed; calling any integration function raises a clear
:class:`ImportError` with installation instructions when DuckDB is absent.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import rmatch
from rmatch import Index, Model, ResolutionResult

if TYPE_CHECKING:
    import duckdb  # ty: ignore[import-not-found]
    import pyarrow as pa  # ty: ignore[import-not-found]

__all__ = [
    "DuckDbResolutionResult",
    "dedupe",
    "link",
    "match",
    "register_udfs",
]

_MAX_MATCH_JSON_BYTES: Final[int] = 256 * 1024
_NUMPY_WORD_RE: Final[re.Pattern[str]] = re.compile(r"\bnumpy\b")
_ARROW_WORD_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:pyarrow|arrow)\b")
_ARROW_OR_NUMPY_WORD_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:pyarrow|arrow|numpy)\b")
_NUMPY_UNAVAILABLE_TOKENS: Final[tuple[str, ...]] = (
    "required",
    "installed",
    "import",
    "not found",
    "no module",
)
_ARROW_UNAVAILABLE_TOKENS: Final[tuple[str, ...]] = (
    "required",
    "installed",
    "import",
    "not found",
    "not supported",
    "unsupported",
    "unavailable",
    "not implemented",
    "no module",
    "halted",
)
_AUTO_ID_COLUMNS: Final[frozenset[str]] = frozenset({"id", "record_id", "rec_id", "key", "uid"})
_KNOWN_NORMALIZE_MODES: Final[frozenset[str]] = frozenset(
    {
        "none",
        "lower_trim",
        "lower",
        "ascii_fold",
        "ascii",
        "kz_ru_lat",
        "phonetic",
        "opf_strip",
        "name_tokens",
        "phone",
        "date",
        "iin_bin",
        "email",
        "id_alnum",
        "alias_kz_ru_lat",
    }
)


def _require_duckdb() -> Any:
    try:
        import duckdb  # type: ignore[import-not-found]  # ty: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "duckdb is required for rmatch.duckdb; install with `pip install 'rmatch-py[duckdb]'`"
        ) from exc
    return duckdb


def _require_pyarrow() -> Any:
    try:
        import pyarrow as pa  # type: ignore[import-not-found]  # ty: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for rmatch.duckdb Arrow interop; "
            "install with `pip install 'rmatch-py[arrow,duckdb]'`"
        ) from exc
    return pa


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


def _to_relation(con: duckdb.DuckDBPyConnection, query_or_rel: str | duckdb.DuckDBPyRelation) -> duckdb.DuckDBPyRelation:
    if isinstance(query_or_rel, str):
        return con.sql(query_or_rel)
    return query_or_rel


def _relation_to_arrow(rel: duckdb.DuckDBPyRelation) -> Any:
    """Return a zero-copy Arrow streamable object from a DuckDB relation."""
    if hasattr(rel, "__arrow_c_stream__"):
        return rel
    arrow_fn = getattr(rel, "arrow", None)
    if callable(arrow_fn):
        return arrow_fn()
    raise TypeError(f"expected a SQL string or DuckDBPyRelation, got {type(rel).__name__}")


def _arrow_to_table(arrow_obj: Any) -> pa.Table:
    """Materialize a DuckDB relation, RecordBatchReader, or streamable object into a ``pa.Table``."""
    to_arrow_table = getattr(arrow_obj, "to_arrow_table", None)
    if callable(to_arrow_table):
        return to_arrow_table()
    read_all = getattr(arrow_obj, "read_all", None)
    if callable(read_all):
        return read_all()
    if hasattr(arrow_obj, "to_pylist"):
        return arrow_obj
    pa = _require_pyarrow()
    return pa.table(arrow_obj)


def _from_arrow_relation(con: duckdb.DuckDBPyConnection, arrow_obj: Any) -> duckdb.DuckDBPyRelation:
    """Wrap an Arrow table, stream, or raw PyCapsule as a DuckDB relation via ``con.from_arrow``."""
    if not hasattr(arrow_obj, "__arrow_c_stream__") and type(arrow_obj).__name__ == "PyCapsule":
        arrow_obj = rmatch._CapsuleWrapper(arrow_obj)
    return con.from_arrow(arrow_obj)


def _resolve_model_with_key(
    model: Model | str | None,
    key_col: str | None,
    kwargs: dict[str, Any],
) -> tuple[Model | str | None, dict[str, Any]]:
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


def _rename_arrow_key_to_id(arrow_obj: Any, key_col: str) -> pa.Table:
    table = _arrow_to_table(arrow_obj)
    names = list(table.column_names)
    if key_col not in names:
        raise ValueError(f"key_col {key_col!r} not found in relation columns: {names}")
    _check_auto_id_conflicts(names, key_col)
    if key_col == "id":
        return table
    renamed = ["id" if c == key_col else c for c in names]
    return table.rename_columns(renamed)


def _synthesize_empty_model(
    columns: Sequence[str],
    *,
    link_mode: str = "dedupe",
    id_column: str | None = None,
) -> Model | None:
    """Build a minimal valid schema-derived ``Model`` so 0-row relations never fail auto-model validation."""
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


def _empty_duckdb_resolution(con: duckdb.DuckDBPyConnection, columns: Sequence[str]) -> DuckDbResolutionResult:
    pa = _require_pyarrow()
    clusters_tbl = pa.table(
        {
            "record_id": pa.array([], type=pa.uint32()),
            "record_key": pa.array([], type=pa.string()),
            "source": pa.array([], type=pa.string()),
            "cluster_id": pa.array([], type=pa.uint32()),
            "cluster_size": pa.array([], type=pa.uint32()),
            "cluster_confidence": pa.array([], type=pa.float32()),
        }
    )
    pairs_tbl = pa.table(
        {
            "left_id": pa.array([], type=pa.uint32()),
            "right_id": pa.array([], type=pa.uint32()),
            "left_key": pa.array([], type=pa.string()),
            "right_key": pa.array([], type=pa.string()),
            "match_weight": pa.array([], type=pa.float32()),
            "match_probability": pa.array([], type=pa.float32()),
            "vetoed": pa.array([], type=pa.bool_()),
        }
    )
    golden_cols: dict[str, Any] = {
        "cluster_id": pa.array([], type=pa.uint32()),
        "member_count": pa.array([], type=pa.uint32()),
        "confidence": pa.array([], type=pa.float32()),
    }
    used = {"cluster_id", "member_count", "confidence"}
    for col in columns:
        name = col
        while name in used:
            name = f"attr_{name}"
        used.add(name)
        golden_cols[name] = pa.array([], type=pa.string())
    golden_tbl = pa.table(golden_cols)
    raw = ResolutionResult(
        clusters=clusters_tbl,
        pairs=pairs_tbl,
        golden=golden_tbl,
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
    return DuckDbResolutionResult(
        clusters=_from_arrow_relation(con, clusters_tbl),
        golden=_from_arrow_relation(con, golden_tbl),
        raw=raw,
        pairs=_from_arrow_relation(con, pairs_tbl),
    )


def _is_relation_empty(rel: duckdb.DuckDBPyRelation) -> bool:
    limit_fn = getattr(rel, "limit", None)
    if callable(limit_fn):
        return len(limit_fn(1).fetchall()) == 0
    return _arrow_to_table(_relation_to_arrow(rel)).num_rows == 0


def _hits_to_arrow_table(responses: list[dict[str, Any]]) -> pa.Table:
    """Flatten ``Index.match_batch`` responses into a strongly typed PyArrow Table."""
    pa = _require_pyarrow()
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

    return pa.table(
        {
            "query_index": pa.array(query_indices, type=pa.uint32()),
            "rank": pa.array(ranks, type=pa.uint32()),
            "record_id": pa.array(record_ids, type=pa.uint32()),
            "record_key": pa.array(record_keys, type=pa.string()),
            "source": pa.array(sources, type=pa.string()),
            "cluster_id": pa.array(cluster_ids, type=pa.uint32()),
            "cluster_size": pa.array(cluster_sizes, type=pa.uint32()),
            "cluster_confidence": pa.array(cluster_confidences, type=pa.float32()),
            "match_weight": pa.array(match_weights, type=pa.float64()),
            "match_probability": pa.array(match_probabilities, type=pa.float64()),
            "decision": pa.array(decisions, type=pa.string()),
        }
    )


def _validate_kz_iin_bin_fallback(value: str) -> bool:
    """Pure-Python Kazakhstan 12-digit IIN/BIN mod-11 two-pass checksum validator."""
    s = value.strip(" \t\r\n")
    if len(s) != 12 or not s.isascii() or not s.isdigit() or s == "000000000000":
        return False
    digits = [ord(ch) - 48 for ch in s]
    w1 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
    rem = sum(d * w for d, w in zip(digits[:11], w1)) % 11
    if rem == 10:
        w2 = (3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2)
        rem = sum(d * w for d, w in zip(digits[:11], w2)) % 11
    return rem < 10 and rem == digits[11]


def _normalize_scalar(text: str, mode: str) -> str:
    norm_text = getattr(rmatch, "normalize_text", None)
    if callable(norm_text):
        return str(norm_text(mode, text))
    norm_value = getattr(rmatch, "normalize_value", None)
    if callable(norm_value):
        return str(norm_value(text, mode))
    norm_mode = mode.strip().lower()
    if norm_mode not in _KNOWN_NORMALIZE_MODES:
        raise ValueError(f"unknown normalize mode {mode!r}")
    if norm_mode == "none":
        return text
    return " ".join(text.strip().lower().split())


def _validate_id_scalar(kind: str, value: str) -> bool:
    validate_id_fn = getattr(rmatch, "validate_id", None)
    if callable(validate_id_fn):
        res = validate_id_fn(kind, value)
        if isinstance(res, bool):
            return res
        if isinstance(res, Mapping):
            return bool(res.get("valid", False))
        return bool(res)

    norm_kind = kind.strip().lower()
    if norm_kind in ("kz_iin_bin", "iin_bin", "iin", "bin"):
        validate_iin_fn = getattr(rmatch, "validate_iin_bin", None)
        if callable(validate_iin_fn):
            res = validate_iin_fn(value)
            if isinstance(res, Mapping):
                return bool(res.get("valid", False))
            return bool(res)
        return _validate_kz_iin_bin_fallback(value)
    raise ValueError(f"unsupported id kind {kind!r}")


def _reject_non_finite_json(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed in rmatch_match_json")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float {token!r} is not allowed in rmatch_match_json")
    return val


def _safe_parse_record_json(raw: str) -> dict[str, Any]:
    if len(raw.encode("utf-8")) > _MAX_MATCH_JSON_BYTES:
        raise ValueError(f"rmatch_match_json input exceeds {_MAX_MATCH_JSON_BYTES} bytes")
    parsed = json.loads(raw, parse_constant=_reject_non_finite_json, parse_float=_parse_finite_float)
    if not isinstance(parsed, dict):
        raise TypeError(f"rmatch_match_json expects a JSON object, got {type(parsed).__name__}")
    return parsed


def _is_udf_registration_duckdb_error(
    duckdb_mod: Any,
    exc: BaseException,
    *,
    allow_not_implemented: bool = False,
) -> bool:
    invalid_cls = getattr(duckdb_mod, "InvalidInputException", None)
    if isinstance(invalid_cls, type) and issubclass(invalid_cls, BaseException) and isinstance(exc, invalid_cls):
        return True
    if allow_not_implemented:
        not_impl_cls = getattr(duckdb_mod, "NotImplementedException", None)
        if isinstance(not_impl_cls, type) and issubclass(not_impl_cls, BaseException) and isinstance(exc, not_impl_cls):
            return True
    base_err_cls = getattr(duckdb_mod, "Error", None)
    return isinstance(base_err_cls, type) and issubclass(base_err_cls, BaseException) and type(exc) is base_err_cls


def _is_missing_numpy_error(duckdb_mod: Any, exc: BaseException) -> bool:
    msg = str(exc).lower()
    if isinstance(exc, ImportError):
        return bool(_NUMPY_WORD_RE.search(msg))
    if not _is_udf_registration_duckdb_error(duckdb_mod, exc, allow_not_implemented=False):
        return False
    return bool(_NUMPY_WORD_RE.search(msg)) and any(tok in msg for tok in _NUMPY_UNAVAILABLE_TOKENS)


def _is_arrow_udf_unavailable(duckdb_mod: Any, exc: BaseException) -> bool:
    if _is_missing_numpy_error(duckdb_mod, exc):
        return True
    msg = str(exc).lower()
    if isinstance(exc, ImportError):
        return bool(_ARROW_OR_NUMPY_WORD_RE.search(msg))
    if not _is_udf_registration_duckdb_error(duckdb_mod, exc, allow_not_implemented=True):
        return False
    if not _ARROW_WORD_RE.search(msg):
        return False
    not_impl_cls = getattr(duckdb_mod, "NotImplementedException", None)
    if isinstance(not_impl_cls, type) and issubclass(not_impl_cls, BaseException) and isinstance(exc, not_impl_cls):
        return True
    return any(tok in msg for tok in _ARROW_UNAVAILABLE_TOKENS)


def _replace_udf(
    duckdb_mod: Any,
    con: duckdb.DuckDBPyConnection,
    name: str,
    arrow_func: Any | None,
    native_func: Any,
    parameters: list[str],
    return_type: str,
) -> None:
    err_cls: type[BaseException] = getattr(duckdb_mod, "Error", RuntimeError)
    with suppress(err_cls):
        con.remove_function(name)
    if arrow_func is not None:
        try:
            con.create_function(
                name,
                arrow_func,
                parameters,
                return_type,
                type="arrow",
                null_handling="special",
            )
            return
        except Exception as exc:
            if not _is_arrow_udf_unavailable(duckdb_mod, exc):
                raise
    try:
        con.create_function(
            name,
            native_func,
            parameters,
            return_type,
            type="native",
            null_handling="special",
        )
    except Exception as native_exc:
        if _is_missing_numpy_error(duckdb_mod, native_exc):
            raise ImportError(
                "numpy is required by DuckDB's Python UDF API (`create_function`) for "
                "rmatch.duckdb.register_udfs; install with `pip install 'rmatch-py[duckdb]'` "
                "or `pip install numpy`"
            ) from native_exc
        raise


@dataclass(frozen=True)
class DuckDbResolutionResult:
    """Zero-copy DuckDB Entity Resolution result backed by native DuckDB relations."""

    clusters: duckdb.DuckDBPyRelation
    golden: duckdb.DuckDBPyRelation
    raw: ResolutionResult
    pairs: duckdb.DuckDBPyRelation | None = None


def dedupe(
    con: duckdb.DuckDBPyConnection,
    query_or_rel: str | duckdb.DuckDBPyRelation,
    model: Model | str | None = None,
    *,
    key_col: str | None = None,
    **kwargs: Any,
) -> DuckDbResolutionResult:
    """Deduplicate a DuckDB SQL query or relation via zero-copy Arrow interop."""
    _require_duckdb()
    rel = _to_relation(con, query_or_rel)
    rel_cols = list(getattr(rel, "columns", ()))
    if key_col is not None and rel_cols and key_col not in rel_cols:
        raise ValueError(f"key_col {key_col!r} not found in relation columns: {rel_cols}")

    effective_model, forward_kwargs = _resolve_model_with_key(model, key_col, kwargs)
    has_side_effects = bool(forward_kwargs.get("emit_rgraph_path") or forward_kwargs.get("out_index_path"))

    if effective_model is None and not rel_cols and _is_relation_empty(rel):
        if has_side_effects:
            raise ValueError(
                "cannot emit rgraph or index from a 0-column empty relation without an explicit `model`"
            )
        return _empty_duckdb_resolution(con, ())

    arrow_input = _relation_to_arrow(rel)
    effective_id_col = key_col
    if key_col is not None and effective_model is None:
        if rel_cols:
            _check_auto_id_conflicts(rel_cols, key_col)
        if key_col != "id":
            arrow_input = _rename_arrow_key_to_id(arrow_input, key_col)
            effective_id_col = "id"
            if arrow_input.num_rows == 0:
                effective_model = _synthesize_empty_model(
                    arrow_input.column_names,
                    link_mode="dedupe",
                    id_column=effective_id_col,
                )

    try:
        raw = rmatch.dedupe(arrow_input, model=effective_model, **forward_kwargs)
    except ValueError:
        if effective_model is not None or not _is_relation_empty(rel):
            raise
        if not rel_cols:
            if has_side_effects:
                raise
            return _empty_duckdb_resolution(con, ())
        synth_cols = ["id" if (key_col is not None and c == key_col) else c for c in rel_cols]
        synth_model = _synthesize_empty_model(synth_cols, link_mode="dedupe", id_column=effective_id_col)
        if synth_model is None:
            if has_side_effects:
                raise
            return _empty_duckdb_resolution(con, ())
        retry_input = (
            _rename_arrow_key_to_id(_relation_to_arrow(rel), key_col)
            if (key_col is not None and key_col != "id")
            else _relation_to_arrow(rel)
        )
        raw = rmatch.dedupe(retry_input, model=synth_model, **forward_kwargs)

    return DuckDbResolutionResult(
        clusters=_from_arrow_relation(con, raw.clusters),
        golden=_from_arrow_relation(con, raw.golden),
        raw=raw,
        pairs=_from_arrow_relation(con, raw.pairs),
    )


def link(
    con: duckdb.DuckDBPyConnection,
    left: str | duckdb.DuckDBPyRelation,
    right: str | duckdb.DuckDBPyRelation,
    model: Model | str | None = None,
    **kwargs: Any,
) -> DuckDbResolutionResult:
    """Link two DuckDB SQL queries or relations strictly across sources via zero-copy Arrow."""
    _require_duckdb()
    left_rel = _to_relation(con, left)
    right_rel = _to_relation(con, right)
    left_cols = list(getattr(left_rel, "columns", ()))
    right_cols = list(getattr(right_rel, "columns", ()))

    effective_model, forward_kwargs = _resolve_model_with_key(model, None, kwargs)
    has_side_effects = bool(forward_kwargs.get("emit_rgraph_path") or forward_kwargs.get("out_index_path"))

    combined_cols = list(dict.fromkeys([*left_cols, *right_cols]))
    if effective_model is None and not combined_cols and _is_relation_empty(left_rel) and _is_relation_empty(right_rel):
        if has_side_effects:
            raise ValueError(
                "cannot emit rgraph or index from 0-column empty relations without an explicit `model`"
            )
        return _empty_duckdb_resolution(con, ())

    left_in = _relation_to_arrow(left_rel)
    right_in = _relation_to_arrow(right_rel)

    try:
        raw = rmatch.link(left_in, right_in, model=effective_model, **forward_kwargs)
    except ValueError:
        if effective_model is not None or not (_is_relation_empty(left_rel) and _is_relation_empty(right_rel)):
            raise
        synth_model = _synthesize_empty_model(combined_cols, link_mode="link_only")
        if synth_model is None:
            if has_side_effects:
                raise
            return _empty_duckdb_resolution(con, ())
        raw = rmatch.link(_relation_to_arrow(left_rel), _relation_to_arrow(right_rel), model=synth_model, **forward_kwargs)

    return DuckDbResolutionResult(
        clusters=_from_arrow_relation(con, raw.clusters),
        golden=_from_arrow_relation(con, raw.golden),
        raw=raw,
        pairs=_from_arrow_relation(con, raw.pairs),
    )


def match(
    con: duckdb.DuckDBPyConnection,
    query_or_rel: str | duckdb.DuckDBPyRelation,
    index: Index,
    *,
    top_k: int = 5,
    min_probability: float = 0.5,
    group_by_cluster: bool = False,
) -> duckdb.DuckDBPyRelation:
    """Match rows from a DuckDB query or relation against a memory-mapped :class:`rmatch.Index`.

    Uses zero-copy ``index.match_arrow_stream(...)`` when available, falling back
    transparently to parallel ``index.match_batch(...)`` and returning a native
    :class:`duckdb.DuckDBPyRelation`.
    """
    _require_duckdb()
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    if not math.isfinite(min_probability) or not (0.0 <= min_probability <= 1.0):
        raise ValueError("min_probability must be finite and within [0.0, 1.0]")
    _check_index_open(index)

    rel = _to_relation(con, query_or_rel)
    arrow_input = _relation_to_arrow(rel)

    match_arrow = getattr(index, "match_arrow_stream", None)
    if callable(match_arrow):
        arrow_out = match_arrow(
            arrow_input,
            top_k=top_k,
            min_probability=min_probability,
            group_by_cluster=group_by_cluster,
        )
        return _from_arrow_relation(con, arrow_out)

    if top_k == 0:
        return _from_arrow_relation(con, _hits_to_arrow_table([]))

    table = _arrow_to_table(arrow_input)
    records = table.to_pylist()
    if not records:
        return _from_arrow_relation(con, _hits_to_arrow_table([]))

    responses = index.match_batch(
        records,
        top_k=top_k,
        min_probability=min_probability,
        group_by_cluster=group_by_cluster,
    )
    return _from_arrow_relation(con, _hits_to_arrow_table(responses))


def register_udfs(
    con: duckdb.DuckDBPyConnection,
    *,
    index: Index | None = None,
    top_k: int = 5,
    min_probability: float = 0.5,
    group_by_cluster: bool = False,
) -> None:
    """Register ``rmatch`` SQL UDFs on a DuckDB connection (idempotent).

    Prefers Arrow-vectorized (``type="arrow"``) UDFs when ``pyarrow`` and DuckDB Arrow
    UDF support are available, and transparently falls back to scalar (``type="native"``)
    Python UDFs with identical SQL signatures and ``NULL`` semantics otherwise.

    Registered functions:
    - ``rmatch_normalize(text VARCHAR, mode VARCHAR) -> VARCHAR``
    - ``rmatch_validate_id(kind VARCHAR, value VARCHAR) -> BOOLEAN``
    - ``rmatch_match_json(record_json VARCHAR) -> VARCHAR`` (when ``index`` is provided;
      removed if ``index is None`` so stale closures do not linger)
    """
    duckdb_mod = _require_duckdb()
    try:
        pa: Any | None = _require_pyarrow()
    except ImportError:
        pa = None
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    if not math.isfinite(min_probability) or not (0.0 <= min_probability <= 1.0):
        raise ValueError("min_probability must be finite and within [0.0, 1.0]")
    if index is not None:
        _check_index_open(index)

    def _udf_normalize_native(text: str | None, mode: str | None) -> str | None:
        if text is None or mode is None:
            return None
        return _normalize_scalar(str(text), str(mode))

    def _udf_validate_id_native(kind: str | None, value: str | None) -> bool | None:
        if kind is None or value is None:
            return None
        return _validate_id_scalar(str(kind), str(value))

    arrow_normalize: Any | None = None
    arrow_validate_id: Any | None = None
    if pa is not None:
        pa_mod = pa

        def _udf_normalize_arrow(text_col: Any, mode_col: Any) -> Any:
            texts = text_col.to_pylist()
            modes = mode_col.to_pylist()
            out: list[str | None] = [
                None if (text is None or mode is None) else _normalize_scalar(str(text), str(mode))
                for text, mode in zip(texts, modes)
            ]
            return pa_mod.array(out, type=pa_mod.string())

        def _udf_validate_id_arrow(kind_col: Any, value_col: Any) -> Any:
            kinds = kind_col.to_pylist()
            values = value_col.to_pylist()
            out: list[bool | None] = [
                None if (kind is None or value is None) else _validate_id_scalar(str(kind), str(value))
                for kind, value in zip(kinds, values)
            ]
            return pa_mod.array(out, type=pa_mod.bool_())

        arrow_normalize = _udf_normalize_arrow
        arrow_validate_id = _udf_validate_id_arrow

    _replace_udf(
        duckdb_mod,
        con,
        "rmatch_normalize",
        arrow_normalize,
        _udf_normalize_native,
        ["VARCHAR", "VARCHAR"],
        "VARCHAR",
    )
    _replace_udf(
        duckdb_mod,
        con,
        "rmatch_validate_id",
        arrow_validate_id,
        _udf_validate_id_native,
        ["VARCHAR", "VARCHAR"],
        "BOOLEAN",
    )

    if index is not None:
        bound_index = index

        def _udf_match_json_native(record_json: str | None) -> str | None:
            _check_index_open(bound_index)
            if record_json is None:
                return None
            s = str(record_json).strip()
            if not s:
                return "[]"
            try:
                record = _safe_parse_record_json(s)
            except (ValueError, TypeError, RecursionError):
                return None
            if top_k == 0:
                hits: Any = []
            elif callable(getattr(bound_index, "match", None)):
                resp = bound_index.match(
                    record,
                    top_k=top_k,
                    min_probability=min_probability,
                    group_by_cluster=group_by_cluster,
                )
                hits = resp.get("hits", [])
            else:
                responses = bound_index.match_batch(
                    [record],
                    top_k=top_k,
                    min_probability=min_probability,
                    group_by_cluster=group_by_cluster,
                )
                hits = responses[0].get("hits", []) if responses else []
            return json.dumps(hits, ensure_ascii=False, allow_nan=False)

        arrow_match_json: Any | None = None
        if pa is not None:
            pa_mod = pa

            def _udf_match_json_arrow(record_json_col: Any) -> Any:
                _check_index_open(bound_index)
                raw_rows = record_json_col.to_pylist()
                out: list[str | None] = [None] * len(raw_rows)
                batch_positions: list[int] = []
                batch_records: list[dict[str, Any]] = []

                for pos, item in enumerate(raw_rows):
                    if item is None:
                        out[pos] = None
                        continue
                    s = str(item).strip()
                    if not s:
                        out[pos] = "[]"
                        continue
                    try:
                        record = _safe_parse_record_json(s)
                    except (ValueError, TypeError, RecursionError):
                        out[pos] = None
                        continue
                    batch_positions.append(pos)
                    batch_records.append(record)

                if batch_records:
                    if top_k == 0:
                        responses: list[dict[str, Any]] = [{"hits": []} for _ in batch_records]
                    elif callable(getattr(bound_index, "match_batch", None)):
                        responses = bound_index.match_batch(
                            batch_records,
                            top_k=top_k,
                            min_probability=min_probability,
                            group_by_cluster=group_by_cluster,
                        )
                    else:
                        responses = [
                            bound_index.match(
                                rec,
                                top_k=top_k,
                                min_probability=min_probability,
                                group_by_cluster=group_by_cluster,
                            )
                            for rec in batch_records
                        ]
                    for pos, resp in zip(batch_positions, responses):
                        hits = resp.get("hits", [])
                        out[pos] = json.dumps(hits, ensure_ascii=False, allow_nan=False)

                return pa_mod.array(out, type=pa_mod.string())

            arrow_match_json = _udf_match_json_arrow

        _replace_udf(
            duckdb_mod,
            con,
            "rmatch_match_json",
            arrow_match_json,
            _udf_match_json_native,
            ["VARCHAR"],
            "VARCHAR",
        )
    else:
        err_cls: type[BaseException] = getattr(duckdb_mod, "Error", RuntimeError)
        with suppress(err_cls):
            con.remove_function("rmatch_match_json")
