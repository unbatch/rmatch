"""End-to-end Python tests verifying zero-copy Arrow interop (PyArrow + DuckDB) and RMATCH01 index queries."""

from pathlib import Path
import duckdb
import pyarrow as pa
import rmatch


def test_normalizers_and_iin_bin():
    assert rmatch.normalize_text("kz_ru_lat", "НҰРЛАН АХМЕТОВ") == rmatch.normalize_text("kz_ru_lat", "Nurlan Akhmetov")
    assert rmatch.normalize_text("opf_strip", 'ТОО "Астана-Строй"') == "astana stroi"
    assert rmatch.normalize_text("email", "Alice.Smith+promo@GMAIL.COM") == "alicesmith@gmail.com"
    assert rmatch.normalize_text("id_alnum", "AB-123 / 456") == "AB123456"
    assert rmatch.normalize_text("alias_kz_ru_lat", "Нұрлан|Nurlan|Нурлан") == "nurlan"
    assert rmatch.normalize_text("alias_kz_ru_lat", '["Нұрлан", "Nurlan", "Ахмет"]') == "ahmet|nurlan"
    assert rmatch.validate_iin_bin("123456789012")["valid"] is False


def test_zero_copy_pyarrow_and_duckdb_dedupe_and_index(tmp_path: Path):
    tbl = pa.table(
        {
            "id": ["r0", "r1", "r2", "r3"],
            "name": ["Нұрлан Ахметов", "Nurlan Akhmetov", "Әлия Серікова", "Aliya Serikova"],
            "dob": ["1990-05-14", "14.05.1990", "1988-02-20", "20.02.1988"],
            "phone": ["+7 (701) 555-12-34", "87015551234", "+7 702 111 22 33", "87021112233"],
            "city": ["Астана", "Astana", "Алматы", "Almaty"],
        }
    )
    idx_path = tmp_path / "py_test.rmatch"
    rg_path = tmp_path / "py_test.rgraph"

    res = rmatch.dedupe(tbl, out_index_path=str(idx_path), emit_rgraph_path=str(rg_path))
    assert res.clusters.num_rows == 4
    assert res.summary["cluster_summary"]["cluster_count"] == 2
    assert idx_path.exists()
    assert rg_path.exists()

    # Query the Arrow output directly in DuckDB with zero conversion!
    clusters_arrow = res.clusters
    distinct_clusters = duckdb.sql("SELECT COUNT(DISTINCT cluster_id) FROM clusters_arrow").fetchall()[0][0]
    assert distinct_clusters == 2

    # Open RMATCH01 index from Python and run real-time match with Waterfall explainability
    idx = rmatch.Index.open(str(idx_path), verify_mode="full")
    assert idx.record_count == 4
    assert idx.cluster_count == 2
    hits = idx.match({"name": "NURLAN AHMETOV", "dob": "1990-05-14", "phone": "87015551234", "city": "Astana"})
    assert len(hits["hits"]) >= 1
    assert hits["hits"][0]["match_probability"] > 0.90


def test_zero_copy_duckdb_link():
    left = duckdb.sql(
        "SELECT 'l1' AS id, 'ТОО \"Астана-Строй\"' AS company, 'Астана' AS city "
        "UNION ALL SELECT 'l2', 'АО КазМунайГаз', 'Астана'"
    )
    right = duckdb.sql(
        "SELECT 's1' AS id, 'ZHSHS ASTANA STROY LLP' AS company, 'Astana' AS city "
        "UNION ALL SELECT 's2', 'Other Firm LLC', 'Almaty'"
    )
    res = rmatch.link(left, right)
    assert res.pairs.num_rows >= 1
    assert res.summary["cluster_summary"]["multi_record_clusters"] == 1


def test_arrow_typed_date_timestamp_and_dictionary_columns():
    import datetime

    tbl = pa.table(
        {
            "id": ["t0", "t1", "t2"],
            "name": ["Нұрлан Ахметов", "Nurlan Akhmetov", "Алия Серикова"],
            "dob": pa.array(
                [datetime.datetime(1990, 5, 14), datetime.datetime(1990, 5, 14), datetime.datetime(1988, 2, 20)],
                type=pa.timestamp("ms"),
            ),
            "city": pa.DictionaryArray.from_arrays(
                pa.array([0, 1, 2], type=pa.int32()),
                pa.array(["Астана", "Astana", "Алматы"]),
            ),
        }
    )
    res = rmatch.dedupe(tbl)
    assert res.summary["cluster_summary"]["cluster_count"] == 2


def test_index_pathlike_context_manager_nan_and_io_errors(tmp_path: Path):
    from decimal import Decimal
    import pytest

    class _FakeNumpyFloat32:
        def __init__(self, v: float) -> None:
            self._v = v

        def item(self) -> float:
            return self._v

        def __str__(self) -> str:
            return str(self._v)

    tbl = pa.table(
        {
            "id": ["a1", "a2"],
            "name": ["Нұрлан Ахметов", "Nurlan Akhmetov"],
            "dob": ["1990-05-14", "1990-05-14"],
            "phone": ["+7 701 555 12 34", "87015551234"],
            "city": ["Астана", "Astana"],
        }
    )
    idx_path = tmp_path / "ctx.rmatch"
    rmatch.dedupe(tbl, out_index_path=idx_path, run_em=True)

    with rmatch.Index.open(idx_path, verify_mode="full") as idx:
        assert not idx.closed
        # Numeric scalars, integral floats (without .0), Decimal, NumPy-like .item() NaN/Inf -> "" must work cleanly
        hits = idx.match(
            {
                "name": "NURLAN AKHMETOV",
                "phone": _FakeNumpyFloat32(87015551234.0),
                "dob": _FakeNumpyFloat32(float("nan")),
                "city": "Astana",
                "extra_dec_nan": Decimal("NaN"),
                "extra_dec_int": Decimal("42.0"),
            },
            top_k=5,
            min_probability=0.5,
        )
        assert len(hits["hits"]) >= 1
        assert rmatch._clean_scalar(_FakeNumpyFloat32(float("nan"))) == ""
        assert rmatch._clean_scalar(_FakeNumpyFloat32(12.0)) == 12
        assert rmatch._clean_scalar(Decimal("NaN")) == ""
        assert rmatch._clean_scalar(Decimal("42.0")) == 42
        with pytest.raises(ValueError):
            idx.match({"name": "Nurlan"}, min_probability=float("nan"))

    assert idx.closed
    with pytest.raises(ValueError, match="closed"):
        _ = idx.record_count

    with pytest.raises(OSError):
        rmatch.Index.open(tmp_path / "missing_does_not_exist.rmatch")


def test_fluent_model_dsl_presets_golden_train_explain_and_batch(tmp_path: Path):
    # All 4 domain presets validate and serialize cleanly to TOML
    for preset in (
        rmatch.Model.person_global(),
        rmatch.Model.person_kz(),
        rmatch.Model.company(),
        rmatch.Model.product(),
    ):
        toml_str = preset.to_toml()
        roundtrip = rmatch.Model.from_toml(toml_str)
        assert roundtrip.to_dict()["name"] == preset.to_dict()["name"]

    # Fluent ModelBuilder DSL with swap_column, stop_tokens, and diagnostics
    custom = (
        rmatch.ModelBuilder.builder("person_swap_demo")
        .id_column("id")
        .display_column("first_name")
        .thresholds(match=0.80, review=0.45, prior_lambda=0.02)
        .block_equi("by_dob", [{"column": "dob", "normalizer": "date"}])
        .block_snm("by_surname", "last_name", normalizer="kz_ru_lat", window=4, stop_tokens=["jr", "sr"])
        .compare("first_name", "first_name", comparator="monge_elkan", normalizer="kz_ru_lat", swap_column="last_name")
        .compare("last_name", "last_name", comparator="monge_elkan", normalizer="kz_ru_lat", swap_column="first_name")
        .compare("dob", "dob", comparator="date_tolerance_days", normalizer="date")
        .compare("email", "email", comparator="exact", normalizer="email")
        .rgraph_attributes(["email"], emit_cannot_link=True)
        .build()
    )
    assert isinstance(custom.diagnostics(), list)

    tbl = pa.table(
        {
            "id": ["p0", "p1", "p2", "p3"],
            "first_name": ["Nurlan", "Akhmetov", "Aliya", "Aliya"],
            "last_name": ["Akhmetov", "Nurlan", "Serikova", "Serikova"],
            "dob": ["1990-05-14", "1990-05-14", "1988-02-20", "1988-02-20"],
            "email": ["n.akhmetov@gmail.com", "nakhmetov+work@gmail.com", "aliya@example.com", "aliya@example.com"],
        }
    )

    # Semi-supervised EM training + HTML rendering
    trained = rmatch.train(
        tbl,
        model=custom,
        max_iters=10,
        u_sample_pairs=500,
        labeled_pairs=[("p0", "p1", True), ("p0", "p2", False)],
    )
    assert trained.validation_f1 is not None and trained.validation_f1 >= 0.99
    assert trained.calibrated_threshold is not None
    train_html = trained._repr_html_()
    assert "rmatch EM Training" in train_html
    assert "val_F1=" in train_html

    # Dedupe with golden Arrow table output and RMATCH01 index
    idx_path = tmp_path / "tier_b.rmatch"
    res = rmatch.dedupe(tbl, model=custom, out_index_path=idx_path)
    assert res.clusters.num_rows == 4
    assert res.golden.num_rows == 2
    assert "cluster_id" in res.golden.column_names
    assert "email" in res.golden.column_names
    golden_arrow = res.golden
    golden_rows = duckdb.sql("SELECT COUNT(*) FROM golden_arrow WHERE member_count = 2").fetchall()[0][0]
    assert golden_rows == 2

    # Pairwise explain with XSS-safe HTML rendering (verify real rule names, non-zero weights, and hard veto banner)
    expl = rmatch.explain(
        {"first_name": "Nurlan", "last_name": "Akhmetov", "dob": "1990-05-14", "email": "n.akhmetov@gmail.com"},
        {"first_name": "Akhmetov", "last_name": "Nurlan", "dob": "1990-05-14", "email": "nakhmetov+tag@gmail.com"},
        model=custom,
    )
    assert expl["decision"] == "match"
    expl_html = expl._repr_html_()
    assert "rmatch Waterfall" in expl_html
    assert "#16a34a" in expl_html
    assert "<td>first_name</td>" in expl_html
    assert "<td>email</td>" in expl_html
    assert "log2=+0.00" not in expl_html, f"total match_weight must not render as 0.00: {expl_html}"
    assert f"log2={expl['match_weight']:+.2f}" in expl_html
    assert "#15803d" in expl_html, "positive bayes_factor_log2 steps must render in green"

    veto_model = (
        rmatch.Model.builder("veto_test")
        .block_equi("by_name", ["name"])
        .compare("id_exact", "ext_id", comparator="exact", normalizer="id_alnum", cannot_link_on_mismatch=True)
        .compare("name", "name", comparator="jaro_winkler", normalizer="kz_ru_lat")
    )
    veto_expl = rmatch.explain(
        {"ext_id": "AB-111", "name": "Nurlan Akhmetov"},
        {"ext_id": "AB-222", "name": "Nurlan Akhmetov"},
        model=veto_model,
    )
    assert veto_expl["decision"] == "vetoed"
    veto_html = veto_expl._repr_html_()
    assert "(HARD VETO)" in veto_html
    assert "[VETO]" in veto_html
    assert "<td>id_exact</td>" in veto_html

    xss_expl = rmatch.explain(
        {"first_name": "<script>alert(1)</script>", "last_name": "Test", "dob": "1990-01-01", "email": "a@b.c"},
        {"first_name": "Other", "last_name": "Test", "dob": "1990-01-01", "email": "a@b.c"},
        model=custom,
    )
    assert "<script>" not in xss_expl._repr_html_()
    assert "&lt;script&gt;" in xss_expl._repr_html_()

    # Index warm_hybrid, group_by_cluster, parallel match_batch (>=16), top_clusters, explain_ids HTML
    with rmatch.Index.open(idx_path, verify_mode="full").warm_hybrid() as idx:
        grouped = idx.match(
            {"first_name": "Nurlan", "last_name": "Akhmetov", "dob": "1990-05-14", "email": "n.akhmetov@gmail.com"},
            top_k=10,
            min_probability=0.5,
            group_by_cluster=True,
        )
        cids = [h["cluster_id"] for h in grouped["hits"]]
        assert len(cids) == len(set(cids)) and len(cids) >= 1

        batch_queries = [
            {"first_name": "Nurlan", "last_name": "Akhmetov", "dob": "1990-05-14", "email": "n.akhmetov@gmail.com"}
            if i % 2 == 0
            else {"first_name": "Aliya", "last_name": "Serikova", "dob": "1988-02-20", "email": "aliya@example.com"}
            for i in range(20)
        ]
        batch_res = idx.match_batch(batch_queries, top_k=5, min_probability=0.5, group_by_cluster=True)
        assert len(batch_res) == 20
        assert all(len(r["hits"]) >= 1 for r in batch_res)

        top = idx.top_clusters(limit=5, min_size=2)
        assert len(top) == 2
        assert all(c["size"] == 2 for c in top)

        pair_expl = idx.explain_ids("p0", "p1")
        assert pair_expl["decision"] == "match"
        assert "rmatch Waterfall" in pair_expl._repr_html_()

        # Index.explain_records (with index model + POD TF), top_k=0, open_bytes zero-copy
        rec_expl = idx.explain_records(
            {"first_name": "Nurlan", "last_name": "Akhmetov", "dob": "1990-05-14", "email": "n.akhmetov@gmail.com"},
            {"first_name": "Akhmetov", "last_name": "Nurlan", "dob": "1990-05-14", "email": "nakhmetov+work@gmail.com"},
        )
        assert rec_expl["decision"] == "match"
        zero_hits = idx.match({"first_name": "Nurlan", "last_name": "Akhmetov"}, top_k=0, min_probability=0.0)
        assert zero_hits["hits"] == []

    with rmatch.Index.open_bytes(idx_path.read_bytes(), verify_mode="full") as mem_idx:
        assert mem_idx.record_count == 4

    # _clean_scalar encodes Python list/tuple as JSON for AliasKzRuLat, anti_chaining preserves thresholds,
    # Model.link_mode + train(link_only) works cleanly, and dedupe supports dataset/force_external_spill/build_golden
    assert rmatch._clean_scalar(["Нұрлан", "Nurlan"]) == '["Нұрлан", "Nurlan"]'
    assert rmatch._clean_scalar([]) == ""
    m_ac = rmatch.Model.person_kz().anti_chaining(cut_threshold=0.72, missing_edge_penalty=0.15).anti_chaining(enabled=False)
    assert m_ac.to_dict()["anti_chaining"] is False
    assert abs(m_ac.to_dict()["anti_chaining_cut_threshold"] - 0.72) < 1e-9
    assert abs(m_ac.to_dict()["anti_chaining_missing_edge_penalty"] - 0.15) < 1e-9

    m_link = custom.link_mode("link_only")
    assert m_link.to_dict()["link_mode"] == "link_only"
    trained_from_link = rmatch.train(tbl, model=m_link, max_iters=5, u_sample_pairs=200)
    assert trained_from_link.model.to_dict()["link_mode"] == "dedupe"

    res_no_gold = rmatch.dedupe(tbl, model=custom, dataset="custom_ds", force_external_spill=True, build_golden=False)
    assert res_no_gold.golden.num_rows == 0
    assert res_no_gold.clusters.num_rows == 4


class _ProxyDuckDbConnection:
    """Thin proxy around a real DuckDBPyConnection for intercepting `create_function`."""

    def __init__(self, con: duckdb.DuckDBPyConnection, on_create: object) -> None:
        self._con = con
        self._on_create = on_create
        self.calls: list[tuple[str, str | None]] = []

    def create_function(self, name: str, func: object, *args: object, **kwargs: object) -> object:
        self.calls.append((name, kwargs.get("type")))  # type: ignore[arg-type]
        return self._on_create(self._con, name, func, *args, **kwargs)  # type: ignore[operator]

    def __getattr__(self, item: str) -> object:
        return getattr(self._con, item)


def _run_duckdb_udf_parity_suite(con: duckdb.DuckDBPyConnection, max_json_bytes: int) -> dict[str, object]:
    """Execute identical SQL queries exercising every registered UDF and return outputs for parity checks."""
    norm_rows = con.sql(
        """
        SELECT
            rmatch_normalize('НҰРЛАН АХМЕТОВ', 'kz_ru_lat'),
            rmatch_normalize('ТОО "Астана-Строй"', 'opf_strip'),
            rmatch_normalize('', 'lower_trim'),
            rmatch_normalize(NULL, 'kz_ru_lat'),
            rmatch_normalize('Нұрлан', NULL),
            rmatch_normalize(NULL, NULL)
        """
    ).fetchall()

    # Multi-row table test (exercises batching in Arrow path and row-by-row in Native path)
    id_rows = con.sql(
        """
        SELECT k, v, rmatch_validate_id(k, v) AS ok
        FROM (VALUES
            ('kz_iin_bin', '900514300121'),
            ('kz_iin_bin', '123456789012'),
            ('kz_iin_bin', ''),
            ('kz_iin_bin', NULL),
            (NULL, '900514300121'),
            (NULL, NULL)
        ) AS t(k, v)
        """
    ).fetchall()

    oversized_json = '{"name": "' + ("a" * (max_json_bytes + 1)) + '"}'
    match_rows = con.sql(
        """
        SELECT payload, rmatch_match_json(payload) AS hits_json
        FROM (VALUES
            ('{"name": "NURLAN AKHMETOV", "dob": "1990-05-14", "city": "Astana"}'),
            ('{"name": "Әлия Серікова", "dob": "1988-02-20", "city": "Алматы"}'),
            (''),
            ('   '),
            (NULL),
            ('{not valid json'),
            ('[1, 2, 3]'),
            ('{"name": NaN}'),
            (?)
        ) AS t(payload)
        """,
        params=[oversized_json],
    ).fetchall()

    return {"norm": norm_rows, "ids": id_rows, "match": match_rows}


def test_duckdb_register_udfs_arrow_and_native_fallback_parity(tmp_path: Path, monkeypatch):
    import json
    import os
    import re
    import subprocess
    import sys

    import pytest
    import rmatch.duckdb as rdb

    tbl = pa.table(
        {
            "id": ["u0", "u1", "u2"],
            "name": ["Нұрлан Ахметов", "Nurlan Akhmetov", "Әлия Серікова"],
            "dob": ["1990-05-14", "14.05.1990", "1988-02-20"],
            "city": ["Астана", "Astana", "Алматы"],
        }
    )
    idx_path = tmp_path / "duckdb_udf.rmatch"
    rmatch.dedupe(tbl, out_index_path=idx_path)

    def _forward(con: duckdb.DuckDBPyConnection, name: str, func: object, *args: object, **kwargs: object):
        return con.create_function(name, func, *args, **kwargs)

    def _reject_arrow(con: duckdb.DuckDBPyConnection, name: str, func: object, *args: object, **kwargs: object):
        if kwargs.get("type") == "arrow":
            raise duckdb.InvalidInputException(
                "Invalid Input Error: 'numpy' is required for this operation, but it wasn't installed"
            )
        return con.create_function(name, func, *args, **kwargs)

    with rmatch.Index.open(idx_path, verify_mode="full") as idx:
        # 1. Arrow fast-path (normal path when pyarrow + numpy are installed)
        con_arrow = duckdb.connect()
        try:
            proxy_arrow = _ProxyDuckDbConnection(con_arrow, _forward)
            rdb.register_udfs(proxy_arrow, index=idx, top_k=3, min_probability=0.5)  # type: ignore[arg-type]
            assert proxy_arrow.calls == [
                ("rmatch_normalize", "arrow"),
                ("rmatch_validate_id", "arrow"),
                ("rmatch_match_json", "arrow"),
            ]
            # Idempotent re-registration on Arrow path
            rdb.register_udfs(proxy_arrow, index=idx, top_k=3, min_probability=0.5)  # type: ignore[arg-type]
            arrow_results = _run_duckdb_udf_parity_suite(con_arrow, rdb._MAX_MATCH_JSON_BYTES)

            # Invalid normalize mode and invalid ID kind propagate errors
            with pytest.raises(duckdb.Error):
                con_arrow.sql("SELECT rmatch_normalize('abc', 'bogus_mode')").fetchall()
            with pytest.raises(duckdb.Error):
                con_arrow.sql("SELECT rmatch_validate_id('bogus_kind', '123')").fetchall()

            # Verify expected semantic values
            assert arrow_results["norm"] == [
                (
                    rmatch.normalize_text("kz_ru_lat", "НҰРЛАН АХМЕТОВ"),
                    "astana stroi",
                    "",
                    None,
                    None,
                    None,
                )
            ]
            assert [row[2] for row in arrow_results["ids"]] == [True, False, False, None, None, None]
            match_rows = arrow_results["match"]
            assert len(json.loads(match_rows[0][1])) >= 1
            assert len(json.loads(match_rows[1][1])) >= 1
            assert match_rows[2][1] == "[]"
            assert match_rows[3][1] == "[]"
            assert match_rows[4][1] is None
            assert match_rows[5][1] is None
            assert match_rows[6][1] is None
            assert match_rows[7][1] is None
            assert match_rows[8][1] is None  # oversized JSON > _MAX_MATCH_JSON_BYTES

            # top_k=0 returns "[]" in Arrow mode
            rdb.register_udfs(proxy_arrow, index=idx, top_k=0, min_probability=0.5)  # type: ignore[arg-type]
            assert con_arrow.sql("""SELECT rmatch_match_json('{"name": "Nurlan"}')""").fetchall() == [("[]",)]

            # Calling register_udfs without index removes rmatch_match_json
            rdb.register_udfs(proxy_arrow)  # type: ignore[arg-type]
            with pytest.raises(duckdb.Error):
                con_arrow.sql("SELECT rmatch_match_json('{}')").fetchall()
        finally:
            con_arrow.close()

        # 2. Native scalar fallback (Arrow create_function raises numpy-required InvalidInputException)
        con_native = duckdb.connect()
        try:
            proxy = _ProxyDuckDbConnection(con_native, _reject_arrow)
            rdb.register_udfs(proxy, index=idx, top_k=3, min_probability=0.5)  # type: ignore[arg-type]
            assert proxy.calls == [
                ("rmatch_normalize", "arrow"),
                ("rmatch_normalize", "native"),
                ("rmatch_validate_id", "arrow"),
                ("rmatch_validate_id", "native"),
                ("rmatch_match_json", "arrow"),
                ("rmatch_match_json", "native"),
            ]

            # Idempotent second registration in Native fallback mode
            rdb.register_udfs(proxy, index=idx, top_k=3, min_probability=0.5)  # type: ignore[arg-type]
            native_results = _run_duckdb_udf_parity_suite(con_native, rdb._MAX_MATCH_JSON_BYTES)

            # 100% identical outputs between Arrow and Native fallback paths
            assert native_results == arrow_results

            # Invalid normalize mode and invalid ID kind raise errors identically
            with pytest.raises(duckdb.Error):
                con_native.sql("SELECT rmatch_normalize('abc', 'bogus_mode')").fetchall()
            with pytest.raises(duckdb.Error):
                con_native.sql("SELECT rmatch_validate_id('bogus_kind', '123')").fetchall()

            # top_k=0 returns "[]" in Native fallback mode
            rdb.register_udfs(proxy, index=idx, top_k=0, min_probability=0.5)  # type: ignore[arg-type]
            assert con_native.sql("""SELECT rmatch_match_json('{"name": "Nurlan"}')""").fetchall() == [("[]",)]

            # Calling register_udfs without index removes rmatch_match_json cleanly
            rdb.register_udfs(proxy)  # type: ignore[arg-type]
            with pytest.raises(duckdb.Error):
                con_native.sql("SELECT rmatch_match_json('{}')").fetchall()
        finally:
            con_native.close()

        # 2b. Closed-index error parity across Arrow and Native modes (both non-NULL and NULL inputs)
        for mode_handler in (_forward, _reject_arrow):
            con_closed = duckdb.connect()
            idx_closed = rmatch.Index.open(idx_path, verify_mode="full")
            try:
                proxy_closed = _ProxyDuckDbConnection(con_closed, mode_handler)
                rdb.register_udfs(proxy_closed, index=idx_closed, top_k=3, min_probability=0.5)  # type: ignore[arg-type]
                idx_closed.close()
                with pytest.raises(duckdb.Error, match="closed"):
                    con_closed.sql("""SELECT rmatch_match_json('{"name": "Nurlan"}')""").fetchall()
                with pytest.raises(duckdb.Error, match="closed"):
                    con_closed.sql("SELECT rmatch_match_json(NULL)").fetchall()
            finally:
                idx_closed.close()
                con_closed.close()

        # 3. Missing pyarrow skips Arrow and registers native UDFs directly
        con_no_pa = duckdb.connect()
        try:
            proxy_no_pa = _ProxyDuckDbConnection(con_no_pa, _forward)
            monkeypatch.setattr(rdb, "_require_pyarrow", lambda: (_ for _ in ()).throw(ImportError("no pyarrow")))
            rdb.register_udfs(proxy_no_pa, index=idx, top_k=3, min_probability=0.5)  # type: ignore[arg-type]
            assert proxy_no_pa.calls == [
                ("rmatch_normalize", "native"),
                ("rmatch_validate_id", "native"),
                ("rmatch_match_json", "native"),
            ]
            assert _run_duckdb_udf_parity_suite(con_no_pa, rdb._MAX_MATCH_JSON_BYTES) == arrow_results
        finally:
            con_no_pa.close()
            monkeypatch.undo()

        # 4. If BOTH Arrow and Native fail due to missing numpy (DuckDB >=1.2.2 / 2.0.1 C++ requirement),
        #    register_udfs raises a clear ImportError with install guidance instead of raw InvalidInputException
        con_no_np = duckdb.connect()
        try:

            def _always_missing_numpy(
                con: duckdb.DuckDBPyConnection, name: str, func: object, *args: object, **kwargs: object
            ):
                raise duckdb.InvalidInputException(
                    "Invalid Input Error: 'numpy' is required for this operation, but it wasn't installed"
                )

            proxy_no_np = _ProxyDuckDbConnection(con_no_np, _always_missing_numpy)
            with pytest.raises(ImportError, match="numpy"):
                rdb.register_udfs(proxy_no_np)  # type: ignore[arg-type]
            assert proxy_no_np.calls == [
                ("rmatch_normalize", "arrow"),
                ("rmatch_normalize", "native"),
            ]
        finally:
            con_no_np.close()

        # Also test a fresh Python subprocess where numpy is unavailable before DuckDB caches imports
        pkg_root = str(Path(rdb.__file__).resolve().parents[1])
        sub_env = os.environ.copy()
        existing_pp = sub_env.get("PYTHONPATH")
        sub_env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing_pp}" if existing_pp else pkg_root
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.modules['numpy'] = None; "
                    "import duckdb, rmatch.duckdb as rdb; "
                    "con = duckdb.connect(); "
                    "rdb.register_udfs(con)"
                ),
            ],
            stdin=subprocess.DEVNULL,
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "ImportError" in proc.stderr and "rmatch.duckdb.register_udfs" in proc.stderr and "numpy" in proc.stderr

        # 5. Unrelated errors in create_function MUST NOT be swallowed or trigger fallback
        for err in (
            duckdb.ConnectionException("Connection Error: Connection already closed"),
            duckdb.ConnectionException("Connection Error: /data/arrow/db.duckdb closed"),
            duckdb.ConnectionException("Connection Error: /data/numpy/db.duckdb required"),
            duckdb.InvalidInputException("Invalid Input Error: Invalid parameter type"),
            duckdb.InvalidInputException("Invalid Input Error: cannot narrow parameter type"),
            duckdb.InvalidInputException("Invalid Input Error: Arrow UDF parameter count mismatch"),
            ImportError("No module named 'some_other_pkg'"),
            RuntimeError("unexpected internal error"),
        ):
            con_err = duckdb.connect()
            try:

                def _raise_err(
                    con: duckdb.DuckDBPyConnection,
                    name: str,
                    func: object,
                    *args: object,
                    _err: Exception = err,
                    **kwargs: object,
                ):
                    raise _err

                proxy_err = _ProxyDuckDbConnection(con_err, _raise_err)
                with pytest.raises(type(err), match=re.escape(str(err))):
                    rdb.register_udfs(proxy_err)  # type: ignore[arg-type]
                # Must fail on first arrow attempt without falling back to native
                assert proxy_err.calls == [("rmatch_normalize", "arrow")]
            finally:
                con_err.close()


def test_clean_scalar_nested_json_no_double_encoding_and_dos_guards():
    import datetime
    import json
    from decimal import Decimal

    import pytest

    class _NaSentinel:
        def __init__(self, label: str) -> None:
            self._label = label

        def __str__(self) -> str:
            return self._label

    # Scalar preservation across all supported primitive types
    assert rmatch._clean_scalar(None) == ""
    assert rmatch._clean_scalar(True) is True
    assert rmatch._clean_scalar(False) is False
    assert rmatch._clean_scalar(0) == 0
    assert rmatch._clean_scalar(42) == 42
    assert rmatch._clean_scalar(42.0) == 42 and type(rmatch._clean_scalar(42.0)) is int
    assert rmatch._clean_scalar(3.5) == 3.5
    assert rmatch._clean_scalar(float("nan")) == ""
    assert rmatch._clean_scalar(float("inf")) == ""
    assert rmatch._clean_scalar(float("-inf")) == ""
    assert rmatch._clean_scalar(Decimal("42.0")) == 42
    assert rmatch._clean_scalar(Decimal("3.25")) == 3.25
    assert rmatch._clean_scalar(Decimal("NaN")) == ""
    assert rmatch._clean_scalar(Decimal("Infinity")) == ""
    assert rmatch._clean_scalar(Decimal("1e500")) == ""
    assert rmatch._clean_scalar(Decimal("1e1000000")) == ""
    assert rmatch._clean_scalar(Decimal("-1e500")) == ""
    assert rmatch._clean_scalar(Decimal("1" + "0" * 400 + ".5")) == ""
    assert rmatch._clean_scalar("Нұрлан") == "Нұрлан"
    assert rmatch._clean_scalar(b"abc") == "b'abc'"
    assert rmatch._clean_scalar(datetime.date(1990, 5, 14)) == "1990-05-14"
    assert rmatch._clean_scalar(datetime.datetime(1990, 5, 14, 12, 30, 0)) == "1990-05-14 12:30:00"
    assert rmatch._clean_scalar(_NaSentinel("<NA>")) == ""
    assert rmatch._clean_scalar(_NaSentinel("NaT")) == ""
    assert rmatch._clean_scalar([]) == ""
    assert rmatch._clean_scalar(()) == ""
    assert rmatch._clean_scalar({}) == ""
    assert rmatch._clean_scalar([None, "", float("nan")]) == ""

    # Depth-2 nested dict: single JSON encoding with zero backslash doubling
    d2 = {"b": {"a": "x"}}
    s2 = rmatch._clean_scalar(d2)
    assert isinstance(s2, str)
    assert "\\" not in s2
    assert json.loads(s2) == d2

    # Depth-5 mixed nested dicts/lists/tuples round-trip cleanly via json.loads
    d5 = {
        "l1": {
            "l2": [
                {
                    "l4": ("Нұрлан", 1, 2.0, Decimal("3.0"), True, None, float("nan"), {"l5": "leaf"}),
                },
                {"tags": [], "meta": {}},
            ]
        }
    }
    s5 = rmatch._clean_scalar(d5)
    assert isinstance(s5, str)
    assert "\\" not in s5
    assert json.loads(s5) == {
        "l1": {
            "l2": [
                {"l4": ["Нұрлан", 1, 2, 3, True, {"l5": "leaf"}]},
                {"tags": [], "meta": {}},
            ]
        }
    }

    # Depth-25 nested dict stays strictly linear in byte length (< 512 bytes, never O(2^25))
    d25: object = "x"
    for _ in range(25):
        d25 = {"a": d25}
    s25 = rmatch._clean_scalar(d25)
    assert isinstance(s25, str)
    assert len(s25.encode("utf-8")) < 512
    assert "\\" not in s25
    assert json.loads(s25) == d25

    # Exact max depth succeeds
    d_max: object = "ok"
    for _ in range(rmatch._MAX_NESTED_DEPTH):
        d_max = {"k": d_max}
    s_max = rmatch._clean_scalar(d_max)
    assert json.loads(s_max) == d_max

    # Excessive depth (> max_depth and > Python recursion limit) raises ValueError without RecursionError
    d_over: object = "too_deep"
    for _ in range(rmatch._MAX_NESTED_DEPTH + 1):
        d_over = {"k": d_over}
    with pytest.raises(ValueError, match="maximum depth"):
        rmatch._clean_scalar(d_over)

    d_extreme: object = "extreme"
    for _ in range(2000):
        d_extreme = {"k": d_extreme}
    with pytest.raises(ValueError, match="maximum depth"):
        rmatch._clean_scalar(d_extreme)

    # Cyclic references (self-list, self-dict, mutual cycle) raise ValueError without RecursionError
    cyc_list: list[object] = []
    cyc_list.append(cyc_list)
    with pytest.raises(ValueError, match="cyclic"):
        rmatch._clean_scalar(cyc_list)

    cyc_dict: dict[str, object] = {}
    cyc_dict["self"] = cyc_dict
    with pytest.raises(ValueError, match="cyclic"):
        rmatch._clean_scalar(cyc_dict)

    mut_a: dict[str, object] = {}
    mut_b: dict[str, object] = {"a": mut_a}
    mut_a["b"] = mut_b
    with pytest.raises(ValueError, match="cyclic"):
        rmatch._clean_scalar(mut_a)

    # Non-cyclic shared references (small DAG) are allowed and serialize cleanly
    shared_leaf = {"name": "Nurlan"}
    assert json.loads(rmatch._clean_scalar([shared_leaf, shared_leaf])) == [shared_leaf, shared_leaf]

    # Exponential shared-reference DAG within max_depth is bounded by node count (no O(2^d) hang)
    dag: object = "v"
    for _ in range(30):
        dag = [dag, dag]
    with pytest.raises(ValueError, match="maximum element count"):
        rmatch._clean_scalar(dag)

    # End-to-end explain() accepts nested dicts cleanly and rejects cyclic/deep records with ValueError
    model = rmatch.Model.person_global()
    expl = rmatch.explain(
        {"first_name": "Nurlan", "surname": "Akhmetov", "meta": {"b": {"a": "x"}}},
        {"first_name": "Nurlan", "surname": "Akhmetov", "meta": {"b": {"a": "x"}}},
        model=model,
    )
    assert expl["decision"] in ("match", "possible_match", "non_match")
    with pytest.raises(ValueError, match="cyclic"):
        rmatch.explain({"first_name": "Nurlan", "meta": cyc_dict}, {"first_name": "Nurlan"}, model=model)

