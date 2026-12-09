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

