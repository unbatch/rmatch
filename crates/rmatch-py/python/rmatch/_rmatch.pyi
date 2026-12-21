"""Type stubs for the native PyO3 extension module `rmatch._rmatch`."""

from typing import Any

__version__: str

class _NativeIndex:
    @staticmethod
    def open(path: str, verify_mode: str = "structural") -> _NativeIndex: ...
    @staticmethod
    def open_bytes(data: bytes, verify_mode: str = "structural") -> _NativeIndex: ...
    def warm(self) -> None: ...
    def warm_hybrid(self) -> None: ...
    @property
    def record_count(self) -> int: ...
    @property
    def cluster_count(self) -> int: ...
    def stats_json(self) -> str: ...
    def match_json(
        self,
        query_json: str,
        top_k: int = 10,
        min_probability: float = 0.5,
        group_by_cluster: bool = False,
    ) -> str: ...
    def match_batch_json(
        self,
        queries_json: str,
        top_k: int = 10,
        min_probability: float = 0.5,
        group_by_cluster: bool = False,
    ) -> str: ...
    def top_clusters_json(self, limit: int = 25, min_size: int = 2) -> str: ...
    def explain_ids_json(self, left_key: str, right_key: str) -> str: ...
    def explain_records_json(self, record_a_json: str, record_b_json: str) -> str: ...
    def get_entity_json(self, key_or_id: str) -> str: ...
    def get_cluster_json(self, cluster_id: int) -> str: ...
    def match_arrow_stream(
        self,
        stream_capsule: Any,
        top_k: int = 10,
        min_probability: float = 0.5,
        group_by_cluster: bool = False,
    ) -> Any: ...

def dedupe_arrow_stream(
    stream_capsule: Any,
    model_toml: str | None = None,
    run_em: bool = False,
    memory_budget_mb: int = 512,
    emit_rgraph_path: str | None = None,
    out_index_path: str | None = None,
    dataset: str | None = None,
    force_external_spill: bool = False,
    build_golden: bool = True,
) -> tuple[Any, Any, Any, str]: ...

def link_arrow_streams(
    left_obj: Any,
    right_obj: Any,
    model_toml: str | None = None,
    run_em: bool = False,
    memory_budget_mb: int = 512,
    emit_rgraph_path: str | None = None,
    out_index_path: str | None = None,
    dataset: str | None = None,
    force_external_spill: bool = False,
    build_golden: bool = True,
) -> tuple[Any, Any, Any, str]: ...

def train_arrow_stream(
    stream_capsule: Any,
    model_toml: str | None = None,
    max_iters: int = 25,
    u_sample_pairs: int = 200_000,
    memory_budget_mb: int = 512,
    labeled_pairs_json: str | None = None,
    labeled_weight: float = 1.0,
) -> str: ...

def explain_records_json(
    record_a_json: str,
    record_b_json: str,
    model_toml: str | None = None,
) -> str: ...

def preset_model_json(name: str) -> str: ...
def model_json_to_toml(model_json: str) -> str: ...
def model_toml_to_json(model_toml: str) -> str: ...
def model_diagnostics(model_toml: str) -> list[str]: ...
def normalize_text(mode: str, input: str) -> str: ...
def validate_id(kind: str, input: str) -> bool: ...
def validate_iin_bin_json(input: str) -> str: ...
