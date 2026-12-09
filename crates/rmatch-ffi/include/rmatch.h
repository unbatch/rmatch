#ifndef RMATCH_H
#define RMATCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RMATCH_ABI_VERSION 1u

#define RMATCH_VERIFY_STRUCTURAL 0u
#define RMATCH_VERIFY_FULL 1u
#define RMATCH_VERIFY_HEADER_ONLY 2u

typedef struct RmatchIndexHandle RmatchIndexHandle;

/* ABI version and thread-local error reporting. */
uint32_t rmatch_abi_version(void);
const char *rmatch_last_error(void);
void rmatch_free_string(char *ptr);

/* Open/close zero-copy RMATCH01 index from filesystem path or in-memory buffer. */
RmatchIndexHandle *rmatch_index_open(const char *path, uint32_t verify_mode);
RmatchIndexHandle *rmatch_index_open_bytes(const uint8_t *data, size_t len, uint32_t verify_mode);
void rmatch_index_close(RmatchIndexHandle *handle);

/* Basic metadata accessors. */
uint32_t rmatch_index_record_count(const RmatchIndexHandle *handle);
uint32_t rmatch_index_cluster_count(const RmatchIndexHandle *handle);
char *rmatch_index_stats_json(const RmatchIndexHandle *handle);

/* Page-cache warming helpers (warm all pages or hybrid hot-sections + MADV_RANDOM cold payload). */
void rmatch_index_warm(const RmatchIndexHandle *handle);
void rmatch_index_warm_hybrid(const RmatchIndexHandle *handle);

/* Real-time matching, Waterfall explainability, and entity/cluster inspection (caller frees returned JSON string with rmatch_free_string). */
char *rmatch_index_match_json(const RmatchIndexHandle *handle, const char *query_json, uint32_t top_k, double min_prob);
char *rmatch_index_match_ppm_json(const RmatchIndexHandle *handle, const char *query_json, uint32_t top_k, uint32_t min_prob_ppm);
char *rmatch_index_match_grouped_json(const RmatchIndexHandle *handle, const char *query_json, uint32_t top_k, double min_prob, uint32_t group_by_cluster);
char *rmatch_index_match_grouped_bits_json(const RmatchIndexHandle *handle, const char *query_json, uint32_t top_k, uint64_t min_prob_bits, uint32_t group_by_cluster);
char *rmatch_index_match_batch_json(const RmatchIndexHandle *handle, const char *queries_json, uint32_t top_k, double min_prob, uint32_t group_by_cluster);
char *rmatch_index_match_batch_bits_json(const RmatchIndexHandle *handle, const char *queries_json, uint32_t top_k, uint64_t min_prob_bits, uint32_t group_by_cluster);
char *rmatch_index_top_clusters_json(const RmatchIndexHandle *handle, uint32_t limit, uint32_t min_size);
char *rmatch_index_explain_ids_json(const RmatchIndexHandle *handle, const char *left_key, const char *right_key);
char *rmatch_index_explain_records_json(const RmatchIndexHandle *handle, const char *record_a_json, const char *record_b_json);
char *rmatch_index_get_entity_json(const RmatchIndexHandle *handle, const char *key_or_id);
char *rmatch_index_get_cluster_json(const RmatchIndexHandle *handle, uint32_t cluster_id);

/* Standalone KZ/RU/Lat normalizer and Kazakhstan IIN/BIN validator. */
char *rmatch_normalize_text(const char *mode, const char *input);
char *rmatch_validate_iin_bin(const char *input);

#ifdef __cplusplus
}
#endif

#endif /* RMATCH_H */
