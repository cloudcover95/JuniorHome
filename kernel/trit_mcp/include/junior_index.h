/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * Local SQLite3 + macOS kqueue / Linux inotify incremental code & governance index.
 */
#ifndef JUNIOR_INDEX_H
#define JUNIOR_INDEX_H

#include "junior_trit.h"
#include <sqlite3.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char workspace_root[1024];
    char db_path[1024];
    sqlite3 *db;
    int kq_fd;
    int watched_fds[128];
    size_t n_watched;
    int dirty_flag;
    double last_scan_us;
    int ram_valid;
    size_t ram_count;
    size_t ram_cap;
    uint8_t *ram_sigs;
    int32_t *ram_actives;
    int64_t *ram_ids;
    uint32_t *ram_repo_hash;
    float *ram_scores;
} junior_index_t;

typedef struct {
    char repo[128];
    char rel_path[512];
    int start_line;
    int end_line;
    char symbol[160];
    float score;
    int32_t dot;
    int32_t active_trits;
    char snippet[1200];
} junior_search_hit_t;

/* Air-gap & binary filter: returns 1 if path or segment must NEVER be read or indexed. */
int junior_is_airgapped_path(const char *path);

/* Resolve (repo_name, rel_path) securely inside workspace_root; returns 0 if safe, -1 if blocked/outside. */
int junior_resolve_safe_path(
    const char *workspace_root,
    const char *repo_or_dot,
    const char *rel_path,
    char *out_abs,
    size_t out_cap
);

int  junior_index_open(junior_index_t *idx, const char *workspace_root, const char *db_path);
void junior_index_close(junior_index_t *idx);

/* Poll kqueue/inotify non-blockingly and incrementally re-index changed files across workspace repos.
 * Returns number of newly indexed/updated chunks, or <0 on error.
 */
int junior_index_refresh(junior_index_t *idx, const char *only_repo);

/* Execute 1.58-bit I2_S ARM64 NEON semantic search across SQLite-backed ternary signatures.
 * Writes up to max_hits sorted descending by ternary cosine relevance score, returns count written.
 */
size_t junior_index_semantic_search(
    junior_index_t *idx,
    const char *query,
    const char *repo_filter,
    junior_search_hit_t *out_hits,
    size_t max_hits,
    double *out_elapsed_us
);

#ifdef __cplusplus
}
#endif

#endif /* JUNIOR_INDEX_H */
