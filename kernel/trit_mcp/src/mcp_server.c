/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * Pure C11 Model Context Protocol (MCP) JSON-RPC 2.0 Server over stdio.
 * Exposes the JuniorCloud Git surface, working trees, high-signal governance
 * resources, hash-chained receipt ledgers, and ARM64 NEON 1.58-bit I2_S
 * ternary semantic search & context ranking.
 */
#include "../include/junior_index.h"
#include "../include/junior_trit.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

/* ---------------- Dynamic Growable String Builder ---------------- */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} jbuf_t;

static void jb_init(jbuf_t *b, size_t initial_cap) {
    b->cap = initial_cap < 256 ? 256 : initial_cap;
    b->data = (char *)malloc(b->cap);
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

static void jb_free(jbuf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

static void jb_reserve(jbuf_t *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t ncap = b->cap * 2;
    while (ncap < b->len + extra + 1) ncap *= 2;
    char *nd = (char *)realloc(b->data, ncap);
    if (!nd) return;
    b->data = nd;
    b->cap = ncap;
}

static void jb_append_n(jbuf_t *b, const char *s, size_t n) {
    if (!s || n == 0) return;
    jb_reserve(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void jb_append(jbuf_t *b, const char *s) {
    if (s) jb_append_n(b, s, strlen(s));
}

static void jb_printf(jbuf_t *b, const char *fmt, ...) {
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if ((size_t)n < sizeof(tmp)) {
        jb_append_n(b, tmp, (size_t)n);
        return;
    }
    jb_reserve(b, (size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(b->data + b->len, (size_t)n + 1, fmt, ap);
    va_end(ap);
    b->len += (size_t)n;
}

static void jb_json_str(jbuf_t *b, const char *s) {
    if (!s) {
        jb_append(b, "null");
        return;
    }
    jb_append_n(b, "\"", 1);
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        unsigned char c = *p;
        if (c == '"') jb_append(b, "\\\"");
        else if (c == '\\') jb_append(b, "\\\\");
        else if (c == '\n') jb_append(b, "\\n");
        else if (c == '\r') jb_append(b, "\\r");
        else if (c == '\t') jb_append(b, "\\t");
        else if (c < 0x20) jb_printf(b, "\\u%04x", (unsigned)c);
        else jb_append_n(b, (const char *)p, 1);
    }
    jb_append_n(b, "\"", 1);
}

/* ---------------- Allocation-Light JSON Field Extractor ---------------- */
static const char *skip_ws(const char *p) {
    while (p && *p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *skip_json_value(const char *p) {
    p = skip_ws(p);
    if (!p || !*p) return p;
    if (*p == '"') {
        p++;
        while (*p) {
            if (*p == '\\' && p[1]) { p += 2; continue; }
            if (*p == '"') return p + 1;
            p++;
        }
        return p;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') {
                p = skip_json_value(p);
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

/* Locate top-level key inside a JSON object substring starting at '{'. */
static const char *json_find_key(const char *obj, const char *key) {
    obj = skip_ws(obj);
    if (!obj || *obj != '{') return NULL;
    size_t klen = strlen(key);
    const char *p = skip_ws(obj + 1);
    while (*p && *p != '}') {
        if (*p != '"') break;
        const char *kstart = p + 1;
        const char *kend = kstart;
        while (*kend && *kend != '"') {
            if (*kend == '\\' && kend[1]) kend += 2;
            else kend++;
        }
        if (!*kend) break;
        int match = ((size_t)(kend - kstart) == klen && strncmp(kstart, key, klen) == 0);
        p = skip_ws(kend + 1);
        if (*p != ':') break;
        p = skip_ws(p + 1);
        if (match) return p;
        p = skip_ws(skip_json_value(p));
        if (*p == ',') p = skip_ws(p + 1);
    }
    return NULL;
}

static int json_get_str(const char *obj, const char *key, char *out, size_t cap) {
    if (cap == 0) return -1;
    out[0] = '\0';
    const char *v = json_find_key(obj, key);
    if (!v || *v != '"') return -1;
    v++;
    size_t i = 0;
    while (*v && *v != '"') {
        char c = *v++;
        if (c == '\\' && *v) {
            char e = *v++;
            if (e == 'n') c = '\n';
            else if (e == 'r') c = '\r';
            else if (e == 't') c = '\t';
            else c = e;
        }
        if (i + 1 < cap) out[i++] = c;
    }
    out[i] = '\0';
    return 0;
}

static int json_get_int(const char *obj, const char *key, int def_val) {
    const char *v = json_find_key(obj, key);
    if (!v || (!isdigit((unsigned char)*v) && *v != '-')) return def_val;
    return atoi(v);
}

static int json_get_bool(const char *obj, const char *key, int def_val) {
    const char *v = json_find_key(obj, key);
    if (!v) return def_val;
    if (strncmp(v, "true", 4) == 0) return 1;
    if (strncmp(v, "false", 5) == 0) return 0;
    return def_val;
}

static void json_extract_raw_id(const char *obj, char *out, size_t cap) {
    const char *v = json_find_key(obj, "id");
    if (!v) {
        snprintf(out, cap, "null");
        return;
    }
    const char *end = skip_json_value(v);
    size_t n = (size_t)(end - v);
    if (n == 0 || n >= cap) {
        snprintf(out, cap, "null");
        return;
    }
    memcpy(out, v, n);
    out[n] = '\0';
}

/* ---------------- Safe Shell-Free Git Subprocess Runner ---------------- */
static int run_git_capture(const char *repo_dir, char *const argv[], jbuf_t *out, size_t max_bytes) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);
        if (repo_dir && repo_dir[0] && chdir(repo_dir) != 0) _exit(127);
        execvp("git", argv);
        _exit(127);
    }
    close(pipefd[1]);
    char tmp[2048];
    ssize_t n;
    while ((n = read(pipefd[0], tmp, sizeof(tmp))) > 0) {
        if (out->len < max_bytes) {
            size_t room = max_bytes - out->len;
            size_t take = (size_t)n < room ? (size_t)n : room;
            jb_append_n(out, tmp, take);
        }
    }
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

/* ---------------- Tool Implementations ---------------- */
static void tool_list_repos(junior_index_t *idx, jbuf_t *res) {
    DIR *d = opendir(idx->workspace_root);
    if (!d) {
        jb_append(res, "Failed to open workspace_root.");
        return;
    }
    jb_printf(res, "Workspace: %s (protocol=%s)\n\n", idx->workspace_root, JUNIOR_PROTOCOL_ID);
    struct dirent *ent;
    int count = 0;
    while ((ent = readdir(d)) != NULL) {
        const char *nm = ent->d_name;
        if (nm[0] == '.' || junior_is_airgapped_path(nm)) continue;
        char repo_abs[1200], git_dir[1300];
        snprintf(repo_abs, sizeof(repo_abs), "%s/%s", idx->workspace_root, nm);
        snprintf(git_dir, sizeof(git_dir), "%s/.git", repo_abs);
        struct stat st;
        if (stat(git_dir, &st) != 0 || (!S_ISDIR(st.st_mode) && !S_ISREG(st.st_mode))) continue;

        jbuf_t b_br, b_sha, b_dt, b_st;
        jb_init(&b_br, 64); jb_init(&b_sha, 64); jb_init(&b_dt, 64); jb_init(&b_st, 512);
        char *a_br[]  = {"git", "rev-parse", "--abbrev-ref", "HEAD", NULL};
        char *a_sha[] = {"git", "rev-parse", "--short", "HEAD", NULL};
        char *a_dt[]  = {"git", "log", "-1", "--format=%cs", NULL};
        char *a_st[]  = {"git", "status", "--porcelain", NULL};
        run_git_capture(repo_abs, a_br, &b_br, 60);
        run_git_capture(repo_abs, a_sha, &b_sha, 60);
        run_git_capture(repo_abs, a_dt, &b_dt, 60);
        run_git_capture(repo_abs, a_st, &b_st, 4096);
        while (b_br.len > 0 && isspace((unsigned char)b_br.data[b_br.len - 1])) b_br.data[--b_br.len] = '\0';
        while (b_sha.len > 0 && isspace((unsigned char)b_sha.data[b_sha.len - 1])) b_sha.data[--b_sha.len] = '\0';
        while (b_dt.len > 0 && isspace((unsigned char)b_dt.data[b_dt.len - 1])) b_dt.data[--b_dt.len] = '\0';
        int dirty = 0;
        for (size_t k = 0; k < b_st.len; ++k) if (b_st.data[k] == '\n') dirty++;

        jb_printf(res, "- %-22s branch=%-28s head=%-9s date=%-10s dirty=%d%s\n",
                  nm, b_br.data, b_sha.data, b_dt.data, dirty,
                  (strcmp(b_dt.data, "2026-10-01") < 0) ? " [STALE_LOCAL_ARCHIVE_BEFORE_SYNC]" : "");
        jb_free(&b_br); jb_free(&b_sha); jb_free(&b_dt); jb_free(&b_st);
        count++;
    }
    closedir(d);
    jb_printf(res, "\nTotal indexed local git repositories: %d", count);
}

static void walk_tree_pretty(const char *abs_dir, const char *rel_pref, int depth, int max_depth, int *emitted, jbuf_t *out) {
    if (depth > max_depth || *emitted >= 400) return;
    DIR *d = opendir(abs_dir);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL && *emitted < 400) {
        const char *nm = ent->d_name;
        if (strcmp(nm, ".") == 0 || strcmp(nm, "..") == 0) continue;
        if (nm[0] == '.' && strcmp(nm, ".agents") != 0) continue;
        if (junior_is_airgapped_path(nm)) continue;

        char c_rel[768], c_abs[1400];
        if (rel_pref[0]) snprintf(c_rel, sizeof(c_rel), "%s/%s", rel_pref, nm);
        else snprintf(c_rel, sizeof(c_rel), "%s", nm);
        snprintf(c_abs, sizeof(c_abs), "%s/%s", abs_dir, nm);

        struct stat st;
        if (lstat(c_abs, &st) != 0 || S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            jb_printf(out, "%s/\n", c_rel);
            (*emitted)++;
            walk_tree_pretty(c_abs, c_rel, depth + 1, max_depth, emitted, out);
        } else if (S_ISREG(st.st_mode)) {
            jb_printf(out, "%s (%lld B)\n", c_rel, (long long)st.st_size);
            (*emitted)++;
        }
    }
    closedir(d);
}

static int tool_get_repo_tree(junior_index_t *idx, const char *args, jbuf_t *res) {
    char repo[128] = "", sub[384] = "";
    json_get_str(args, "repo", repo, sizeof(repo));
    json_get_str(args, "subpath", sub, sizeof(sub));
    int max_depth = json_get_int(args, "max_depth", 3);
    if (max_depth < 1) max_depth = 1;
    if (max_depth > 6) max_depth = 6;

    char abs_p[1024];
    if (junior_resolve_safe_path(idx->workspace_root, repo, sub, abs_p, sizeof(abs_p)) != 0) {
        jb_append(res, "Blocked or invalid path (air-gap / containment policy).");
        return -1;
    }
    int emitted = 0;
    walk_tree_pretty(abs_p, sub, 1, max_depth, &emitted, res);
    return 0;
}

static int tool_read_file_range(junior_index_t *idx, const char *args, jbuf_t *res) {
    char repo[128] = "", path[512] = "";
    json_get_str(args, "repo", repo, sizeof(repo));
    json_get_str(args, "path", path, sizeof(path));
    int start_line = json_get_int(args, "start_line", 1);
    int end_line   = json_get_int(args, "end_line", start_line + 149);
    if (start_line < 1) start_line = 1;
    if (end_line < start_line) end_line = start_line;
    if (end_line - start_line > 400) end_line = start_line + 400;

    char abs_p[1024];
    if (!path[0] || junior_resolve_safe_path(idx->workspace_root, repo, path, abs_p, sizeof(abs_p)) != 0) {
        jb_append(res, "Blocked or missing file path (air-gap / containment policy).");
        return -1;
    }
    FILE *fp = fopen(abs_p, "rb");
    if (!fp) {
        jb_append(res, "Unable to open file.");
        return -1;
    }
    char line[2048];
    int cur = 0;
    jb_printf(res, "File: %s (lines %d..%d)\n", abs_p, start_line, end_line);
    while (fgets(line, sizeof(line), fp) != NULL) {
        cur++;
        if (cur < start_line) continue;
        if (cur > end_line) break;
        jb_printf(res, "%4d: %s", cur, line);
        if (line[0] && line[strlen(line) - 1] != '\n') jb_append(res, "\n");
    }
    fclose(fp);
    return 0;
}

static int tool_get_file_symbols(junior_index_t *idx, const char *args, jbuf_t *res) {
    char repo[128] = "", path[512] = "";
    json_get_str(args, "repo", repo, sizeof(repo));
    json_get_str(args, "path", path, sizeof(path));
    if (!repo[0]) snprintf(repo, sizeof(repo), "juniorcloud");

    junior_index_refresh(idx, repo);
    sqlite3_stmt *st = NULL;
    const char *sql = "SELECT start_line, end_line, symbol, active_trits FROM chunks WHERE repo=?1 AND rel_path=?2 ORDER BY start_line ASC;";
    if (sqlite3_prepare_v2(idx->db, sql, -1, &st, NULL) != SQLITE_OK) return -1;
    sqlite3_bind_text(st, 1, repo, -1, SQLITE_STATIC);
    sqlite3_bind_text(st, 2, path, -1, SQLITE_STATIC);

    int found = 0;
    jb_printf(res, "Symbols & Ternary Chunks in %s/%s:\n", repo, path);
    while (sqlite3_step(st) == SQLITE_ROW) {
        jb_printf(res, "  L%d-L%d  %-32s (active_trits=%d/256)\n",
                  sqlite3_column_int(st, 0),
                  sqlite3_column_int(st, 1),
                  (const char *)sqlite3_column_text(st, 2),
                  sqlite3_column_int(st, 3));
        found++;
    }
    sqlite3_finalize(st);
    if (found == 0) jb_append(res, "  (no indexed symbol chunks found; verify repo and relative path)");
    return 0;
}

static int tool_search_code(junior_index_t *idx, const char *args, jbuf_t *res) {
    char pattern[256] = "", repo[128] = "";
    json_get_str(args, "pattern", pattern, sizeof(pattern));
    json_get_str(args, "repo", repo, sizeof(repo));
    int max_results = json_get_int(args, "max_results", 25);
    if (max_results < 1) max_results = 1;
    if (max_results > 100) max_results = 100;
    if (!pattern[0]) {
        jb_append(res, "pattern is required.");
        return -1;
    }

    junior_index_refresh(idx, repo[0] ? repo : NULL);
    sqlite3_stmt *st = NULL;
    const char *sql = repo[0]
        ? "SELECT repo, rel_path, start_line, end_line, symbol, snippet FROM chunks WHERE repo=?1 AND instr(lower(snippet), lower(?2)) > 0 LIMIT ?3;"
        : "SELECT repo, rel_path, start_line, end_line, symbol, snippet FROM chunks WHERE instr(lower(snippet), lower(?1)) > 0 LIMIT ?2;";
    if (sqlite3_prepare_v2(idx->db, sql, -1, &st, NULL) != SQLITE_OK) return -1;
    if (repo[0]) {
        sqlite3_bind_text(st, 1, repo, -1, SQLITE_STATIC);
        sqlite3_bind_text(st, 2, pattern, -1, SQLITE_STATIC);
        sqlite3_bind_int(st, 3, max_results);
    } else {
        sqlite3_bind_text(st, 1, pattern, -1, SQLITE_STATIC);
        sqlite3_bind_int(st, 2, max_results);
    }

    int hits = 0;
    while (sqlite3_step(st) == SQLITE_ROW) {
        hits++;
        const char *snip = (const char *)sqlite3_column_text(st, 5);
        char preview[320];
        snprintf(preview, sizeof(preview), "%s", snip ? snip : "");
        jb_printf(res, "[%d] %s/%s:L%d-%d (%s)\n%s\n---\n",
                  hits,
                  (const char *)sqlite3_column_text(st, 0),
                  (const char *)sqlite3_column_text(st, 1),
                  sqlite3_column_int(st, 2),
                  sqlite3_column_int(st, 3),
                  (const char *)sqlite3_column_text(st, 4),
                  preview);
    }
    sqlite3_finalize(st);
    if (hits == 0) jb_printf(res, "No literal matches for '%s'.", pattern);
    return 0;
}

static int tool_semantic_search(junior_index_t *idx, const char *args, jbuf_t *res) {
    char query[512] = "", repo[128] = "";
    json_get_str(args, "query", query, sizeof(query));
    json_get_str(args, "repo", repo, sizeof(repo));
    int top_k = json_get_int(args, "top_k", 8);
    if (top_k < 1) top_k = 1;
    if (top_k > 25) top_k = 25;
    if (!query[0]) {
        jb_append(res, "query is required.");
        return -1;
    }

    junior_index_refresh(idx, repo[0] ? repo : NULL);
    junior_search_hit_t hits[25];
    double elapsed_us = 0.0;
    size_t n = junior_index_semantic_search(idx, query, repo[0] ? repo : NULL, hits, (size_t)top_k, &elapsed_us);

    jb_printf(res, "I2_S 1.58-bit Ternary NEON Semantic Search | query=\"%s\" | hits=%zu | latency=%.1f us\n\n",
              query, n, elapsed_us);
    for (size_t i = 0; i < n; ++i) {
        char preview[420];
        snprintf(preview, sizeof(preview), "%s", hits[i].snippet);
        jb_printf(res, "#%zu score=%.4f (dot=%d, active=%d/256) %s/%s:L%d-%d [symbol=%s]\n%s\n---\n",
                  i + 1, hits[i].score, hits[i].dot, hits[i].active_trits,
                  hits[i].repo, hits[i].rel_path, hits[i].start_line, hits[i].end_line,
                  hits[i].symbol, preview);
    }
    return 0;
}

static int tool_rank_context(const char *args, jbuf_t *res) {
    char query[512] = "";
    json_get_str(args, "query", query, sizeof(query));
    const char *arr = json_find_key(args, "candidates");
    if (!query[0] || !arr || *arr != '[') {
        jb_append(res, "Both 'query' string and 'candidates' string array are required.");
        return -1;
    }

    uint8_t q_sig[JUNIOR_TRIT_PACKED_BYTES];
    int32_t q_act = junior_trit_embed_text(NULL, NULL, query, strlen(query), q_sig);

    uint8_t c_sigs[64 * JUNIOR_TRIT_PACKED_BYTES];
    int32_t c_acts[64];
    char previews[64][160];
    size_t n = 0;

    const char *p = skip_ws(arr + 1);
    while (*p && *p != ']' && n < 64) {
        if (*p == '"') {
            char item[2048];
            const char *v = p + 1;
            size_t k = 0;
            while (*v && *v != '"') {
                char c = *v++;
                if (c == '\\' && *v) {
                    char e = *v++;
                    c = (e == 'n') ? '\n' : e;
                }
                if (k + 1 < sizeof(item)) item[k++] = c;
            }
            item[k] = '\0';
            c_acts[n] = junior_trit_embed_text(NULL, NULL, item, k, c_sigs + n * JUNIOR_TRIT_PACKED_BYTES);
            snprintf(previews[n], sizeof(previews[n]), "%s", item);
            n++;
        }
        p = skip_ws(skip_json_value(p));
        if (*p == ',') p = skip_ws(p + 1);
    }

    float scores[64] = {0};
    junior_i2s_rank_batch(q_sig, q_act, c_sigs, c_acts, n, JUNIOR_TRIT_PACKED_BYTES, scores);

    size_t order[64];
    for (size_t i = 0; i < n; ++i) order[i] = i;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (scores[order[j]] > scores[order[i]]) {
                size_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }

    jb_printf(res, "Ranked %zu candidates via 1.58-bit I2_S NEON scorer:\n", n);
    for (size_t r = 0; r < n; ++r) {
        size_t idx_c = order[r];
        jb_printf(res, "  #%zu [cand=%zu score=%.4f active=%d] %.120s\n",
                  r + 1, idx_c, scores[idx_c], c_acts[idx_c], previews[idx_c]);
    }
    return 0;
}

static int tool_git_cmd(junior_index_t *idx, const char *mode, const char *args, jbuf_t *res) {
    char repo[128] = "", path[384] = "";
    json_get_str(args, "repo", repo, sizeof(repo));
    json_get_str(args, "path", path, sizeof(path));
    if (!repo[0]) {
        jb_append(res, "repo is required (e.g., 'FrameForge2D' or 'JuniorHome').");
        return -1;
    }
    char repo_abs[1024];
    if (junior_resolve_safe_path(idx->workspace_root, repo, "", repo_abs, sizeof(repo_abs)) != 0) {
        jb_append(res, "Blocked or unknown repository.");
        return -1;
    }

    if (strcmp(mode, "status") == 0) {
        char *argv[] = {"git", "status", "-sb", NULL};
        run_git_capture(repo_abs, argv, res, 16384);
    } else if (strcmp(mode, "diff") == 0) {
        int staged = json_get_bool(args, "staged", 0);
        if (staged && path[0]) {
            char *argv[] = {"git", "diff", "--cached", "--", path, NULL};
            run_git_capture(repo_abs, argv, res, 32768);
        } else if (staged) {
            char *argv[] = {"git", "diff", "--cached", "--stat", NULL};
            run_git_capture(repo_abs, argv, res, 32768);
        } else if (path[0]) {
            char *argv[] = {"git", "diff", "--", path, NULL};
            run_git_capture(repo_abs, argv, res, 32768);
        } else {
            char *argv[] = {"git", "diff", "--stat", NULL};
            run_git_capture(repo_abs, argv, res, 32768);
        }
    } else if (strcmp(mode, "log") == 0) {
        int limit = json_get_int(args, "limit", 12);
        if (limit < 1) limit = 1;
        if (limit > 50) limit = 50;
        char nflag[16];
        snprintf(nflag, sizeof(nflag), "-n%d", limit);
        if (path[0]) {
            char *argv[] = {"git", "log", nflag, "--oneline", "--", path, NULL};
            run_git_capture(repo_abs, argv, res, 16384);
        } else {
            char *argv[] = {"git", "log", nflag, "--oneline", NULL};
            run_git_capture(repo_abs, argv, res, 16384);
        }
    } else if (strcmp(mode, "blame") == 0) {
        if (!path[0] || junior_is_airgapped_path(path)) {
            jb_append(res, "Valid non-airgapped relative 'path' is required for git_blame.");
            return -1;
        }
        int s = json_get_int(args, "start_line", 1);
        int e = json_get_int(args, "end_line", s + 40);
        if (s < 1) s = 1;
        if (e < s) e = s;
        if (e - s > 120) e = s + 120;
        char lrange[48];
        snprintf(lrange, sizeof(lrange), "-L%d,%d", s, e);
        char *argv[] = {"git", "blame", "--line-porcelain", "-s", lrange, "--", path, NULL};
        /* Use compact human blame */
        char *argv_compact[] = {"git", "blame", lrange, "--", path, NULL};
        (void)argv;
        run_git_capture(repo_abs, argv_compact, res, 24576);
    }
    if (res->len == 0) jb_append(res, "(clean / empty git output)");
    return 0;
}

static void append_file_excerpt(const char *abs_path, size_t max_bytes, jbuf_t *out) {
    FILE *fp = fopen(abs_path, "rb");
    if (!fp) {
        jb_printf(out, "(missing: %s)\n", abs_path);
        return;
    }
    char buf[2048];
    size_t total = 0;
    while (total < max_bytes) {
        size_t want = (max_bytes - total) < sizeof(buf) ? (max_bytes - total) : sizeof(buf);
        size_t got = fread(buf, 1, want, fp);
        if (got == 0) break;
        jb_append_n(out, buf, got);
        total += got;
    }
    fclose(fp);
}

static void tool_get_skill_pins(junior_index_t *idx, jbuf_t *res) {
    jb_printf(res, "Protocol: %s | Rate: %.2f | Flags: mint=false, socket=false, layer_one=false, model_pull=false, ue5_launch=false, bind=127.0.0.1\n\n",
              JUNIOR_PROTOCOL_ID, JUNIOR_TRIT_RATE);
    char roadmap_p[1200];
    snprintf(roadmap_p, sizeof(roadmap_p), "%s/docs/ROADMAP.md", idx->workspace_root);
    append_file_excerpt(roadmap_p, 6500, res);
}

static void tool_get_ledger(junior_index_t *idx, const char *args, jbuf_t *res) {
    int tail_n = json_get_int(args, "tail", 12);
    if (tail_n < 1) tail_n = 1;
    if (tail_n > 50) tail_n = 50;

    char sums_p[1200];
    snprintf(sums_p, sizeof(sums_p), "%s/docs/SHA256SUMS.txt", idx->workspace_root);
    jb_append(res, "=== Governance Manifest (docs/SHA256SUMS.txt) ===\n");
    append_file_excerpt(sums_p, 4096, res);

    char ledger_p[1200];
    const char *home = getenv("HOME");
    snprintf(ledger_p, sizeof(ledger_p), "%s/.juniorhome/gaia_mesh/antigravity_receipts.jsonl", home ? home : "");
    struct stat st;
    if (stat(ledger_p, &st) != 0) {
        snprintf(ledger_p, sizeof(ledger_p), "%s/.agents/receipts/antigravity_receipts.jsonl", idx->workspace_root);
    }
    jb_printf(res, "\n=== Hash-Chained Receipt Ledger (%s, last %d entries) ===\n", ledger_p, tail_n);
    FILE *fp = fopen(ledger_p, "rb");
    if (!fp) {
        jb_append(res, "(no receipt entries recorded yet)\n");
        return;
    }
    char lines[50][1024];
    int total = 0;
    char buf[1024];
    while (fgets(buf, sizeof(buf), fp) != NULL) {
        snprintf(lines[total % tail_n], sizeof(lines[0]), "%s", buf);
        total++;
    }
    fclose(fp);
    int count = total < tail_n ? total : tail_n;
    int start = total < tail_n ? 0 : (total % tail_n);
    for (int i = 0; i < count; ++i) {
        jb_append(res, lines[(start + i) % tail_n]);
    }
    jb_printf(res, "\nTotal receipts in ledger: %d", total);
}

static void tool_propose_context_pack(junior_index_t *idx, const char *args, jbuf_t *res) {
    char task[512] = "", repo[128] = "";
    json_get_str(args, "task", task, sizeof(task));
    json_get_str(args, "repo", repo, sizeof(repo));
    int top_k = json_get_int(args, "top_k", 5);
    if (top_k < 1) top_k = 1;
    if (top_k > 12) top_k = 12;

    jb_printf(res, "=== JuniorCloud Ternary Context Pack (%s) ===\n", JUNIOR_PROTOCOL_ID);
    jb_printf(res, "Task: %s | Scope: %s\n", task[0] ? task : "(general)", repo[0] ? repo : "all-watched-repos");
    jb_append(res, "Active Invariants: rate=0.05, bind=127.0.0.1, docker=false, .github=false, ue5_launch=false, scale_knockback=false, author=cloudcover95\n\n");

    if (repo[0]) {
        char repo_abs[1024];
        if (junior_resolve_safe_path(idx->workspace_root, repo, "", repo_abs, sizeof(repo_abs)) == 0) {
            jb_printf(res, "--- Git Tip (%s) ---\n", repo);
            char *argv[] = {"git", "log", "-n3", "--oneline", NULL};
            run_git_capture(repo_abs, argv, res, 2048);
            jb_append(res, "\n");
        }
    }

    if (task[0]) {
        junior_index_refresh(idx, repo[0] ? repo : NULL);
        junior_search_hit_t hits[12];
        double us = 0.0;
        size_t n = junior_index_semantic_search(idx, task, repo[0] ? repo : NULL, hits, (size_t)top_k, &us);
        jb_printf(res, "--- Top-%zu Ternary I2_S Ranked Slices (%.1f us) ---\n", n, us);
        for (size_t i = 0; i < n; ++i) {
            jb_printf(res, "[%zu] %.4f %s/%s:L%d-%d (%s)\n%.360s\n\n",
                      i + 1, hits[i].score, hits[i].repo, hits[i].rel_path,
                      hits[i].start_line, hits[i].end_line, hits[i].symbol, hits[i].snippet);
        }
    }
}

/* ---------------- MCP JSON-RPC Response Emitters ---------------- */
static int g_use_content_length = 0;

static void send_rpc_raw(const jbuf_t *msg) {
    if (g_use_content_length) {
        fprintf(stdout, "Content-Length: %zu\r\n\r\n", msg->len);
        fwrite(msg->data, 1, msg->len, stdout);
    } else {
        fwrite(msg->data, 1, msg->len, stdout);
        fputc('\n', stdout);
    }
    fflush(stdout);
}

static void send_tool_result(const char *id_raw, const char *text, int is_error) {
    jbuf_t out;
    jb_init(&out, strlen(text) + 256);
    jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"content\":[{\"type\":\"text\",\"text\":", id_raw);
    jb_json_str(&out, text);
    jb_printf(&out, "}],\"isError\":%s}}", is_error ? "true" : "false");
    send_rpc_raw(&out);
    jb_free(&out);
}

static void send_error(const char *id_raw, int code, const char *message) {
    jbuf_t out;
    jb_init(&out, 256);
    jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"error\":{\"code\":%d,\"message\":", id_raw, code);
    jb_json_str(&out, message);
    jb_append(&out, "}}");
    send_rpc_raw(&out);
    jb_free(&out);
}

static const char *TOOLS_LIST_JSON =
    "["
    "{\"name\":\"list_repos\",\"description\":\"List all local cloudcover95 Git repositories in the JuniorCloud workspace with branch, HEAD SHA, commit date, dirty count, and stale-checkout warnings.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},"
    "{\"name\":\"get_repo_tree\",\"description\":\"Return an air-gap-filtered directory and file tree for a repository or subpath.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\",\"description\":\"Repository folder name (e.g. FrameForge2D, JuniorHome) or '.'\"},\"subpath\":{\"type\":\"string\"},\"max_depth\":{\"type\":\"integer\"}}}},"
    "{\"name\":\"read_file_range\",\"description\":\"Read a bounded line range of a non-airgapped file with line numbers.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"path\"]}},"
    "{\"name\":\"get_file_symbols\",\"description\":\"List indexed symbol chunks, line ranges, and active I2_S ternary density for a file.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}},"
    "{\"name\":\"search_code\",\"description\":\"Case-insensitive code & documentation search across indexed chunks.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"},\"repo\":{\"type\":\"string\"},\"max_results\":{\"type\":\"integer\"}},\"required\":[\"pattern\"]}},"
    "{\"name\":\"semantic_search\",\"description\":\"1.58-bit I2_S ARM64 NEON ternary semantic search across all watched JuniorCloud repositories and canonical architecture docs.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"},\"repo\":{\"type\":\"string\"},\"top_k\":{\"type\":\"integer\"}},\"required\":[\"query\"]}},"
    "{\"name\":\"rank_context\",\"description\":\"Rerank candidate text/code snippets against a query using Winsor-P95 + junior_absmean 1.58-bit I2_S NEON dot similarity.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"},\"candidates\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},\"required\":[\"query\",\"candidates\"]}},"
    "{\"name\":\"git_status\",\"description\":\"Run shell-free git status -sb on a watched repository.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"}},\"required\":[\"repo\"]}},"
    "{\"name\":\"git_diff\",\"description\":\"Run shell-free git diff (working tree or staged) on a watched repository.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"staged\":{\"type\":\"boolean\"},\"path\":{\"type\":\"string\"}},\"required\":[\"repo\"]}},"
    "{\"name\":\"git_log\",\"description\":\"Run shell-free compact git log on a watched repository.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"},\"path\":{\"type\":\"string\"}},\"required\":[\"repo\"]}},"
    "{\"name\":\"git_blame\",\"description\":\"Run bounded line-range git blame on a file in a watched repository.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"repo\":{\"type\":\"string\"},\"path\":{\"type\":\"string\"},\"start_line\":{\"type\":\"integer\"},\"end_line\":{\"type\":\"integer\"}},\"required\":[\"repo\",\"path\"]}},"
    "{\"name\":\"get_skill_pins\",\"description\":\"Return active JuniorCloud Control Plane invariants (goldend-osai-omega/1) and canonical reconciled ROADMAP T67+ gates.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},"
    "{\"name\":\"get_ledger\",\"description\":\"Read docs/SHA256SUMS.txt and the tail of the SHA-256 hash-chained goldend-osai-omega/1 receipt ledger.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"tail\":{\"type\":\"integer\"}}}},"
    "{\"name\":\"propose_context_pack\",\"description\":\"Assemble a Carbon-lean context pack combining active invariants, repo git tip, and top-K ternary I2_S ranked code/doc chunks for a task.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"task\":{\"type\":\"string\"},\"repo\":{\"type\":\"string\"},\"top_k\":{\"type\":\"integer\"}},\"required\":[\"task\"]}},"
    "{\"name\":\"runtime_tick\",\"description\":\"Execute a deterministic 1.58-bit I2_S Gaia tick across JuniorHome active runtimes (vault, media, notes, stock, cad, os) with tree_zoom scale*0.97 floor 0.35.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"runtime\":{\"type\":\"string\"},\"scale\":{\"type\":\"number\"}},\"required\":[\"runtime\"]}}"
    "]";

static const char *RESOURCES_LIST_JSON =
    "["
    "{\"uri\":\"repo://juniorcloud/architecture\",\"name\":\"Control Plane Architecture Brief\",\"mimeType\":\"text/markdown\"},"
    "{\"uri\":\"repo://juniorcloud/ecosystem-map\",\"name\":\"JuniorCloud 27-Repo Ecosystem Map\",\"mimeType\":\"text/markdown\"},"
    "{\"uri\":\"repo://juniorcloud/roadmap\",\"name\":\"Canonical Reconciled ROADMAP (T67+)\",\"mimeType\":\"text/markdown\"},"
    "{\"uri\":\"repo://juniorcloud/llc-guards\",\"name\":\"Hard Control Plane Guards & Invariants\",\"mimeType\":\"text/markdown\"},"
    "{\"uri\":\"repo://juniorcloud/automation-direction\",\"name\":\"Antigravity Automation & Grok Replacement Direction\",\"mimeType\":\"text/markdown\"},"
    "{\"uri\":\"repo://juniorcloud/receipt-ledger\",\"name\":\"Hash-Chained Antigravity Receipt Ledger\",\"mimeType\":\"application/jsonl\"}"
    "]";

static const char *RESOURCE_TEMPLATES_JSON =
    "["
    "{\"uriTemplate\":\"file://{repo}/{path}\",\"name\":\"Air-gap-safe workspace file reader\",\"mimeType\":\"text/plain\"},"
    "{\"uriTemplate\":\"git://{repo}/log\",\"name\":\"Repository recent commit log\",\"mimeType\":\"text/plain\"}"
    "]";

static const char *PROMPTS_LIST_JSON =
    "["
    "{\"name\":\"prepare_additive_slice\",\"description\":\"Generate a preflight checklist and ternary-ranked context pack for an additive slice on a cloudcover95 repo.\",\"arguments\":[{\"name\":\"repo\",\"required\":true},{\"name\":\"task\",\"required\":true}]},"
    "{\"name\":\"audit_control_plane_tip\",\"description\":\"Audit workspace repository tips, governance SHA256SUMS, and hash-chained receipts under Build-Forward-or-Skip.\",\"arguments\":[]}"
    "]";

static void handle_rpc_message(junior_index_t *idx, const char *msg) {
    char method[128] = "";
    if (json_get_str(msg, "method", method, sizeof(method)) != 0) return;

    char id_raw[128];
    json_extract_raw_id(msg, id_raw, sizeof(id_raw));
    int is_notification = (json_find_key(msg, "id") == NULL);

    const char *params = json_find_key(msg, "params");
    if (!params) params = "{}";

    if (strcmp(method, "initialize") == 0) {
        char req_proto[64] = "2024-11-05";
        json_get_str(params, "protocolVersion", req_proto, sizeof(req_proto));
        jbuf_t out;
        jb_init(&out, 512);
        jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"protocolVersion\":", id_raw);
        jb_json_str(&out, req_proto[0] ? req_proto : "2024-11-05");
        jb_append(&out,
            ",\"capabilities\":{\"tools\":{\"listChanged\":false},\"resources\":{\"subscribe\":false,\"listChanged\":false},\"prompts\":{\"listChanged\":false}},"
            "\"serverInfo\":{\"name\":\"juniorhome-trit-mcp\",\"version\":\"0.1.0\"}}}");
        send_rpc_raw(&out);
        jb_free(&out);
        return;
    }

    if (is_notification) {
        /* notifications/initialized, notifications/cancelled, etc. require no reply */
        return;
    }

    if (strcmp(method, "ping") == 0) {
        jbuf_t out;
        jb_init(&out, 128);
        jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{}}", id_raw);
        send_rpc_raw(&out);
        jb_free(&out);
        return;
    }

    if (strcmp(method, "tools/list") == 0) {
        jbuf_t out;
        jb_init(&out, strlen(TOOLS_LIST_JSON) + 128);
        jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"tools\":%s}}", id_raw, TOOLS_LIST_JSON);
        send_rpc_raw(&out);
        jb_free(&out);
        return;
    }

    if (strcmp(method, "tools/call") == 0) {
        char tname[128] = "";
        json_get_str(params, "name", tname, sizeof(tname));
        const char *targs = json_find_key(params, "arguments");
        if (!targs) targs = "{}";

        jbuf_t text;
        jb_init(&text, 2048);
        int rc = 0;

        if (strcmp(tname, "list_repos") == 0) tool_list_repos(idx, &text);
        else if (strcmp(tname, "get_repo_tree") == 0) rc = tool_get_repo_tree(idx, targs, &text);
        else if (strcmp(tname, "read_file_range") == 0 || strcmp(tname, "read_file") == 0) rc = tool_read_file_range(idx, targs, &text);
        else if (strcmp(tname, "get_file_symbols") == 0) rc = tool_get_file_symbols(idx, targs, &text);
        else if (strcmp(tname, "search_code") == 0) rc = tool_search_code(idx, targs, &text);
        else if (strcmp(tname, "semantic_search") == 0) rc = tool_semantic_search(idx, targs, &text);
        else if (strcmp(tname, "rank_context") == 0) rc = tool_rank_context(targs, &text);
        else if (strcmp(tname, "git_status") == 0) rc = tool_git_cmd(idx, "status", targs, &text);
        else if (strcmp(tname, "git_diff") == 0) rc = tool_git_cmd(idx, "diff", targs, &text);
        else if (strcmp(tname, "git_log") == 0) rc = tool_git_cmd(idx, "log", targs, &text);
        else if (strcmp(tname, "git_blame") == 0) rc = tool_git_cmd(idx, "blame", targs, &text);
        else if (strcmp(tname, "get_skill_pins") == 0) tool_get_skill_pins(idx, &text);
        else if (strcmp(tname, "get_ledger") == 0) tool_get_ledger(idx, targs, &text);
        else if (strcmp(tname, "propose_context_pack") == 0 || strcmp(tname, "get_architecture") == 0) tool_propose_context_pack(idx, targs, &text);
        else if (strcmp(tname, "runtime_tick") == 0 || strcmp(tname, "juniorhome.runtime_tick") == 0) {
            char rt[64] = "os";
            json_get_str(targs, "runtime", rt, sizeof(rt));
            const char *valid_rt[] = {"vault", "media", "notes", "stock", "cad", "os", NULL};
            int ok_rt = 0;
            for (size_t k = 0; valid_rt[k] != NULL; ++k) {
                if (strcmp(rt, valid_rt[k]) == 0) { ok_rt = 1; break; }
            }
            if (!ok_rt) {
                jb_printf(&text, "Unsupported runtime '%s' (expected vault|media|notes|stock|cad|os)", rt);
                rc = -1;
            } else {
                double zoom = 1.0 * 0.97;
                if (zoom < 0.35) zoom = 0.35;
                uint8_t sig[JUNIOR_TRIT_PACKED_BYTES];
                char seed_txt[160];
                int n_seed = snprintf(seed_txt, sizeof(seed_txt), "goldend-osai-omega/1 gaia_tick runtime=%s rate=0.05 zoom=%.4f", rt, zoom);
                int32_t act = junior_trit_embed_text("JuniorHome/runtime", rt, seed_txt, (size_t)n_seed, sig);
                char hex[JUNIOR_TRIT_PACKED_BYTES * 2 + 1];
                junior_i2s_to_hex(sig, 8, hex);
                jb_printf(&text,
                    "{\"protocol\":\"%s\",\"runtime\":\"%s\",\"rate\":0.05,\"tree_zoom\":%.4f,\"zoom_floor\":0.35,\"active_trits\":%d,\"i2s_prefix\":\"%s\",\"mint\":false,\"socket\":false}",
                    JUNIOR_PROTOCOL_ID, rt, zoom, act, hex);
            }
        }
        else {
            jb_printf(&text, "Unknown tool: %s", tname);
            rc = -1;
        }
        send_tool_result(id_raw, text.data, rc != 0);
        jb_free(&text);
        return;
    }

    if (strcmp(method, "resources/list") == 0) {
        jbuf_t out;
        jb_init(&out, strlen(RESOURCES_LIST_JSON) + 128);
        jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"resources\":%s}}", id_raw, RESOURCES_LIST_JSON);
        send_rpc_raw(&out);
        jb_free(&out);
        return;
    }

    if (strcmp(method, "resources/templates/list") == 0) {
        jbuf_t out;
        jb_init(&out, strlen(RESOURCE_TEMPLATES_JSON) + 128);
        jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"resourceTemplates\":%s}}", id_raw, RESOURCE_TEMPLATES_JSON);
        send_rpc_raw(&out);
        jb_free(&out);
        return;
    }

    if (strcmp(method, "resources/read") == 0) {
        char uri[512] = "";
        json_get_str(params, "uri", uri, sizeof(uri));
        jbuf_t body;
        jb_init(&body, 4096);
        const char *mime = "text/markdown";

        if (strcmp(uri, "repo://juniorcloud/architecture") == 0) {
            char p[1200]; snprintf(p, sizeof(p), "%s/docs/ARCHITECTURE_BRIEF.md", idx->workspace_root);
            append_file_excerpt(p, 24000, &body);
        } else if (strcmp(uri, "repo://juniorcloud/ecosystem-map") == 0) {
            char p[1200]; snprintf(p, sizeof(p), "%s/docs/ECOSYSTEM_MAP.md", idx->workspace_root);
            append_file_excerpt(p, 24000, &body);
        } else if (strcmp(uri, "repo://juniorcloud/roadmap") == 0) {
            char p[1200]; snprintf(p, sizeof(p), "%s/docs/ROADMAP.md", idx->workspace_root);
            append_file_excerpt(p, 24000, &body);
        } else if (strcmp(uri, "repo://juniorcloud/llc-guards") == 0) {
            char p[1200]; snprintf(p, sizeof(p), "%s/docs/LLC_GUARDS.md", idx->workspace_root);
            append_file_excerpt(p, 24000, &body);
        } else if (strcmp(uri, "repo://juniorcloud/automation-direction") == 0) {
            char p[1200]; snprintf(p, sizeof(p), "%s/docs/AUTOMATION_DIRECTION.md", idx->workspace_root);
            append_file_excerpt(p, 24000, &body);
        } else if (strcmp(uri, "repo://juniorcloud/receipt-ledger") == 0) {
            mime = "application/jsonl";
            tool_get_ledger(idx, "{\"tail\":25}", &body);
        } else if (strncmp(uri, "file://", 7) == 0) {
            mime = "text/plain";
            const char *rest = uri + 7;
            const char *slash = strchr(rest, '/');
            if (slash) {
                char repo[128], rel[384], abs_p[1024];
                size_t rlen = (size_t)(slash - rest);
                if (rlen < sizeof(repo)) {
                    memcpy(repo, rest, rlen); repo[rlen] = '\0';
                    snprintf(rel, sizeof(rel), "%s", slash + 1);
                    if (junior_resolve_safe_path(idx->workspace_root, repo, rel, abs_p, sizeof(abs_p)) == 0) {
                        append_file_excerpt(abs_p, 24000, &body);
                    } else {
                        jb_append(&body, "Blocked or invalid file:// resource URI.");
                    }
                }
            }
        } else if (strncmp(uri, "git://", 6) == 0) {
            mime = "text/plain";
            const char *rest = uri + 6;
            const char *slash = strchr(rest, '/');
            if (slash) {
                char repo[128], qjson[256];
                size_t rlen = (size_t)(slash - rest);
                if (rlen < sizeof(repo)) {
                    memcpy(repo, rest, rlen); repo[rlen] = '\0';
                    snprintf(qjson, sizeof(qjson), "{\"repo\":\"%s\",\"limit\":15}", repo);
                    tool_git_cmd(idx, "log", qjson, &body);
                }
            }
        } else {
            jb_free(&body);
            send_error(id_raw, -32602, "Unknown resource URI");
            return;
        }

        jbuf_t out;
        jb_init(&out, body.len + 256);
        jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"contents\":[{\"uri\":", id_raw);
        jb_json_str(&out, uri);
        jb_append(&out, ",\"mimeType\":");
        jb_json_str(&out, mime);
        jb_append(&out, ",\"text\":");
        jb_json_str(&out, body.data);
        jb_append(&out, "}]}}");
        send_rpc_raw(&out);
        jb_free(&out);
        jb_free(&body);
        return;
    }

    if (strcmp(method, "prompts/list") == 0) {
        jbuf_t out;
        jb_init(&out, strlen(PROMPTS_LIST_JSON) + 128);
        jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"prompts\":%s}}", id_raw, PROMPTS_LIST_JSON);
        send_rpc_raw(&out);
        jb_free(&out);
        return;
    }

    if (strcmp(method, "prompts/get") == 0) {
        char pname[128] = "";
        json_get_str(params, "name", pname, sizeof(pname));
        const char *pargs = json_find_key(params, "arguments");
        if (!pargs) pargs = "{}";

        jbuf_t body;
        jb_init(&body, 4096);
        if (strcmp(pname, "prepare_additive_slice") == 0) {
            tool_propose_context_pack(idx, pargs, &body);
        } else {
            tool_list_repos(idx, &body);
            jb_append(&body, "\n\n");
            tool_get_ledger(idx, "{\"tail\":10}", &body);
        }

        jbuf_t out;
        jb_init(&out, body.len + 256);
        jb_printf(&out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"description\":\"JuniorCloud sovereign context prompt\",\"messages\":[{\"role\":\"user\",\"content\":{\"type\":\"text\",\"text\":", id_raw);
        jb_json_str(&out, body.data);
        jb_append(&out, "}}]}}");
        send_rpc_raw(&out);
        jb_free(&out);
        jb_free(&body);
        return;
    }

    send_error(id_raw, -32601, "Method not found");
}

int main(int argc, char **argv) {
    const char *workspace = "/Users/nico/Documents/JuniorCloud";
    const char *db_path   = "/Users/nico/Documents/JuniorCloud/.agents/receipts/trit_mcp_index.sqlite3";
    int run_selftest = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--selftest") == 0) run_selftest = 1;
        else if (strcmp(argv[i], "--workspace") == 0 && i + 1 < argc) workspace = argv[++i];
        else if (strcmp(argv[i], "--db") == 0 && i + 1 < argc) db_path = argv[++i];
    }

    if (run_selftest) {
        int rc = junior_trit_selftest();
        if (rc != 0) {
            fprintf(stderr, "FAIL: junior_trit_selftest returned %d\n", rc);
            return rc;
        }
        if (!junior_is_airgapped_path("01_Legal/doc.md") ||
            !junior_is_airgapped_path("Financial/2026/tax.csv") ||
            !junior_is_airgapped_path("JuniorCloud_LLC_Mgmt_Snapshot_2026-12-17.zip") ||
            !junior_is_airgapped_path(".env") ||
            junior_is_airgapped_path("FrameForge2D/site/js/adapter.js")) {
            fprintf(stderr, "FAIL: air-gap path filter selftest\n");
            return 10;
        }
        printf("{\"selftest\":\"PASS\",\"protocol\":\"%s\",\"server\":\"juniorhome-trit-mcp\"}\n", JUNIOR_PROTOCOL_ID);
        return 0;
    }

    junior_index_t idx;
    if (junior_index_open(&idx, workspace, db_path) != 0) {
        fprintf(stderr, "junior_trit_mcpd: failed to open index db at %s\n", db_path);
        return 1;
    }
    junior_index_refresh(&idx, NULL);

    /* Dual-framing stdio event loop (line-delimited JSON-RPC 2.0 OR Content-Length headers) */
    size_t line_cap = 65536;
    char *line = (char *)malloc(line_cap);
    if (!line) {
        junior_index_close(&idx);
        return 1;
    }

    while (fgets(line, (int)line_cap, stdin) != NULL) {
        /* Grow line buffer if long JSON line had no newline yet */
        size_t l = strlen(line);
        while (l > 0 && line[l - 1] != '\n' && !feof(stdin)) {
            size_t ncap = line_cap * 2;
            char *nl = (char *)realloc(line, ncap);
            if (!nl) break;
            line = nl;
            line_cap = ncap;
            if (!fgets(line + l, (int)(line_cap - l), stdin)) break;
            l = strlen(line);
        }

        if (strncasecmp(line, "Content-Length:", 15) == 0) {
            g_use_content_length = 1;
            size_t clen = (size_t)strtoull(line + 15, NULL, 10);
            /* Consume remaining headers until blank line */
            char hdr[256];
            while (fgets(hdr, sizeof(hdr), stdin) != NULL) {
                if (strcmp(hdr, "\r\n") == 0 || strcmp(hdr, "\n") == 0) break;
            }
            if (clen > 0 && clen < 16 * 1024 * 1024) {
                char *payload = (char *)malloc(clen + 1);
                if (payload) {
                    size_t got = fread(payload, 1, clen, stdin);
                    payload[got] = '\0';
                    handle_rpc_message(&idx, payload);
                    free(payload);
                }
            }
            continue;
        }

        const char *trimmed = skip_ws(line);
        if (*trimmed == '{') {
            g_use_content_length = 0;
            handle_rpc_message(&idx, trimmed);
        }
    }

    free(line);
    junior_index_close(&idx);
    return 0;
}
