/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
 * Protocol: goldend-osai-omega/1
 *
 * Air-gap-enforced incremental SQLite3 + macOS kqueue / Linux mtime code index.
 */
#include "../include/junior_index.h"

#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <sys/event.h>
#define JUNIOR_HAS_KQUEUE 1
#else
#define JUNIOR_HAS_KQUEUE 0
#endif

static const char *BLOCKED_SEGMENTS[] = {
    "01_legal", "02_assets", "financial", "juniorcloud-ops", "juniorcloud-legal",
    "private_llc", "jcllc_legal", "jcllc_finance", "tax_docs", "ein_docs",
    "juniorsolana", ".ssh", ".aws", ".gnupg", ".git", "node_modules",
    ".venv", "venv", "junior_venv", "site-packages", "__pycache__",
    "_itch_extract", "itch", ".pio",
    "archives", "frameforge2d-itch 8", "antigravity.dmg",
    NULL
};

static const char *ALLOWED_EXTS[] = {
    ".c", ".h", ".cpp", ".hpp", ".rs", ".py", ".js", ".mjs", ".ts",
    ".html", ".css", ".json", ".toml", ".md", ".scad", ".sh", ".zsh",
    NULL
};

static int str_ieq(const char *a, const char *b) {
    return strcasecmp(a, b) == 0;
}

static int str_istartswith(const char *s, const char *pref) {
    size_t n = strlen(pref);
    return strncasecmp(s, pref, n) == 0;
}

int junior_is_airgapped_path(const char *path) {
    if (!path || !path[0]) return 1;
    char copy[1024];
    snprintf(copy, sizeof(copy), "%s", path);
    char *save = NULL;
    for (char *tok = strtok_r(copy, "/\\", &save); tok != NULL; tok = strtok_r(NULL, "/\\", &save)) {
        if (strcmp(tok, "..") == 0) return 1;
        for (size_t i = 0; BLOCKED_SEGMENTS[i] != NULL; ++i) {
            if (str_ieq(tok, BLOCKED_SEGMENTS[i])) return 1;
        }
        if (str_istartswith(tok, ".env") ||
            str_istartswith(tok, "juniorcloud_llc_mgmt_snapshot") ||
            str_ieq(tok, "juniorcloud identity & philosophy.rtf") ||
            str_ieq(tok, "id_rsa") ||
            str_ieq(tok, "id_ed25519") ||
            str_ieq(tok, "credentials.json")) {
            return 1;
        }
        size_t len = strlen(tok);
        if ((len > 5 && (str_ieq(tok + len - 5, "_venv") || str_ieq(tok + len - 5, "-venv"))) ||
            (len > 4 && str_ieq(tok + len - 4, ".pem")) ||
            (len > 4 && str_ieq(tok + len - 4, ".key")) ||
            (len > 4 && str_ieq(tok + len - 4, ".zip")) ||
            (len > 4 && str_ieq(tok + len - 4, ".dmg")) ||
            (len > 4 && str_ieq(tok + len - 4, ".rtf"))) {
            return 1;
        }
    }
    return 0;
}

static int has_indexable_ext(const char *filename) {
    const char *dot = strrchr(filename, '.');
    if (!dot) return 0;
    for (size_t i = 0; ALLOWED_EXTS[i] != NULL; ++i) {
        if (str_ieq(dot, ALLOWED_EXTS[i])) return 1;
    }
    return 0;
}

int junior_resolve_safe_path(
    const char *workspace_root,
    const char *repo_or_dot,
    const char *rel_path,
    char *out_abs,
    size_t out_cap
) {
    if (!workspace_root) return -1;
    if (repo_or_dot && repo_or_dot[0] && strcmp(repo_or_dot, ".") != 0) {
        if (junior_is_airgapped_path(repo_or_dot)) return -1;
    }
    if (rel_path && rel_path[0] && junior_is_airgapped_path(rel_path)) {
        return -1;
    }

    char root_real[1024];
    if (!realpath(workspace_root, root_real)) return -1;

    char joined[1536];
    if (!repo_or_dot || !repo_or_dot[0] || strcmp(repo_or_dot, ".") == 0) {
        if (rel_path && rel_path[0]) snprintf(joined, sizeof(joined), "%s/%s", root_real, rel_path);
        else snprintf(joined, sizeof(joined), "%s", root_real);
    } else {
        if (rel_path && rel_path[0]) snprintf(joined, sizeof(joined), "%s/%s/%s", root_real, repo_or_dot, rel_path);
        else snprintf(joined, sizeof(joined), "%s/%s", root_real, repo_or_dot);
    }

    char target_real[1024];
    if (!realpath(joined, target_real)) return -1;

    size_t rlen = strlen(root_real);
    if (strncmp(target_real, root_real, rlen) != 0 ||
        (target_real[rlen] != '\0' && target_real[rlen] != '/')) {
        return -1;
    }
    if (target_real[rlen] == '/' && junior_is_airgapped_path(target_real + rlen + 1)) {
        return -1;
    }
    snprintf(out_abs, out_cap, "%s", target_real);
    return 0;
}

static void watch_add_dir(junior_index_t *idx, const char *dir_path) {
#if JUNIOR_HAS_KQUEUE
    if (idx->kq_fd < 0 || idx->n_watched >= 128) return;
    int fd = open(dir_path, O_EVTONLY);
    if (fd < 0) return;
    struct kevent ev;
    EV_SET(&ev, fd, EVFILT_VNODE, EV_ADD | EV_CLEAR,
           NOTE_WRITE | NOTE_EXTEND | NOTE_DELETE | NOTE_RENAME, 0, NULL);
    if (kevent(idx->kq_fd, &ev, 1, NULL, 0, NULL) == 0) {
        idx->watched_fds[idx->n_watched++] = fd;
    } else {
        close(fd);
    }
#else
    (void)idx;
    (void)dir_path;
#endif
}

static int watch_poll_events(junior_index_t *idx) {
#if JUNIOR_HAS_KQUEUE
    if (idx->kq_fd < 0) return 0;
    struct kevent events[16];
    struct timespec ts = {0, 0};
    int n = kevent(idx->kq_fd, NULL, 0, events, 16, &ts);
    if (n > 0) idx->dirty_flag = 1;
    return n > 0 ? n : 0;
#else
    (void)idx;
    return 0;
#endif
}

int junior_index_open(junior_index_t *idx, const char *workspace_root, const char *db_path) {
    memset(idx, 0, sizeof(*idx));
    idx->kq_fd = -1;
    if (!realpath(workspace_root, idx->workspace_root)) {
        snprintf(idx->workspace_root, sizeof(idx->workspace_root), "%s", workspace_root);
    }
    snprintf(idx->db_path, sizeof(idx->db_path), "%s", db_path);

    if (sqlite3_open(db_path, &idx->db) != SQLITE_OK) {
        return -1;
    }
    const char *schema_sql =
        "PRAGMA journal_mode=WAL;"
        "PRAGMA synchronous=NORMAL;"
        "CREATE TABLE IF NOT EXISTS files ("
        "  repo TEXT NOT NULL,"
        "  rel_path TEXT NOT NULL,"
        "  mtime INTEGER NOT NULL,"
        "  size INTEGER NOT NULL,"
        "  PRIMARY KEY(repo, rel_path)"
        ");"
        "CREATE TABLE IF NOT EXISTS chunks ("
        "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "  repo TEXT NOT NULL,"
        "  rel_path TEXT NOT NULL,"
        "  start_line INTEGER NOT NULL,"
        "  end_line INTEGER NOT NULL,"
        "  symbol TEXT NOT NULL,"
        "  active_trits INTEGER NOT NULL,"
        "  i2s_sig BLOB NOT NULL,"
        "  snippet TEXT NOT NULL"
        ");"
        "CREATE INDEX IF NOT EXISTS idx_chunks_repo_path ON chunks(repo, rel_path);"
        "DELETE FROM chunks WHERE rel_path LIKE '%venv/%' OR rel_path LIKE '%site-packages/%' OR rel_path LIKE 'itch/%';"
        "DELETE FROM files WHERE rel_path LIKE '%venv/%' OR rel_path LIKE '%site-packages/%' OR rel_path LIKE 'itch/%';";
    char *err = NULL;
    if (sqlite3_exec(idx->db, schema_sql, NULL, NULL, &err) != SQLITE_OK) {
        if (err) sqlite3_free(err);
        sqlite3_close(idx->db);
        idx->db = NULL;
        return -1;
    }

#if JUNIOR_HAS_KQUEUE
    idx->kq_fd = kqueue();
    watch_add_dir(idx, idx->workspace_root);
    char sub_dir[1200];
    snprintf(sub_dir, sizeof(sub_dir), "%s/docs", idx->workspace_root);
    watch_add_dir(idx, sub_dir);
    snprintf(sub_dir, sizeof(sub_dir), "%s/.agents/rules", idx->workspace_root);
    watch_add_dir(idx, sub_dir);
    snprintf(sub_dir, sizeof(sub_dir), "%s/.agents/skills", idx->workspace_root);
    watch_add_dir(idx, sub_dir);
    DIR *wd = opendir(idx->workspace_root);
    if (wd) {
        struct dirent *went;
        while ((went = readdir(wd)) != NULL && idx->n_watched < 120) {
            const char *nm = went->d_name;
            if (nm[0] == '.' || junior_is_airgapped_path(nm)) continue;
            char gdir[1300];
            snprintf(gdir, sizeof(gdir), "%s/%s/.git", idx->workspace_root, nm);
            struct stat gst;
            if (stat(gdir, &gst) == 0 && (S_ISDIR(gst.st_mode) || S_ISREG(gst.st_mode))) {
                snprintf(sub_dir, sizeof(sub_dir), "%s/%s", idx->workspace_root, nm);
                watch_add_dir(idx, sub_dir);
            }
        }
        closedir(wd);
    }
#endif

    junior_trit_encoder_init(NULL);
    idx->dirty_flag = 1;
    idx->ram_valid = 0;
    return 0;
}

void junior_index_close(junior_index_t *idx) {
    if (!idx) return;
    for (size_t i = 0; i < idx->n_watched; ++i) {
        if (idx->watched_fds[i] >= 0) close(idx->watched_fds[i]);
    }
    idx->n_watched = 0;
    if (idx->kq_fd >= 0) {
        close(idx->kq_fd);
        idx->kq_fd = -1;
    }
    free(idx->ram_sigs);
    free(idx->ram_actives);
    free(idx->ram_ids);
    free(idx->ram_repo_hash);
    free(idx->ram_scores);
    idx->ram_sigs = NULL;
    idx->ram_actives = NULL;
    idx->ram_ids = NULL;
    idx->ram_repo_hash = NULL;
    idx->ram_scores = NULL;
    idx->ram_count = 0;
    idx->ram_cap = 0;
    idx->ram_valid = 0;
    if (idx->db) {
        sqlite3_close(idx->db);
        idx->db = NULL;
    }
}

static void extract_symbol_from_line(const char *line, size_t len, char *out_sym, size_t cap) {
    while (len > 0 && isspace((unsigned char)*line)) {
        line++;
        len--;
    }
    const char *prefixes[] = {
        "export async function ", "export function ", "export const ", "async function ",
        "function ", "def ", "async def ", "class ", "pub fn ", "fn ", "pub struct ",
        "struct ", "### ", "## ", "# ", NULL
    };
    for (size_t i = 0; prefixes[i] != NULL; ++i) {
        size_t plen = strlen(prefixes[i]);
        if (len > plen && strncmp(line, prefixes[i], plen) == 0) {
            const char *p = line + plen;
            size_t rem = len - plen;
            size_t k = 0;
            while (k < rem && k + 1 < cap &&
                   (isalnum((unsigned char)p[k]) || p[k] == '_' || p[k] == '-' || p[k] == ' ')) {
                if (p[k] == ' ' && prefixes[i][0] != '#') break;
                out_sym[k] = p[k];
                k++;
            }
            out_sym[k] = '\0';
            if (k >= 2) return;
        }
    }
    /* C function heuristic: type identifier(...) { */
    const char *paren = memchr(line, '(', len);
    if (paren && paren > line + 2 && memchr(line, '{', len) != NULL &&
        strncmp(line, "if", 2) != 0 && strncmp(line, "for", 3) != 0 &&
        strncmp(line, "while", 5) != 0 && strncmp(line, "switch", 6) != 0) {
        const char *end = paren;
        while (end > line && isspace((unsigned char)end[-1])) end--;
        const char *start = end;
        while (start > line && (isalnum((unsigned char)start[-1]) || start[-1] == '_')) start--;
        size_t n = (size_t)(end - start);
        if (n >= 3 && n + 1 < cap) {
            memcpy(out_sym, start, n);
            out_sym[n] = '\0';
        }
    }
}

static int index_single_file(
    junior_index_t *idx,
    const char *repo,
    const char *rel_path,
    const char *abs_path,
    sqlite3_stmt *st_check,
    sqlite3_stmt *st_up_file,
    sqlite3_stmt *st_del_chunks,
    sqlite3_stmt *st_ins_chunk
) {
    struct stat st;
    if (stat(abs_path, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    if (st.st_size <= 0 || st.st_size > 262144) return 0; /* skip empty or >256KB giant bundles */

    sqlite3_reset(st_check);
    sqlite3_bind_text(st_check, 1, repo, -1, SQLITE_STATIC);
    sqlite3_bind_text(st_check, 2, rel_path, -1, SQLITE_STATIC);
    if (sqlite3_step(st_check) == SQLITE_ROW) {
        sqlite3_int64 old_mtime = sqlite3_column_int64(st_check, 0);
        sqlite3_int64 old_size  = sqlite3_column_int64(st_check, 1);
        if (old_mtime == (sqlite3_int64)st.st_mtime && old_size == (sqlite3_int64)st.st_size) {
            return 0; /* Already fresh! */
        }
    }

    FILE *fp = fopen(abs_path, "rb");
    if (!fp) return 0;
    char *buf = (char *)malloc((size_t)st.st_size + 1);
    if (!buf) {
        fclose(fp);
        return 0;
    }
    size_t got = fread(buf, 1, (size_t)st.st_size, fp);
    fclose(fp);
    buf[got] = '\0';
    if (memchr(buf, '\0', got) != NULL) {
        free(buf); /* binary file */
        return 0;
    }

    sqlite3_reset(st_del_chunks);
    sqlite3_bind_text(st_del_chunks, 1, repo, -1, SQLITE_STATIC);
    sqlite3_bind_text(st_del_chunks, 2, rel_path, -1, SQLITE_STATIC);
    sqlite3_step(st_del_chunks);

    int added = 0;
    int line_no = 1;
    int chunk_start_line = 1;
    size_t chunk_start_off = 0;
    int lines_in_chunk = 0;
    char current_sym[160] = "module_top";

    size_t pos = 0;
    while (pos <= got) {
        const char *nl = (pos < got) ? (const char *)memchr(buf + pos, '\n', got - pos) : NULL;
        size_t line_end = nl ? (size_t)(nl - buf) : got;
        size_t line_len = line_end - pos;

        char detected[160] = "";
        extract_symbol_from_line(buf + pos, line_len, detected, sizeof(detected));

        int hit_boundary = (detected[0] != '\0' && lines_in_chunk >= 12) || (lines_in_chunk >= 48) || (pos == got && lines_in_chunk > 0);
        if (detected[0] != '\0' && lines_in_chunk < 12) {
            snprintf(current_sym, sizeof(current_sym), "%s", detected);
        }

        if (hit_boundary) {
            size_t flush_end = (pos == got) ? got : pos;
            if (flush_end > chunk_start_off) {
                const char *c_ptr = buf + chunk_start_off;
                size_t c_len = flush_end - chunk_start_off;
                uint8_t sig[JUNIOR_TRIT_PACKED_BYTES];
                char full_hint[700];
                snprintf(full_hint, sizeof(full_hint), "%s/%s", repo, rel_path);
                int32_t act = junior_trit_embed_text(full_hint, current_sym, c_ptr, c_len, sig);
                if (act > 0) {
                    char snippet[1150];
                    size_t slen = c_len < (sizeof(snippet) - 1) ? c_len : (sizeof(snippet) - 1);
                    memcpy(snippet, c_ptr, slen);
                    snippet[slen] = '\0';

                    sqlite3_reset(st_ins_chunk);
                    sqlite3_bind_text(st_ins_chunk, 1, repo, -1, SQLITE_STATIC);
                    sqlite3_bind_text(st_ins_chunk, 2, rel_path, -1, SQLITE_STATIC);
                    sqlite3_bind_int(st_ins_chunk, 3, chunk_start_line);
                    sqlite3_bind_int(st_ins_chunk, 4, (pos == got) ? line_no : (line_no - 1));
                    sqlite3_bind_text(st_ins_chunk, 5, current_sym, -1, SQLITE_STATIC);
                    sqlite3_bind_int(st_ins_chunk, 6, act);
                    sqlite3_bind_blob(st_ins_chunk, 7, sig, JUNIOR_TRIT_PACKED_BYTES, SQLITE_STATIC);
                    sqlite3_bind_text(st_ins_chunk, 8, snippet, -1, SQLITE_STATIC);
                    sqlite3_step(st_ins_chunk);
                    added++;
                }
            }
            chunk_start_off = pos;
            chunk_start_line = line_no;
            lines_in_chunk = 0;
            if (detected[0] != '\0') {
                snprintf(current_sym, sizeof(current_sym), "%s", detected);
            }
        }

        if (pos == got) break;
        lines_in_chunk++;
        line_no++;
        pos = line_end + 1;
    }

    sqlite3_reset(st_up_file);
    sqlite3_bind_text(st_up_file, 1, repo, -1, SQLITE_STATIC);
    sqlite3_bind_text(st_up_file, 2, rel_path, -1, SQLITE_STATIC);
    sqlite3_bind_int64(st_up_file, 3, (sqlite3_int64)st.st_mtime);
    sqlite3_bind_int64(st_up_file, 4, (sqlite3_int64)st.st_size);
    sqlite3_step(st_up_file);

    free(buf);
    return added;
}

static int walk_repo_tree(
    junior_index_t *idx,
    const char *repo_name,
    const char *repo_root,
    const char *rel_prefix,
    int depth,
    sqlite3_stmt *st_check,
    sqlite3_stmt *st_up_file,
    sqlite3_stmt *st_del_chunks,
    sqlite3_stmt *st_ins_chunk
) {
    if (depth > 6) return 0;
    char dir_abs[1200];
    if (rel_prefix[0]) snprintf(dir_abs, sizeof(dir_abs), "%s/%s", repo_root, rel_prefix);
    else snprintf(dir_abs, sizeof(dir_abs), "%s", repo_root);

    DIR *d = opendir(dir_abs);
    if (!d) return 0;
    if (depth <= 1) watch_add_dir(idx, dir_abs);

    int total = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        const char *nm = ent->d_name;
        if (strcmp(nm, ".") == 0 || strcmp(nm, "..") == 0) continue;
        if (nm[0] == '.' && strcmp(nm, ".agents") != 0) continue;
        if (junior_is_airgapped_path(nm)) continue;

        char child_rel[768];
        if (rel_prefix[0]) snprintf(child_rel, sizeof(child_rel), "%s/%s", rel_prefix, nm);
        else snprintf(child_rel, sizeof(child_rel), "%s", nm);

        char child_abs[1400];
        snprintf(child_abs, sizeof(child_abs), "%s/%s", repo_root, child_rel);

        struct stat st;
        if (lstat(child_abs, &st) != 0) continue;
        if (S_ISLNK(st.st_mode)) continue;
        if (S_ISDIR(st.st_mode)) {
            if (str_ieq(nm, "target") || str_ieq(nm, "dist") || str_ieq(nm, "build") ||
                str_ieq(nm, "UPS") || str_ieq(nm, "gitDNV001") ||
                str_ieq(nm, ".pytest_cache") || str_ieq(nm, ".ruff_cache") || str_ieq(nm, ".mypy_cache")) {
                continue;
            }
            total += walk_repo_tree(idx, repo_name, repo_root, child_rel, depth + 1,
                                    st_check, st_up_file, st_del_chunks, st_ins_chunk);
        } else if (S_ISREG(st.st_mode) && has_indexable_ext(nm)) {
            total += index_single_file(idx, repo_name, child_rel, child_abs,
                                       st_check, st_up_file, st_del_chunks, st_ins_chunk);
        }
    }
    closedir(d);
    return total;
}

static double now_microseconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t fnv1a_repo32(const char *s) {
    uint32_t h = 2166136261u;
    if (!s) return h;
    while (*s) {
        h ^= (uint32_t)(unsigned char)(*s++);
        h *= 16777619u;
    }
    return h;
}

static void rebuild_ram_cache(junior_index_t *idx) {
    if (!idx || !idx->db) return;
    sqlite3_stmt *st_cnt = NULL;
    size_t total = 0;
    if (sqlite3_prepare_v2(idx->db, "SELECT COUNT(*) FROM chunks;", -1, &st_cnt, NULL) == SQLITE_OK) {
        if (sqlite3_step(st_cnt) == SQLITE_ROW) {
            int64_t c = sqlite3_column_int64(st_cnt, 0);
            if (c > 0) total = (size_t)c;
        }
        sqlite3_finalize(st_cnt);
    }

    if (total > idx->ram_cap) {
        size_t new_cap = total + 256;
        free(idx->ram_sigs);
        free(idx->ram_actives);
        free(idx->ram_ids);
        free(idx->ram_repo_hash);
        free(idx->ram_scores);
        idx->ram_sigs = (uint8_t *)malloc(new_cap * JUNIOR_TRIT_PACKED_BYTES);
        idx->ram_actives = (int32_t *)malloc(new_cap * sizeof(int32_t));
        idx->ram_ids = (int64_t *)malloc(new_cap * sizeof(int64_t));
        idx->ram_repo_hash = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
        idx->ram_scores = (float *)malloc(new_cap * sizeof(float));
        if (!idx->ram_sigs || !idx->ram_actives || !idx->ram_ids || !idx->ram_repo_hash || !idx->ram_scores) {
            idx->ram_cap = 0;
            idx->ram_count = 0;
            idx->ram_valid = 0;
            return;
        }
        idx->ram_cap = new_cap;
    }

    sqlite3_stmt *st = NULL;
    size_t n = 0;
    if (sqlite3_prepare_v2(idx->db, "SELECT id, repo, active_trits, i2s_sig FROM chunks ORDER BY id;", -1, &st, NULL) == SQLITE_OK) {
        while (n < idx->ram_cap && sqlite3_step(st) == SQLITE_ROW) {
            int blob_len = sqlite3_column_bytes(st, 3);
            const void *blob = sqlite3_column_blob(st, 3);
            if (!blob || blob_len != JUNIOR_TRIT_PACKED_BYTES) continue;
            idx->ram_ids[n] = sqlite3_column_int64(st, 0);
            const char *rp = (const char *)sqlite3_column_text(st, 1);
            idx->ram_repo_hash[n] = fnv1a_repo32(rp ? rp : "");
            idx->ram_actives[n] = sqlite3_column_int(st, 2);
            memcpy(idx->ram_sigs + n * JUNIOR_TRIT_PACKED_BYTES, blob, JUNIOR_TRIT_PACKED_BYTES);
            n++;
        }
        sqlite3_finalize(st);
    }
    idx->ram_count = n;
    idx->ram_valid = 1;
}

int junior_index_refresh(junior_index_t *idx, const char *only_repo) {
    if (!idx || !idx->db) return -1;
    watch_poll_events(idx);

    double t_now = now_microseconds();
    /* Fast path: kqueue clean and full workspace scanned within last 5.0 seconds */
    if (!idx->dirty_flag && idx->last_scan_us > 0.0 && (t_now - idx->last_scan_us) < 5000000.0) {
        if (!idx->ram_valid) rebuild_ram_cache(idx);
        return 0;
    }

    sqlite3_stmt *st_check = NULL, *st_up_file = NULL, *st_del = NULL, *st_ins = NULL;
    sqlite3_prepare_v2(idx->db, "SELECT mtime, size FROM files WHERE repo=?1 AND rel_path=?2;", -1, &st_check, NULL);
    sqlite3_prepare_v2(idx->db, "INSERT OR REPLACE INTO files(repo, rel_path, mtime, size) VALUES(?1,?2,?3,?4);", -1, &st_up_file, NULL);
    sqlite3_prepare_v2(idx->db, "DELETE FROM chunks WHERE repo=?1 AND rel_path=?2;", -1, &st_del, NULL);
    sqlite3_prepare_v2(idx->db,
        "INSERT INTO chunks(repo, rel_path, start_line, end_line, symbol, active_trits, i2s_sig, snippet)"
        " VALUES(?1,?2,?3,?4,?5,?6,?7,?8);", -1, &st_ins, NULL);

    sqlite3_exec(idx->db, "BEGIN TRANSACTION;", NULL, NULL, NULL);
    int added = 0;

    /* 1. Always index root canonical governance docs (AGENTS.md, GEMINI.md, docs/, .agents/rules/, .agents/skills/) */
    if (!only_repo || !only_repo[0] || strcmp(only_repo, "juniorcloud") == 0 || strcmp(only_repo, ".") == 0) {
        const char *root_files[] = {"AGENTS.md", "GEMINI.md", NULL};
        for (size_t i = 0; root_files[i] != NULL; ++i) {
            char abs_p[1200];
            snprintf(abs_p, sizeof(abs_p), "%s/%s", idx->workspace_root, root_files[i]);
            added += index_single_file(idx, "juniorcloud", root_files[i], abs_p, st_check, st_up_file, st_del, st_ins);
        }
        char docs_abs[1200];
        snprintf(docs_abs, sizeof(docs_abs), "%s/docs", idx->workspace_root);
        added += walk_repo_tree(idx, "juniorcloud", idx->workspace_root, "docs", 1, st_check, st_up_file, st_del, st_ins);
        added += walk_repo_tree(idx, "juniorcloud", idx->workspace_root, ".agents/rules", 1, st_check, st_up_file, st_del, st_ins);
        added += walk_repo_tree(idx, "juniorcloud", idx->workspace_root, ".agents/skills", 1, st_check, st_up_file, st_del, st_ins);
    }

    /* 2. Index watched git repositories inside workspace_root */
    DIR *root_d = opendir(idx->workspace_root);
    if (root_d) {
        struct dirent *ent;
        while ((ent = readdir(root_d)) != NULL) {
            const char *nm = ent->d_name;
            if (nm[0] == '.' || junior_is_airgapped_path(nm)) continue;
            if (only_repo && only_repo[0] && strcmp(only_repo, nm) != 0) continue;

            char git_dir[1300];
            snprintf(git_dir, sizeof(git_dir), "%s/%s/.git", idx->workspace_root, nm);
            struct stat gst;
            if (stat(git_dir, &gst) == 0 && (S_ISDIR(gst.st_mode) || S_ISREG(gst.st_mode))) {
                char repo_abs[1200];
                snprintf(repo_abs, sizeof(repo_abs), "%s/%s", idx->workspace_root, nm);
                added += walk_repo_tree(idx, nm, repo_abs, "", 0, st_check, st_up_file, st_del, st_ins);
            }
        }
        closedir(root_d);
    }

    sqlite3_exec(idx->db, "COMMIT;", NULL, NULL, NULL);
    sqlite3_finalize(st_check);
    sqlite3_finalize(st_up_file);
    sqlite3_finalize(st_del);
    sqlite3_finalize(st_ins);

    if (!only_repo || !only_repo[0]) {
        idx->dirty_flag = 0;
        idx->last_scan_us = now_microseconds();
    }
    if (added > 0 || !idx->ram_valid) {
        rebuild_ram_cache(idx);
    }
    return added;
}

size_t junior_index_semantic_search(
    junior_index_t *idx,
    const char *query,
    const char *repo_filter,
    junior_search_hit_t *out_hits,
    size_t max_hits,
    double *out_elapsed_us
) {
    if (!idx || !idx->db || !query || max_hits == 0) return 0;
    double t0 = now_microseconds();

    if (!idx->ram_valid) rebuild_ram_cache(idx);
    if (!idx->ram_valid || idx->ram_count == 0) {
        if (out_elapsed_us) *out_elapsed_us = now_microseconds() - t0;
        return 0;
    }

    uint8_t q_sig[JUNIOR_TRIT_PACKED_BYTES];
    int32_t q_act = junior_trit_embed_text(NULL, NULL, query, strlen(query), q_sig);
    if (q_act <= 0) {
        if (out_elapsed_us) *out_elapsed_us = now_microseconds() - t0;
        return 0;
    }

    /* 1. Contiguous L2-resident ARM64 NEON batch score across entire workspace corpus */
    junior_i2s_rank_batch(
        q_sig,
        q_act,
        idx->ram_sigs,
        idx->ram_actives,
        idx->ram_count,
        JUNIOR_TRIT_PACKED_BYTES,
        idx->ram_scores
    );

    int has_filter = (repo_filter && repo_filter[0] != '\0');
    uint32_t filter_hash = has_filter ? fnv1a_repo32(repo_filter) : 0;

    size_t top_cap = (max_hits <= 32) ? max_hits : 32;
    size_t cand_cap = has_filter ? (top_cap + 8) : top_cap;
    if (cand_cap > 40) cand_cap = 40;

    size_t win_indices[40];
    float win_scores[40];
    size_t win_count = 0;

    for (size_t i = 0; i < idx->ram_count; ++i) {
        if (idx->ram_actives[i] <= 0) continue;
        if (has_filter && idx->ram_repo_hash[i] != filter_hash) continue;

        float sc = idx->ram_scores[i];
        if (win_count == cand_cap && sc <= win_scores[win_count - 1]) continue;

        size_t ins = (win_count < cand_cap) ? win_count++ : (cand_cap - 1);
        while (ins > 0 && sc > win_scores[ins - 1]) {
            win_scores[ins] = win_scores[ins - 1];
            win_indices[ins] = win_indices[ins - 1];
            ins--;
        }
        win_scores[ins] = sc;
        win_indices[ins] = i;
    }

    /* 2. Materialize metadata from SQLite ONLY for the top-K winning primary keys */
    sqlite3_stmt *st = NULL;
    if (sqlite3_prepare_v2(
            idx->db,
            "SELECT repo, rel_path, start_line, end_line, symbol, snippet FROM chunks WHERE id=?1;",
            -1, &st, NULL) != SQLITE_OK) {
        if (out_elapsed_us) *out_elapsed_us = now_microseconds() - t0;
        return 0;
    }

    size_t count = 0;
    for (size_t w = 0; w < win_count && count < max_hits; ++w) {
        size_t slot = win_indices[w];
        sqlite3_reset(st);
        sqlite3_bind_int64(st, 1, idx->ram_ids[slot]);
        if (sqlite3_step(st) != SQLITE_ROW) continue;

        const char *rp = (const char *)sqlite3_column_text(st, 0);
        if (has_filter && (!rp || strcmp(rp, repo_filter) != 0)) continue;

        junior_search_hit_t *h = &out_hits[count++];
        snprintf(h->repo, sizeof(h->repo), "%s", rp ? rp : "");
        const char *rel = (const char *)sqlite3_column_text(st, 1);
        snprintf(h->rel_path, sizeof(h->rel_path), "%s", rel ? rel : "");
        h->start_line = sqlite3_column_int(st, 2);
        h->end_line   = sqlite3_column_int(st, 3);
        const char *sym = (const char *)sqlite3_column_text(st, 4);
        snprintf(h->symbol, sizeof(h->symbol), "%s", sym ? sym : "");
        h->score = win_scores[w];
        h->dot = junior_i2s_dot_neon(q_sig, idx->ram_sigs + slot * JUNIOR_TRIT_PACKED_BYTES, JUNIOR_TRIT_PACKED_BYTES);
        h->active_trits = idx->ram_actives[slot];
        const char *snip = (const char *)sqlite3_column_text(st, 5);
        snprintf(h->snippet, sizeof(h->snippet), "%s", snip ? snip : "");
    }
    sqlite3_finalize(st);

    if (out_elapsed_us) *out_elapsed_us = now_microseconds() - t0;
    return count;
}
