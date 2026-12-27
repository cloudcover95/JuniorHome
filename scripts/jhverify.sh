#!/bin/sh
# jhverify.sh - read-only verification of the JuniorHome branches jhfix and
# ports-llm against main.  Protocol: goldend-osai-omega/1.  POSIX sh (dash).
#
# Usage:
#   scripts/jhverify.sh [-C <repo>] [MAIN_REF [JHFIX_REF [PORTS_LLM_REF]]]
#   scripts/jhverify.sh -h | --help
#
# Refs default to main, jhfix and ports-llm.  Environment variables JHV_REPO,
# JHV_MAIN, JHV_JHFIX and JHV_PORTS_LLM override the defaults; positional
# arguments override the environment.  A ref that does not exist locally is
# looked up as origin/<ref>.
#
# Checks.  Content verdicts use the three-dot diff (merge-base..branch), because
# the branches come from an older main
# (b965ca169298e4626276cea4ed64e69fc414d7b7) and the two-dot diff main..branch
# shows main's later changes in reverse (files main added appear as deleted,
# files main modified appear changed back).  Both stats are printed.
#   Check 1  jhfix:     zero model files, zero JavaScript files, zero secrets
#                       among the files jhfix added, modified, copied, retyped
#                       or renamed since the merge-base.  Modified files are
#                       listed as information; additivity is not a Check 1 rule.
#   Check 2  ports-llm: only additive tokenizer/model scaffolding: every
#                       three-dot change is an addition (A) or an identical
#                       copy (C100), every added path is under ports/tok/,
#                       ports/pack/ or ports/train/, and none of those files is
#                       model data, JavaScript or a secret.  docs/ does not
#                       count as scaffolding.
#   Check 3  listeners: every listener found in the jhfix and ports-llm tips,
#                       plus listener lines that main added after the branch
#                       point (visible in the two-dot diff), binds 127.0.0.1.
#                       localhost and ::1 are accepted as loopback and listed
#                       as notes.  Binds whose host cannot be resolved
#                       statically are listed and make Check 3 UNRESOLVED,
#                       which counts as not passed.
#   Secret hits are reported as file, line and pattern name only, never value.
#
# Read-only: runs only git rev-parse, merge-base, diff, show, grep, ls-tree.
# Never fetches, checks out or writes to the repository.  Temporary files are
# made with mktemp and removed by a trap.
#
# Exit codes: 0 all checks pass; 1 at least one check fails or is unresolved;
#             2 usage error; 3 not a git repository; 4 a ref cannot be
#             resolved; 5 internal error (git failed, no temp dir, unrelated
#             histories).

set -u
LC_ALL=C
export LC_ALL
GIT_OPTIONAL_LOCKS=0
export GIT_OPTIONAL_LOCKS

TAB=$(printf '\t')
tmpdir=''

usage() {
    printf '%s\n' \
      "usage: scripts/jhverify.sh [-C <repo>] [MAIN_REF [JHFIX_REF [PORTS_LLM_REF]]]" \
      "  defaults: repo '.', refs main jhfix ports-llm (env: JHV_REPO JHV_MAIN JHV_JHFIX JHV_PORTS_LLM)"
}

die() {
    code=$1
    shift
    printf 'jhverify: error: %s\n' "$*" >&2
    exit "$code"
}

# cleanup is invoked by the EXIT trap
# shellcheck disable=SC2329
cleanup() {
    if [ -n "$tmpdir" ] && [ -d "$tmpdir" ]; then
        rm -rf "$tmpdir"
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

repo=${JHV_REPO:-.}
main_in=${JHV_MAIN:-main}
jhfix_in=${JHV_JHFIX:-jhfix}
ports_in=${JHV_PORTS_LLM:-ports-llm}

npos=0
while [ $# -gt 0 ]; do
    case $1 in
        -h|--help) usage; exit 0 ;;
        -C)
            [ $# -ge 2 ] || die 2 "-C needs a directory"
            repo=$2; shift 2; continue ;;
        --) shift; break ;;
        -*) die 2 "unknown option: $1" ;;
    esac
    npos=$((npos + 1))
    case $npos in
        1) main_in=$1 ;;
        2) jhfix_in=$1 ;;
        3) ports_in=$1 ;;
        *) die 2 "too many arguments" ;;
    esac
    shift
done
while [ $# -gt 0 ]; do
    npos=$((npos + 1))
    case $npos in
        1) main_in=$1 ;;
        2) jhfix_in=$1 ;;
        3) ports_in=$1 ;;
        *) die 2 "too many arguments" ;;
    esac
    shift
done

command -v git >/dev/null 2>&1 || die 5 "git not found"
command -v awk >/dev/null 2>&1 || die 5 "awk not found"
[ -d "$repo" ] || die 3 "not a directory: $repo"
git -C "$repo" rev-parse --git-dir >/dev/null 2>&1 || die 3 "not a git repository: $repo"

tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/jhverify.XXXXXX") || die 5 "mktemp failed"
[ -n "$tmpdir" ] && [ -d "$tmpdir" ] || die 5 "mktemp failed"

resolve_ref() {
    case $1 in
        -*) die 2 "invalid ref name: $1" ;;
        '') die 2 "empty ref name" ;;
    esac
    RESOLVED=$(git -C "$repo" rev-parse --verify --quiet --end-of-options "$1^{commit}" 2>/dev/null) || RESOLVED=''
    RESOLVED_NAME=$1
    if [ -z "$RESOLVED" ]; then
        RESOLVED=$(git -C "$repo" rev-parse --verify --quiet --end-of-options "refs/remotes/origin/$1^{commit}" 2>/dev/null) || RESOLVED=''
        RESOLVED_NAME="origin/$1"
    fi
    [ -n "$RESOLVED" ] || die 4 "ref not found (tried '$1' and 'origin/$1')"
}

resolve_ref "$main_in";  MAIN=$RESOLVED; MAIN_NAME=$RESOLVED_NAME
resolve_ref "$jhfix_in"; JHF=$RESOLVED;  JHF_NAME=$RESOLVED_NAME
resolve_ref "$ports_in"; PLM=$RESOLVED;  PLM_NAME=$RESOLVED_NAME

MB_JHF=$(git -C "$repo" merge-base "$MAIN" "$JHF" 2>/dev/null) || die 5 "no merge-base between $MAIN_NAME and $JHF_NAME"
MB_PLM=$(git -C "$repo" merge-base "$MAIN" "$PLM" 2>/dev/null) || die 5 "no merge-base between $MAIN_NAME and $PLM_NAME"

# ---------------------------------------------------------------- classifiers
model_list() {
    awk '{
        p = tolower($0); n = p; sub(/^.*\//, "", n)
        if (n ~ /\.(gguf|ggml|safetensors|safetensor|onnx|pt|pth|ckpt|tflite|mlmodel|mlpackage|h5|hdf5|msgpack|npz|llamafile|pkl|pickle|joblib)$/) { print; next }
        if (n ~ /^(pytorch_model|model|weights|consolidated)[^\/]*\.(bin|pt|pth|ckpt|safetensors)$/) { print; next }
        if (p ~ /(^|\/)(models?|checkpoints?|weights)\/.*\.(bin|params|pb)$/) { print; next }
        if (n ~ /\.(gguf|safetensors)\./) { print; next }
    }'
}

js_list() {
    awk '{ n = tolower($0); sub(/^.*\//, "", n)
           if (n ~ /\.([cm]?js|jsx)$/ || n ~ /\.js\.map$/) print }'
}

secret_name_list() {
    awk '{ n = tolower($0); sub(/^.*\//, "", n)
        if (n ~ /^\.env($|\.)/ && n !~ /\.(example|sample|template|dist)$/) print
        else if (n ~ /\.(pem|p12|pfx|keystore|jks)$/) print
        else if (n ~ /^id_(rsa|dsa|ecdsa|ed25519)$/) print
        else if (n ~ /^\.?(netrc|npmrc|pypirc)$/) print
        else if (n ~ /(^|[_.-])(credentials?|secrets?)\.(json|ya?ml|toml|ini|txt)$/) print
        else if (n ~ /^service[_-]?account.*\.json$/) print
    }'
}

in_scaffold() {
    case $1 in
        ports/tok/*|ports/pack/*|ports/train/*) return 0 ;;
        *) return 1 ;;
    esac
}

list_tree() {
    git -C "$repo" ls-tree -r -z --name-only "$1" >"$tmpdir/lst" 2>"$tmpdir/err" \
        || die 5 "git ls-tree failed: $(cat "$tmpdir/err")"
    tr '\0' '\n' <"$tmpdir/lst" >"$2"
    if [ "$(tr -cd '\n' <"$tmpdir/lst" | wc -c | tr -d ' ')" != 0 ]; then
        die 5 "a path contains a newline; refusing to scan unreliably"
    fi
}

changes() {
    git -C "$repo" diff --raw -M -z --no-abbrev --no-ext-diff "$1" "$2" >"$tmpdir/raw" 2>"$tmpdir/err" \
        || die 5 "git diff failed: $(cat "$tmpdir/err")"
    if [ "$(tr -cd '\n' <"$tmpdir/raw" | wc -c | tr -d ' ')" != 0 ]; then
        die 5 "a path contains a newline; refusing to scan unreliably"
    fi
    awk 'BEGIN { RS = "\0"; st = 0 }
    {
        if (st == 0) {
            meta = $0
            sub(/^:/, "", meta)
            split(meta, m, " ")
            status = m[5]
            kind = substr(status, 1, 1)
            st = 1
            next
        }
        if (st == 1) {
            p1 = $0
            if (kind == "R" || kind == "C") { st = 2; next }
            print status "\t" p1
            st = 0
            next
        }
        print status "\t" p1 "\t" $0
        st = 0
    }' "$tmpdir/raw" >"$3"
}

present_paths() {
    awk -F '\t' '{ k = substr($1, 1, 1)
        if (k == "R" || k == "C") print $3
        else if (k != "D") print $2 }' "$1"
}

print_stat() {
    printf -- '--- %s ---\n' "$3"
    git -C "$repo" --no-pager diff --stat --no-ext-diff "$1" "$2" || die 5 "git diff --stat failed"
    printf '\n'
}

# ---------------------------------------------------------------- secrets
secret_patterns() {
    printf '%s\n' \
      'private-key	-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----' \
      'aws-access-key-id	(AKIA|ASIA)[0-9A-Z]{16}' \
      'github-token	(gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})' \
      'gitlab-token	glpat-[A-Za-z0-9_-]{20}' \
      'slack-token	xox[abprs]-[A-Za-z0-9-]{10,}' \
      'google-api-key	AIza[0-9A-Za-z_-]{35}' \
      'openai-style-key	sk-[A-Za-z0-9_-]{20,}' \
      'stripe-live-key	[sr]k_live_[A-Za-z0-9]{20,}' \
      'huggingface-token	hf_[A-Za-z0-9]{34}' \
      'jwt	eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}' \
      'url-embedded-credentials	[a-z][a-z0-9+.-]*://[^/ :@]+:[^/ :@]{3,}@' \
      'assigned-secret	(api[_-]?key|secret|password|passwd|token|access[_-]?key|client[_-]?secret)["]?[[:space:]]*[:=][[:space:]]*["'"'"'][^"'"'"'$ {<]{8,}["'"'"']'
}

grep_one() {
    git -C "$repo" grep -I -n -z -E -e "$3" "$1" -- ":(literal)$2" >"$tmpdir/grep" 2>/dev/null
    [ -s "$tmpdir/grep" ] || return 0
    awk -v RS='\n' '{ n = split($0, f, "\0"); if (n < 2) next; print f[2] }' "$tmpdir/grep"
}

scan_secrets() {
    ss_rev=$1
    present_paths "$2" >"$tmpdir/ss_paths"
    : >"$3"
    secret_name_list <"$tmpdir/ss_paths" | while IFS= read -r p; do
        printf '%s\t-\tsecret-file-name\n' "$p"
    done >>"$3"
    secret_patterns >"$tmpdir/patterns"
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        while IFS="$TAB" read -r pname pre; do
            [ -n "$pname" ] || continue
            grep_one "$ss_rev" "$p" "$pre" | while IFS= read -r lno; do
                printf '%s\t%s\t%s\n' "$p" "$lno" "$pname"
            done >>"$3"
        done <"$tmpdir/patterns"
    done <"$tmpdir/ss_paths"
    sort -u "$3" >"$tmpdir/ss_sorted"
    mv "$tmpdir/ss_sorted" "$3"
}

# ---------------------------------------------------------------- listeners
cat >"$tmpdir/listen.awk" <<'AWKEOF'
# Listener scanner.  Input: one file twice on stdin (two passes).  FILE = path.
# Output: LEVEL<TAB>LINE<TAB>REASON, LEVEL is FAIL, NOTE or UNRES.
function trim(s) { sub(/^[ \t\r]+/, "", s); sub(/[ \t\r]+$/, "", s); return s }
function emit(level, line, reason) { print level "\t" line "\t" reason }
function is_comment(s) {
    if (s ~ /^[ \t]*#/) return 1
    if (s ~ /^[ \t]*(\/\/|\*|\/\*|<!--)/) return 1
    return 0
}
function qchar(c) { return (c == "\"" || c == "'") }
function strip_prefix(s) {
    if (s ~ /^[fFbBrRuU][fFbBrRuU]?["']/) sub(/^[fFbBrRuU][fFbBrRuU]?/, "", s)
    return s
}
function quoted_value(s,   q, rest, i, c, out) {
    s = strip_prefix(trim(s))
    q = substr(s, 1, 1)
    if (!qchar(q)) return s
    rest = substr(s, 2)
    out = ""
    for (i = 1; i <= length(rest); i++) {
        c = substr(rest, i, 1)
        if (c == "\\") { out = out substr(rest, i + 1, 1); i++; continue }
        if (c == q) return out
        out = out c
    }
    return out
}
function is_quoted(s) { return (strip_prefix(trim(s)) ~ /^["']/) }

function lit_level(h,   x) {
    x = tolower(trim(h))
    if (x ~ /^\[[^]]*\](:[0-9]*)?$/) { sub(/^\[/, "", x); sub(/\](:[0-9]*)?$/, "", x) }
    else if (x ~ /^[^:]*:[0-9]*$/) { sub(/:[0-9]*$/, "", x) }
    else if (x ~ /^\[[^]]*\]:\{[^}]*\}$/) { sub(/^\[/, "", x); sub(/\]:\{[^}]*\}$/, "", x) }
    else if (x ~ /^[^:]*:\{[^}]*\}$/) { sub(/:\{[^}]*\}$/, "", x) }
    if (x == "") return "EMPTY"
    if (x == "0.0.0.0" || x == "*" || x == "::" || x == "0:0:0:0:0:0:0:0" || x == "::0" || x == "0") return "WILD"
    if (x == "::ffff:0.0.0.0" || x == "::ffff:0:0") return "WILD"
    if (x == "127.0.0.1") return "OK"
    if (x ~ /^127\.[0-9]+\.[0-9]+\.[0-9]+$/) return "OK127"
    if (x ~ /^::ffff:127\.[0-9]+\.[0-9]+\.[0-9]+$/) return "OK127"
    if (x == "localhost" || x == "::1" || x == "ip6-localhost") return "LOOP"
    return "OTHER"
}

function report_level(lv, v, line, ctx) {
    if (lv == "OK") return
    if (lv == "OK127") { emit("NOTE", line, ctx ": loopback host '" v "' (127.0.0.0/8) accepted"); return }
    if (lv == "LOOP") { emit("NOTE", line, ctx ": loopback host '" v "' accepted (localhost/::1 count as loopback)"); return }
    if (lv == "EMPTY") { emit("FAIL", line, ctx ": empty host (binds all interfaces)"); return }
    if (lv == "WILD") { emit("FAIL", line, ctx ": wildcard host '" v "' (all interfaces)"); return }
    emit("FAIL", line, ctx ": non-loopback host '" v "'")
}

function classify(expr, line, ctx,   e, v, lv, nm, d) {
    e = trim(expr)
    sub(/,$/, "", e); e = trim(e)
    while (e ~ /^\(.*\)$/) e = trim(substr(e, 2, length(e) - 2))
    if (e == "") { emit("FAIL", line, ctx ": empty host (binds all interfaces)"); return }
    if (is_quoted(e)) {
        v = quoted_value(e)
        if (v ~ /^[^:]*\{/ && v !~ /^[^:{]*:\{[^}]*\}$/) { emit("UNRES", line, ctx ": host is an interpolated expression: " e); return }
        report_level(lit_level(v), v, line, ctx)
        return
    }
    if (e ~ /INADDR_ANY/ || e ~ /IN6ADDR_ANY/ || e ~ /in6addr_any/) { emit("FAIL", line, ctx ": wildcard address constant " e); return }
    if (e ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+(:[0-9]+)?$/ || e ~ /^\[?::/ || e == "localhost" || e == "*" || e ~ /^\[[^]]*\](:[0-9]*)?$/) {
        report_level(lit_level(e), e, line, ctx); return
    }
    nm = e
    sub(/^\./, "", nm)
    if (nm ~ /^[A-Za-z_][A-Za-z0-9_.]*$/) {
        if (nm in consts) {
            if (consts[nm] == "\001AMBIG") { emit("UNRES", line, ctx ": host '" nm "' has conflicting definitions"); return }
            report_level(lit_level(consts[nm]), consts[nm], line, ctx " (via " nm ")")
            return
        }
        emit("UNRES", line, ctx ": host '" nm "' is not a literal and cannot be resolved statically")
        return
    }
    if (e ~ /^\$?\{?[A-Za-z_]/ && e ~ /^\$/) {
        nm = e; sub(/^\$\{?/, "", nm); sub(/[^A-Za-z0-9_].*$/, "", nm)
        if (nm in consts) { report_level(lit_level(consts[nm]), consts[nm], line, ctx " (via $" nm ")"); return }
        emit("UNRES", line, ctx ": host comes from shell variable " e " (not resolved)")
        return
    }
    if (match(e, /["'][^"']*["']/)) {
        d = quoted_value(substr(e, RSTART))
        lv = lit_level(d)
        if (lv == "WILD" || lv == "EMPTY") { emit("FAIL", line, ctx ": runtime host with non-loopback default '" d "'"); return }
    }
    emit("UNRES", line, ctx ": host expression cannot be resolved statically: " e)
}

function split_args(s, arr,   i, c, depth, cur, instr, n) {
    n = 0; cur = ""; depth = 0; instr = ""
    for (i = 1; i <= length(s); i++) {
        c = substr(s, i, 1)
        if (instr != "") { cur = cur c; if (c == "\\") { cur = cur substr(s, i + 1, 1); i++; continue } if (c == instr) instr = ""; continue }
        if (qchar(c)) { instr = c; cur = cur c; continue }
        if (c == "(" || c == "[" || c == "{") depth++
        if (c == ")" || c == "]" || c == "}") depth--
        if (c == "," && depth == 0) { n++; arr[n] = cur; cur = ""; continue }
        cur = cur c
    }
    if (trim(cur) != "" || n > 0) { n++; arr[n] = cur }
    return n
}

function balanced(s, start,   i, c, depth, instr, out) {
    depth = 0; instr = ""; out = ""
    for (i = start; i <= length(s); i++) {
        c = substr(s, i, 1)
        if (instr != "") { out = out c; if (c == "\\") { out = out substr(s, i + 1, 1); i++; continue } if (c == instr) instr = ""; continue }
        if (qchar(c)) { instr = c; out = out c; continue }
        if (c == "(") { depth++; if (depth == 1) continue }
        if (c == ")") { depth--; if (depth == 0) return out }
        out = out c
    }
    return "\001OPEN" out
}

function count_open(s,   i, c, d, instr) {
    d = 0; instr = ""
    for (i = 1; i <= length(s); i++) {
        c = substr(s, i, 1)
        if (instr != "") { if (c == "\\") { i++; continue } if (c == instr) instr = ""; continue }
        if (qchar(c)) { instr = c; continue }
        if (c == "(") d++
        if (c == ")") d--
    }
    return d
}

function find_call(s, re,   p) {
    if (!match(s, re)) return 0
    p = RSTART
    while (p <= length(s) && substr(s, p, 1) != "(") p++
    return p
}

function addr_call(args, line, ctx,   na, t, inner, k) {
    if (args ~ /^\001OPEN/) { emit("UNRES", line, ctx ": arguments span too many lines"); return }
    na = split_args(args, a)
    if (na == 0 || trim(args) == "") { emit("UNRES", line, ctx ": no address argument"); return }
    t = trim(a[1])
    if (t ~ /^(host|address|addr|server_address)[ \t]*=/) { sub(/^[a-z_]+[ \t]*=[ \t]*/, "", t); classify(t, line, ctx); return }
    if (t ~ /^[(\[]/) {
        inner = t
        sub(/^[(\[]/, "", inner); sub(/[)\]]$/, "", inner)
        k = split_args(inner, b)
        if (k == 0 || trim(inner) == "") { emit("UNRES", line, ctx ": empty address"); return }
        classify(b[1], line, ctx)
        return
    }
    classify(t, line, ctx)
}

function cmd_scan(s, ln,   rest, val, found, opt) {
    found = 0
    rest = s
    while (match(rest, /--(host|bind|listen|address|hostname|bind-address|listen-address)(=|[ \t]|$)/)) {
        opt = substr(rest, RSTART, RLENGTH)
        rest = substr(rest, RSTART + RLENGTH)
        val = trim(rest)
        sub(/[ \t].*$/, "", val)
        gsub(/^["']|["']$/, "", val)
        found = 1
        if (val == "" || val ~ /^-/) { emit("UNRES", ln, "command-line bind option without a value"); continue }
        if (val ~ /^\$/) { classify(val, ln, "command-line bind option"); continue }
        classify("\"" val "\"", ln, "command-line bind option")
    }
    if (!found && s ~ /[ \t]-b[ \t]+/ && s ~ /gunicorn|flask|uvicorn/) {
        val = s; sub(/^.*[ \t]-b[ \t]+/, "", val); sub(/[ \t].*$/, "", val)
        classify("\"" val "\"", ln, "command-line -b"); found = 1
    }
    if (!found && s ~ /python[0-9.]*[ \t]+-m[ \t]+http\.server/) emit("FAIL", ln, "python -m http.server without --bind (defaults to all interfaces)")
    if (s ~ /OLLAMA_HOST[ \t]*=/) {
        val = s; sub(/^.*OLLAMA_HOST[ \t]*=[ \t]*/, "", val); sub(/[ \t].*$/, "", val)
        classify(val, ln, "OLLAMA_HOST")
    }
}

# pass 1: collect simple constant string assignments
FNR == NR {
    L[FNR] = $0
    NLN = FNR
    if (!is_comment($0) && $0 ~ /^[ \t]*(const[ \t]+|let[ \t]+|readonly[ \t]+|export[ \t]+)?[A-Za-z_][A-Za-z0-9_]*[ \t]*(:[^=]*)?=[^=]/) {
        s = $0
        sub(/^[ \t]*(const[ \t]+|let[ \t]+|readonly[ \t]+|export[ \t]+)?/, "", s)
        nm = s; sub(/[ \t]*(:[^=]*)?=.*$/, "", nm)
        v = s; sub(/^[^=]*=[ \t]*/, "", v)
        v = trim(v); sub(/[ \t]+#.*$/, "", v)
        if (is_quoted(v) && v !~ /\{/) {
            val = quoted_value(v)
            if (nm in consts && consts[nm] != val) consts[nm] = "\001AMBIG"
            else if (!(nm in consts)) consts[nm] = val
        }
    }
    next
}

{
    ln = FNR
    line = $0
    if (is_comment(line)) next
    if (line ~ /\\n/ && line ~ /bind/) gsub(/\\n/, " ; ", line)
    joined = line
    depth = count_open(joined)
    k = ln
    while (depth > 0 && k < ln + 10 && k < NLN) { k++; joined = joined " " trim(L[k]); depth = count_open(joined) }

    if (match(joined, /(^|[^A-Za-z0-9_])bind[ \t]*\(/)) {
        p = RSTART
        while (p <= length(joined) && substr(joined, p, 1) != "(") p++
        args = balanced(joined, p)
        na = split_args(args, aa)
        t = trim(aa[1])
        skip = 0
        # GTK/Qt signal binding: .bind("notify::x", ...) or key.bind(...)
        if (t ~ /^["'][A-Za-z_:-]+["']$/ && na >= 2) skip = 1
        if (joined ~ /[A-Za-z_]+\.bind\(/ && t ~ /^["']/) skip = 1
        if (!skip && na >= 1 && t != "") addr_call(args, ln, "bind()")
    }
    if (match(joined, /add_(in)?secure_port[ \t]*\(/)) {
        p = RSTART
        while (p <= length(joined) && substr(joined, p, 1) != "(") p++
        addr_call(balanced(joined, p), ln, "grpc add_port()")
    }
    if (match(joined, /(^|[^A-Za-z0-9_])(HTTPServer|ThreadingHTTPServer|TCPServer|ForkingTCPServer|UDPServer|ThreadingTCPServer|ThreadingUDPServer)[ \t]*\(/)) {
        p = RSTART
        while (p <= length(joined) && substr(joined, p, 1) != "(") p++
        addr_call(balanced(joined, p), ln, "HTTP/TCP server")
    }
    if (match(joined, /(^|[^A-Za-z0-9_])(start_server|create_server)[ \t]*\(/)) {
        p = RSTART
        while (p <= length(joined) && substr(joined, p, 1) != "(") p++
        args = balanced(joined, p)
        na = split_args(args, aa)
        got = 0
        for (i = 1; i <= na; i++) if (trim(aa[i]) ~ /^host[ \t]*=/) { v = aa[i]; sub(/^[ \t]*host[ \t]*=[ \t]*/, "", v); classify(v, ln, "asyncio server host="); got = 1 }
        if (!got && na >= 2 && trim(aa[2]) !~ /=/ && joined ~ /create_server/) { classify(aa[2], ln, "asyncio create_server()"); got = 1 }
        if (!got && na >= 2 && trim(aa[2]) !~ /=/ && joined ~ /start_server/) { classify(aa[2], ln, "asyncio start_server()"); got = 1 }
        if (!got) emit("UNRES", ln, "asyncio server: host omitted (defaults to all interfaces)")
    }
    if (match(joined, /(uvicorn\.run|app\.run|run_simple|make_server|serve)[ \t]*\(/) && joined ~ /host[ \t]*=/) {
        p = RSTART
        while (p <= length(joined) && substr(joined, p, 1) != "(") p++
        args = balanced(joined, p)
        na = split_args(args, aa)
        for (i = 1; i <= na; i++) if (trim(aa[i]) ~ /^host[ \t]*=/) { v = aa[i]; sub(/^[ \t]*host[ \t]*=[ \t]*/, "", v); classify(v, ln, "server host=") }
    } else if (joined ~ /uvicorn\.run[ \t]*\(/) {
        emit("NOTE", ln, "uvicorn.run without host= (uvicorn default is 127.0.0.1)")
    }
    if (joined ~ /(^|[^A-Za-z0-9_])make_server[ \t]*\(/ && joined !~ /host[ \t]*=/) {
        p = RSTART
        while (p <= length(joined) && substr(joined, p, 1) != "(") p++
        args = balanced(joined, p); na = split_args(args, aa)
        if (na >= 1) classify(aa[1], ln, "wsgi make_server host")
    }
    if (FILE ~ /\.(c|h|cc|cpp|hpp)$/ && (joined ~ /INADDR_ANY/ || joined ~ /IN6ADDR_ANY_INIT/ || joined ~ /in6addr_any/) && joined !~ /^[ \t]*#/) {
        emit("FAIL", ln, "C wildcard bind address (INADDR_ANY/in6addr_any)")
    }
    if (line ~ /--(host|bind|listen|address|hostname|bind-address|listen-address)([= \t]|$)|http\.server|flask[ \t]+run|[ \t]-b[ \t]|OLLAMA_HOST[ \t]*=/) cmd_scan(joined, ln)
    if (FILE ~ /\.sh$/ && line ~ /(^|[ \t;&|(])(nc|ncat|netcat|socat)[ \t]/ && line ~ /-[a-zA-Z]*l|LISTEN/) emit("UNRES", ln, "netcat/socat listener: bind address not verified")

    if (line !~ /(==|!=|>=|<=|=>)/ && line !~ /^[ \t]*(from|import|def|class) / &&
        match(line, /(^|[ \t{,])["']?(bind|host|listen|listen_address|bind_address|bind_host|listen_host|server_host|BIND_HOST|LISTEN_HOST)["']?[ \t]*[:=][ \t]*[^ \t=]/)) {
        v = line
        sub(/^[^:=]*[:=][ \t]*/, "", v)
        sub(/,[ \t]*$/, "", v)
        sub(/[ \t]+#.*$/, "", v)
        v = trim(v)
        iscfg = (FILE ~ /\.(toml|ini|cfg|conf|ya?ml|json|env|service|sh)$/)
        if (v ~ /^[\[{]/) {
            if (v ~ /0\.0\.0\.0|"::"|'::'/) emit("FAIL", ln, "config host list contains a wildcard address")
        } else if (is_quoted(v)) {
            classify(v, ln, "config host")
        } else if (iscfg || v ~ /^[0-9]+\.[0-9]+\./ || v ~ /^::/ || v ~ /^\$/) {
            classify(v, ln, "config host")
        } else if (v ~ /^[A-Za-z_][A-Za-z0-9_.]*$/ && (tolower(v) == "localhost")) {
            classify(v, ln, "config host")
        }
    }
}
AWKEOF

scan_file_listeners() {
    sl_rev=$1; sl_label=$2; sl_path=$3
    case $sl_path in
        *.png|*.jpg|*.jpeg|*.gif|*.ico|*.pdf|*.zip|*.gz|*.deb|*.woff|*.woff2|*.ttf) return 0 ;;
    esac
    git -C "$repo" show "$sl_rev:$sl_path" >"$tmpdir/blob" 2>/dev/null || return 0
    if [ "$(tr -cd '\0' <"$tmpdir/blob" | wc -c | tr -d ' ')" != "0" ]; then return 0; fi
    awk -v FILE="$sl_path" -f "$tmpdir/listen.awk" "$tmpdir/blob" "$tmpdir/blob" >"$tmpdir/lf"
    while IFS="$TAB" read -r lvl lno why; do
        [ -n "$lvl" ] || continue
        printf '%s\t%s\t%s\t%s\t%s\n' "$lvl" "$sl_label" "$sl_path" "$lno" "$why"
    done <"$tmpdir/lf"
}

# ---------------------------------------------------------------- run
printf 'jhverify.sh - JuniorHome branch verification (protocol goldend-osai-omega/1)\n'
printf 'refs: main=%s (%s)  jhfix=%s (%s)  ports-llm=%s (%s)\n' "$MAIN_NAME" "$MAIN" "$JHF_NAME" "$JHF" "$PLM_NAME" "$PLM"
printf 'merge-base(main, jhfix):     %s\n' "$MB_JHF"
printf 'merge-base(main, ports-llm): %s\n' "$MB_PLM"
printf 'note: verdicts use the three-dot diff (merge-base..branch). The branches come from an\n'
printf '      older main, so the two-dot diff main..branch also shows later main changes in reverse.\n\n'

for t in "$JHF" "$PLM" "$MAIN"; do
    list_tree "$t" "$tmpdir/t"
done

# ===== Check 1: jhfix
c1=pass
changes "$MAIN" "$JHF" "$tmpdir/c1_two"
changes "$MB_JHF" "$JHF" "$tmpdir/c1_three"
present_paths "$tmpdir/c1_three" >"$tmpdir/c1_paths"

printf '=== jhfix vs main ===\n'
print_stat "$MAIN" "$JHF" "two-dot: git diff $MAIN_NAME..$JHF_NAME --stat"
print_stat "$MB_JHF" "$JHF" "three-dot: git diff $MAIN_NAME...$JHF_NAME --stat (merge-base $MB_JHF)"

printf 'three-dot changes on jhfix:\n'
if [ -s "$tmpdir/c1_three" ]; then
    awk -F '\t' '{ if (NF >= 3) printf "  %s\t%s -> %s\n", $1, $2, $3; else printf "  %s\t%s\n", $1, $2 }' "$tmpdir/c1_three"
else
    printf '  (none)\n'
fi
nmod=$(awk -F '\t' 'substr($1,1,1) != "A" && substr($1,1,1) != "C" { n++ } END { print n + 0 }' "$tmpdir/c1_three")
nsrc=$(awk -F '\t' 'substr($1,1,1) == "M" && $2 ~ /^src\// { n++ } END { print n + 0 }' "$tmpdir/c1_three")
printf 'info: jhfix has %s non-added change(s) in the three-dot diff, %s of them modified files under src/ (not a Check 1 criterion)\n' "$nmod" "$nsrc"

model_list <"$tmpdir/c1_paths" >"$tmpdir/c1_model"
js_list <"$tmpdir/c1_paths" >"$tmpdir/c1_js"
scan_secrets "$JHF" "$tmpdir/c1_three" "$tmpdir/c1_sec"

nm=$(wc -l <"$tmpdir/c1_model" | tr -d ' ')
nj=$(wc -l <"$tmpdir/c1_js" | tr -d ' ')
nsc=$(wc -l <"$tmpdir/c1_sec" | tr -d ' ')
[ "$nm" = 0 ] || c1=fail
[ "$nj" = 0 ] || c1=fail
[ "$nsc" = 0 ] || c1=fail
printf 'Check 1 counts (three-dot, jhfix side): model files=%s  JS files=%s  secret hits=%s\n' "$nm" "$nj" "$nsc"
while IFS= read -r p; do printf '  model file: %s\n' "$p"; done <"$tmpdir/c1_model"
while IFS= read -r p; do printf '  JS file: %s\n' "$p"; done <"$tmpdir/c1_js"
while IFS="$TAB" read -r p l pat; do printf '  secret: %s:%s pattern=%s\n' "$p" "$l" "$pat"; done <"$tmpdir/c1_sec"
printf '\n'

# ===== Check 2: ports-llm
c2=pass
changes "$MAIN" "$PLM" "$tmpdir/c2_two"
changes "$MB_PLM" "$PLM" "$tmpdir/c2_three"
present_paths "$tmpdir/c2_three" >"$tmpdir/c2_paths"

printf '=== ports-llm vs main ===\n'
print_stat "$MAIN" "$PLM" "two-dot: git diff $MAIN_NAME..$PLM_NAME --stat"
print_stat "$MB_PLM" "$PLM" "three-dot: git diff $MAIN_NAME...$PLM_NAME --stat (merge-base $MB_PLM)"

printf 'three-dot changes on ports-llm (additive verdict is based on this list):\n'
if [ ! -s "$tmpdir/c2_three" ]; then
    printf '  (none)\n'
fi
while IFS="$TAB" read -r st p1 p2; do
    [ -n "$st" ] || continue
    kind=$(printf '%s' "$st" | cut -c1)
    if [ "$kind" = R ] || [ "$kind" = C ]; then path=$p2; shown="$p1 -> $p2"; else path=$p1; shown=$p1; fi
    verdict=ok
    case $kind in
        A) ;;
        C) [ "$st" = C100 ] || verdict="copy is not identical ($st)" ;;
        M) verdict="modified existing file" ;;
        D) verdict="deleted file" ;;
        R) verdict="renamed file" ;;
        T) verdict="type changed" ;;
        *) verdict="unexpected status $st" ;;
    esac
    if [ "$verdict" = ok ] && ! in_scaffold "$path"; then
        verdict="outside tokenizer/model scaffolding (ports/tok/, ports/pack/, ports/train/)"
    fi
    if [ "$verdict" = ok ]; then
        printf '  %s\t%s\tok\n' "$st" "$shown"
    else
        printf '  %s\t%s\tNOT OK: %s\n' "$st" "$shown" "$verdict"
        c2=fail
    fi
done <"$tmpdir/c2_three"

model_list <"$tmpdir/c2_paths" >"$tmpdir/c2_model"
js_list <"$tmpdir/c2_paths" >"$tmpdir/c2_js"
scan_secrets "$PLM" "$tmpdir/c2_three" "$tmpdir/c2_sec"
while IFS= read -r p; do printf '  model data file on ports-llm: %s\n' "$p"; done <"$tmpdir/c2_model"
while IFS= read -r p; do printf '  JS file on ports-llm: %s\n' "$p"; done <"$tmpdir/c2_js"
while IFS="$TAB" read -r p l pat; do printf '  secret on ports-llm: %s:%s pattern=%s\n' "$p" "$l" "$pat"; done <"$tmpdir/c2_sec"
if [ -s "$tmpdir/c2_model" ] || [ -s "$tmpdir/c2_js" ] || [ -s "$tmpdir/c2_sec" ]; then c2=fail; fi
printf '\n'

# ===== Check 3: listeners
printf '=== listeners ===\n'
: >"$tmpdir/c3"
for pair in "jhfix:$JHF" "ports-llm:$PLM"; do
    label=${pair%%:*}
    rev=${pair#*:}
    list_tree "$rev" "$tmpdir/tree"
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        scan_file_listeners "$rev" "$label" "$p"
    done <"$tmpdir/tree"
done >>"$tmpdir/c3"

: >"$tmpdir/c3l"
for mb in "$MB_JHF" "$MB_PLM"; do
    changes "$mb" "$MAIN" "$tmpdir/main_changes"
    present_paths "$tmpdir/main_changes" >"$tmpdir/main_paths"
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        scan_file_listeners "$MAIN" "main-after-branch-point" "$p"
    done <"$tmpdir/main_paths"
done >>"$tmpdir/c3l"
if [ -s "$tmpdir/c3l" ]; then
    sort -u "$tmpdir/c3l" >>"$tmpdir/c3"
fi

c3=pass
nfail=$(awk -F '\t' '$1 == "FAIL" { n++ } END { print n + 0 }' "$tmpdir/c3")
nunres=$(awk -F '\t' '$1 == "UNRES" { n++ } END { print n + 0 }' "$tmpdir/c3")
nnote=$(awk -F '\t' '$1 == "NOTE" { n++ } END { print n + 0 }' "$tmpdir/c3")
awk -F '\t' '$1 == "FAIL"  { printf "  FAIL  %s:%s:%s %s\n", $2, $3, $4, $5 }' "$tmpdir/c3"
awk -F '\t' '$1 == "UNRES" { printf "  UNRESOLVED  %s:%s:%s %s\n", $2, $3, $4, $5 }' "$tmpdir/c3"
awk -F '\t' '$1 == "NOTE"  { printf "  note  %s:%s:%s %s\n", $2, $3, $4, $5 }' "$tmpdir/c3"
printf 'listener findings: fail=%s unresolved=%s notes=%s\n' "$nfail" "$nunres" "$nnote"
printf 'policy: 127.0.0.1 (and 127.0.0.0/8) pass; localhost and ::1 pass as loopback notes;\n'
printf '        0.0.0.0, ::, [::], *, empty host, INADDR_ANY and other hosts fail; names that cannot\n'
printf '        be resolved statically are UNRESOLVED and do not pass.\n\n'
if [ "$nfail" != 0 ]; then c3=fail; elif [ "$nunres" != 0 ]; then c3=unresolved; fi

# ===== summary
printf '=== summary ===\n'
if [ "$c1" = pass ]; then
    printf 'Check 1 PASS: jhfix adds/changes no model files, no JS files, no secrets\n'
else
    printf 'Check 1 FAIL: jhfix: model files=%s JS files=%s secret hits=%s\n' "$nm" "$nj" "$nsc"
fi
if [ "$c2" = pass ]; then
    printf 'Check 2 PASS: ports-llm is only additive tokenizer/model scaffolding (three-dot)\n'
else
    printf 'Check 2 FAIL: ports-llm is not only additive tokenizer/model scaffolding (see NOT OK / model / JS / secret lines above)\n'
fi
case $c3 in
    pass) printf 'Check 3 PASS: every resolved listener binds loopback\n' ;;
    fail) printf 'Check 3 FAIL: %s non-loopback listener(s), %s unresolved\n' "$nfail" "$nunres" ;;
    unresolved) printf 'Check 3 UNRESOLVED: %s listener(s) could not be resolved statically; not counted as pass\n' "$nunres" ;;
esac

if [ "$c1" = pass ] && [ "$c2" = pass ] && [ "$c3" = pass ]; then
    printf 'RESULT: PASS\n'
    exit 0
fi
printf 'RESULT: FAIL\n'
exit 1
