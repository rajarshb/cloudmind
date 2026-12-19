# 16 · Bash scripting for SREs

[← Previous](15-troubleshooting-methodology.md) · [Index](README.md) · [Next →](17-security.md)

You'll be asked to write a small script live: parse a log, check a fleet, rotate files, retry a command. What gets graded: correctness, safety, readability, error handling.

**A production-quality template**

```bash
#!/usr/bin/env bash
set -Eeuo pipefail          # -e exit on error, -u unset var is error, -o pipefail: a pipe fails if ANY part fails, -E traps inherit
IFS=$'\n\t'                 # safer word splitting

readonly LOG_DIR="${1:?usage: $0 <log_dir> [days]}"   # required arg, abort with message if missing
readonly DAYS="${2:-7}"                               # optional with default
readonly LOCK=/run/lock/cleanup.lock

log()  { printf '%s [%s] %s\n' "$(date -Is)" "$1" "${*:2}" >&2; }
die()  { log ERROR "$@"; exit 1; }
cleanup() { rm -f "$tmp"; }
trap cleanup EXIT                                     # always runs, even on error
trap 'die "failed at line $LINENO: $BASH_COMMAND"' ERR

exec 9>"$LOCK"; flock -n 9 || die "already running"   # prevent overlapping cron runs
tmp=$(mktemp)
[[ -d "$LOG_DIR" ]] || die "no such dir: $LOG_DIR"

retry() {                                              # retry with exponential backoff
  local n=0 max=5 delay=1
  until "$@"; do
    (( ++n >= max )) && return 1
    log WARN "retry $n/$max: $*"; sleep "$delay"; delay=$(( delay * 2 ))
  done
}

count=0
while IFS= read -r -d '' f; do                         # NUL-safe loop over find results
  log INFO "deleting $f"; rm -f -- "$f"; (( ++count ))
done < <(find "$LOG_DIR" -type f -name '*.gz' -mtime +"$DAYS" -print0)

retry curl -fsS -m 5 http://localhost:8080/health >/dev/null || die "health check failed"
log INFO "removed $count files"
```

## Syntax you must know cold

| Construct | Example | Note |
|---|---|---|
| Test | `[[ -f $f && $n -gt 3 ]]` | `-f` file, `-d` dir, `-z` empty, `-n` non-empty, `==`, `=~` regex; prefer `[[ ]]` over `[ ]` |
| Arithmetic | `(( n > 3 ))`, `$(( a * b ))` | Integers only; use `bc`/`awk` for floats |
| Loops | `for h in web{01..10}; do …; done` | `while read -r line; do …; done < file` |
| Case | `case "$1" in start) …;; stop) …;; *) usage;; esac` | Clean argument handling |
| Arrays | `hosts=(a b c); for h in "${hosts[@]}"` | `${#hosts[@]}` length; associative: `declare -A m` |
| Parameter expansion | `${f%.log}` `${f##*/}` `${v:-def}` `${v//a/b}` | Strip suffix, basename, default, replace — no subprocess |
| Functions | `f() { local x=$1; …; return 0; }` | Always `local` vars |
| Parallel | `xargs -P 20 -I{} ssh {} uptime < hosts` | Or GNU `parallel` |

> [!TIP]
> Run `shellcheck script.sh` on everything; it catches unquoted variables and most subtle bugs. Beyond ~100 lines or when you need data structures, say you'd switch to Python or Go — interviewers like that judgment.

## cron and timers

Crontab fields: `minute hour day-of-month month day-of-week command`. `*/5 * * * *` = every 5 minutes; `0 2 * * 1-5` = 02:00 on weekdays. Cron runs with a tiny environment (PATH=/usr/bin:/bin) and mails or discards output — always use absolute paths and redirect logs. systemd timers add logging, dependencies and `Persistent=true` (run missed jobs after downtime).

---

[← Previous](15-troubleshooting-methodology.md) · [Index](README.md) · [Next →](17-security.md)
