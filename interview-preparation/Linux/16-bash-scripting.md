# 16 · Bash scripting for SREs

[← Previous](15-troubleshooting-methodology.md) · [Index](README.md) · [Next →](17-security.md)

## Start from zero: what a shell script is

A **shell script** is a text file containing the same commands you'd type, run one after another. It's how SREs automate repetitive work: checks, cleanups, deploy steps, data collection across hosts.

1. The first line, `#!/usr/bin/env bash`, is the **shebang**. When you run `./script.sh`, the kernel reads those first two bytes (`#!`) and runs the named interpreter with your file as its argument.
2. The file needs execute permission (`chmod +x script.sh`), or you run it explicitly with `bash script.sh`.
3. The script runs in a **new, non-interactive bash process**: it doesn't read your `.bashrc`, and variables it sets disappear when it ends (unless you `source` it instead).

**Three facts behind most script bugs:** (1) every variable is a **string**, and unquoted variables get split on spaces and expanded as wildcards; (2) every command returns an **exit status** (0 = success), but bash carries on after failures unless told otherwise (`set -e`); (3) a pipeline's status is only its *last* command's unless `set -o pipefail`. The template in this chapter exists to neutralise exactly these three traps.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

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
