# 5 · Text tools: the SRE's daily kit

[← Previous](04-permissions.md) · [Index](README.md) · [Next →](06-users-groups-sudo.md)

## Start from zero: text streams and patterns

Almost everything an SRE reads is **text**: logs, configuration files, command output, `/proc`. A text file is simply a sequence of lines separated by newline characters. The tools in this chapter each do one thing to a stream of lines — keep some lines (grep), change some text (sed), pick columns and calculate (awk), sort them (sort), count them (uniq, wc) — and you chain them with pipes. Learning them means you can answer questions like "which IP caused most of the errors in the last hour?" in seconds, on any machine, without installing anything.

### Regular expressions in five minutes

A **regular expression** (regex) is a pattern that describes text. grep, sed and awk all use them.

| Pattern | Matches | Example |
|---|---|---|
| `abc` | The literal text abc | `grep timeout` |
| `.` | Any single character | `h.t` matches hat, hot, h9t |
| `*` | Previous item 0 or more times | `ab*c` matches ac, abc, abbbc |
| `+`, `?` | 1 or more / 0 or 1 times (extended regex: `grep -E`) | `[0-9]+` = a number |
| `[abc]`, `[0-9]`, `[^0-9]` | One character from a set / range / NOT in the set | `5[0-9][0-9]` = any 5xx status |
| `^`, `$` | Start / end of line | `^#` = comment lines, `^$` = empty lines |
| `{n,m}` | Between n and m repetitions | `[0-9]{1,3}` |
| `a\|b`, `( )` | Either / grouping | `(GET\|POST) /api` |
| `\.` | A literal dot (escape a special character) | `10\.0\.0\.1` |

Remember to quote patterns in single quotes (`grep -E '5[0-9]{2}'`) so the shell doesn't interpret `*`, `$` or `|` before grep sees them.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

Logs, configs and `/proc` are text. Being fast with these tools is tested directly ("count the 5xx per endpoint from this access log") and indirectly (everything else).

## grep: find lines

**grep**

```bash
$ grep -i "error" app.log            # case-insensitive
$ grep -v DEBUG app.log              # invert: lines NOT matching
$ grep -c 500 access.log             # count matching lines
$ grep -n -C3 "panic" app.log        # line numbers, 3 lines context
$ grep -rl "db_host" /etc/           # recursive, list file names only
$ grep -E "5[0-9]{2} " access.log    # extended regex
$ grep -o 'user=[a-z]*' app.log | sort | uniq -c | sort -rn | head
```

## awk: columns and arithmetic

awk splits each line into fields `$1, $2, …` (whitespace by default; `-F:` for colon). `$0` is the whole line, `NR` the line number, `NF` the number of fields.

**A typical nginx access log line**

```text
10.2.3.4 - - [19/Dec/2026:10:01:22 +0000] "GET /api/orders HTTP/1.1" 503 512 "-" "curl/8.5" 0.231
$1=IP  $4=[time  $6="GET  $7=/api/orders  $9=status  $10=bytes  $NF=request_time
```

**Log analysis you'll be asked to do live**

```bash
# Top 10 client IPs
$ awk '{print $1}' access.log | sort | uniq -c | sort -rn | head
# Count by status code
$ awk '{c[$9]++} END{for(s in c) print s, c[s]}' access.log | sort
# 5xx per endpoint
$ awk '$9 ~ /^5/ {c[$7]++} END{for(u in c) print c[u], u}' access.log | sort -rn | head
# Average and max latency (last field)
$ awk '{s+=$NF; if($NF>m)m=$NF} END{printf "avg=%.3f max=%.3f n=%d\n", s/NR, m, NR}' access.log
# Requests per minute (slice the timestamp)
$ awk '{print substr($4,2,17)}' access.log | uniq -c
# Users with a login shell
$ awk -F: '$7 !~ /nologin|false/ {print $1, $7}' /etc/passwd
```

## sed: stream edits

**sed**

```bash
$ sed 's/foo/bar/g' f            # replace all on each line, print result
$ sed -i.bak 's/^Port 22/Port 2222/' /etc/ssh/sshd_config  # in place, keep backup
$ sed -n '100,120p' big.log      # print lines 100-120
$ sed '/^#/d;/^$/d' nginx.conf   # drop comments and blank lines
```

## sort, uniq, cut, tr, wc, xargs

`uniq` only collapses *adjacent* duplicates, so always `sort` first. `sort -n` numeric, `-h` human sizes (1K, 2G), `-k2` by 2nd column, `-t,` delimiter. `cut -d: -f1` picks fields. `tr 'a-z' 'A-Z'` translates characters. `wc -l` counts lines. `xargs` turns stdin into arguments: `find . -name '*.tmp' -print0 | xargs -0 rm` (`-print0`/`-0` handle spaces in names; `-P8` runs 8 in parallel).

## find

**find**

```bash
$ find /var/log -name "*.gz" -mtime +7 -delete       # older than 7 days
$ find / -xdev -type f -size +500M 2>/dev/null       # big files on this FS only
$ find /srv -user nobody -perm -o+w                 # world-writable files owned by nobody
$ find . -type f -newer /tmp/marker                  # changed since marker
$ find . -name "*.conf" -exec grep -l timeout {} +   # + batches args (faster than \;)
```

> [!IMPORTANT]
> **Interview check — chapter 5**
>
> **Q: Find the 10 largest directories under /var.** `sudo du -xh --max-depth=1 /var 2>/dev/null | sort -rh | head`. `-x` stays on one filesystem; `sort -h` understands K/M/G. Drill in level by level. `ncdu` is interactive if installed.
>
> **Q: Why does `cat file | grep x` get criticised?** Extra process and pipe ("useless use of cat"); `grep x file` does the same. Minor, but interviewers notice clean habits.

---

[← Previous](04-permissions.md) · [Index](README.md) · [Next →](06-users-groups-sudo.md)
