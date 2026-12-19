# 2 · The shell: talking to Linux

[← Previous](01-what-is-linux.md) · [Index](README.md) · [Next →](03-filesystem-and-inodes.md)

## Start from zero: terminals, shells and commands

Before graphical desktops, people used computers through a **terminal**: a keyboard and a screen connected to the machine, showing only text. Today the terminal is a program (Terminal on macOS, Windows Terminal, an SSH client), but the idea is the same: you type text, the computer answers with text. Servers in a data centre have no screen at all, so text is how SREs work with them, usually over SSH.

Inside the terminal runs a **shell**. The shell is just a program — usually `bash` — whose job is a simple loop:

1. Print a prompt and wait for you to type a line.
2. Split the line into words and work out which program you mean.
3. Ask the kernel to start that program, connecting its input and output to your terminal.
4. Wait for it to finish, remember whether it succeeded, and go back to step 1.

A **command** is usually nothing more than the name of a program file on disk. When you type `ls`, bash finds the file `/usr/bin/ls` and runs it. A few commands, like `cd`, are built into the shell itself because they must change the shell's own state (its current directory). That is the whole magic: **the shell is a program that starts other programs**.

**Where does bash look for programs?** In the directories listed in the `PATH` variable, in order. If you type `python3`, bash checks `/usr/local/bin/python3`, then `/usr/bin/python3`, and so on. "command not found" means no directory in PATH contains a file with that name.

**Input and output, the key idea.** Every running program starts with three open "channels" provided by the kernel, numbered 0, 1 and 2:

- **0 — standard input (stdin)**: where it reads input from (normally your keyboard).
- **1 — standard output (stdout)**: where it writes normal results (normally your screen).
- **2 — standard error (stderr)**: where it writes error messages (also your screen, but a separate channel).

Because programs only talk to these numbered channels, the shell can secretly reconnect them: to a file (*redirection*), or to another program (*a pipe*). That's why small single-purpose tools can be snapped together like Lego — the "Unix philosophy" that makes the command line so powerful.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

A **terminal** is the window; the **shell** (usually `bash`, sometimes `zsh`) is the program inside it that reads what you type, finds the program, starts it, and shows its output. The prompt `user@host:~$` means: user, machine, current directory (`~` = your home), and `$` = normal user (`#` = root).

## Anatomy of a command

**Anatomy**

```text
$ ls -l -h --sort=size /var/log
  └┬┘ └─┬─┘ └────┬────┘ └───┬───┘
  cmd  short   long option  argument
       flags   (=value)     (what to act on)
# -l -h can be combined as -lh. Options change HOW; arguments say WHAT.
```

How bash finds `ls`: it checks aliases, then functions, then builtins (like `cd`, `echo`), then searches each directory in `$PATH` left to right. `type ls` and `which ls` show what it'll run.

## Moving around

**Navigation**

```bash
$ pwd                 # print working directory: where am I?
$ ls -la              # list all (incl. hidden .files), long format
$ cd /var/log         # absolute path: starts at /
$ cd ..               # parent directory
$ cd -                # previous directory
$ cd                  # home (~)
$ mkdir -p lab/a/b    # create nested dirs
$ touch lab/f.txt     # create empty file / update timestamp
$ cp -r lab lab2 ; mv lab2 lab3 ; rm -r lab3
$ cat f ; less f ; head -n 20 f ; tail -n 50 f ; tail -f /var/log/syslog
```

> [!WARNING]
> **rm has no undo.** `rm -rf "$DIR/"` with an empty `$DIR` becomes `rm -rf /`. Always quote variables and use `${DIR:?}` in scripts so an empty value aborts.

## Getting help (you'll use this in interviews too)

`man ls` opens the manual (press `/` to search, `q` to quit). `ls --help` for a short summary. `man -k keyword` searches all manuals. Man pages have sections: 1 = commands, 2 = syscalls, 3 = library functions, 5 = file formats, 7 = overviews, 8 = admin commands. So `man 2 open` is the syscall, `man 5 passwd` the file format, `man 7 signal` the signal overview.

## Standard streams, redirection, pipes

<p align="center"><img src="assets/02-pipe-between-processes.svg" alt="Pipe between two processes" width="760"></p>

*Figure: A pipe connects A's stdout to B's stdin through a buffer in the kernel (64 KiB by default). Both processes run at the same time; if B is slow, A blocks when the buffer fills. stderr is not piped unless you redirect it.*

> **Animation:** Dashed lines flow from left to right to show bytes streaming from process A, through the kernel pipe buffer, into process B. The red stderr line does not enter the pipe. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

| Syntax | Meaning | Example |
|---|---|---|
| `>` | stdout to file (overwrite) | `ls > list.txt` |
| `>>` | stdout to file (append) | `echo done >> log` |
| `2>` | stderr to file | `find / -name x 2>/dev/null` |
| `> f 2>&1` | both to f (order matters: first point 1 at f, then 2 at wherever 1 points) | `cmd > out.log 2>&1` |
| `&> f` | bash shorthand for both | `cmd &> out.log` |
| `<` | file to stdin | `sort < names` |
| `\|` | pipe stdout to next stdin | `ps aux \| grep nginx` |
| `\| tee f` | show and save | `make \| tee build.log` |
| `<(cmd)` | process substitution: output as a file | `diff <(sort a) <(sort b)` |

**Exit codes.** Every command returns a number: 0 = success, anything else = failure. `echo $?` shows the last one. `a && b` runs b only if a succeeded; `a || b` runs b only if a failed. 126 = not executable, 127 = command not found, 128+N = killed by signal N (137 = 128+9 = SIGKILL, very common with OOM kills; 143 = SIGTERM).

## Quoting and expansion (a frequent source of bugs)

Before running a command, bash *expands* it in this order: braces `{a,b}` → tilde `~` → variables `$X` / command substitution `$(cmd)` / arithmetic `$((1+2))` → word splitting on spaces → globbing `*.log`. Single quotes `'...'` stop all of it. Double quotes `"..."` allow `$` but stop word splitting and globbing — so always write `"$file"`.

**Try it**

```bash
$ f="my file.txt"; touch "$f"
$ ls $f        # ERROR: becomes ls my file.txt (two args)
$ ls "$f"      # correct
$ echo '$HOME' "$HOME" $(date +%F) {1..3}
```

## Jobs, history, environment

`cmd &` runs in background; `jobs`, `fg %1`, `bg`; `Ctrl+Z` suspends (SIGTSTP); `Ctrl+C` interrupts (SIGINT). `nohup cmd &` or `tmux`/`screen` keep work alive after you disconnect. `Ctrl+R` searches history. `env` lists environment variables; `export VAR=x` passes a variable to child processes (a plain `VAR=x` stays in the current shell only).

---

[← Previous](01-what-is-linux.md) · [Index](README.md) · [Next →](03-filesystem-and-inodes.md)
