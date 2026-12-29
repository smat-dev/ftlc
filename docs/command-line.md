# Command line

```sh
ftlc [options] <file.c|file.cpp|file.o>...
ftlc run [options] <file> [args]...      # several files: ftlc run <files>... -- [args]...
ftlc upgrade [<version>] [--check] [--force]
ftlc help [<topic>]
```

Options follow GCC's spelling, so most build systems work with `CC=ftlc CXX=ftlc`. `ftlc help all` lists the main
ones.

## Output

```sh
ftlc -o app main.c util.c   # a static executable (default name: a.out)
ftlc -pie -o app main.c     # Linux: a static PIE, loaded at a random address
ftlc -c util.c              # an object, for a later ftlc link only
ftlc -S main.c              # writes main.s, an assembly listing for reading (needs objdump)
ftlc -E main.c              # preprocess only
ftlc -MD -MF dep.d main.c   # make dependencies (also -MMD -MT -MP)
```

`-lm`, `-lpthread`, `-lstdc++` need nothing; any other library: add its sources.

An object file (`-c`) and an archive of them hold the source text, absolute paths and the `-D` definitions:
treat them as source; only `ftlc` can link them. To share a program without its source, ship the linked executable.

## Speed

```sh
ftlc main.c                 # optimized: -O3 is the default
ftlc -O0 main.c             # no optimization; -g alone also picks -O0
ftlc -Os main.c             # smaller code
ftlc -j 8 main.c            # threads (default: one per core)
ftlc --cache main.c         # reuse unchanged compiles (FTLC_CACHE=1: always)
ftlc --pgo-train='{exe} input.txt' main.c   # profile-guided, in one step
ftlc --diff-opt main.c      # run at -O0 and -O3 and compare the output
ftlc --facts=facts.json main.c   # what the optimizer did, as JSON
```

On Linux, `ftlc --shards=4 -j4 *.cpp` runs up to four single-threaded C++ frontend workers and merges their IR
before whole-program optimization. An explicit `--shards=N` is capped by the input count and can exceed
`-j`. More workers can use more memory. The default `--shards=auto` selects up to
`min(jobs, physical cores, 16, floor(inputs / 8))` workers, staying in unity for single jobs, fewer than 24
inputs, less than 512 KiB of input source or partitions that do not cut estimated frontend work by at least a
third. The physical core limit uses the Linux CPU affinity mask and is omitted if topology is unavailable.
`--shards=1` forces unity. The command line overrides `FTLC_SHARDS`.

The following use the unity frontend even with an explicit worker count.

- C or mixed-language inputs, archives, compilation to objects, preprocessing, syntax checks, assembly or
  IR output, debug information, dependency generation (including `-MD`), reactors and exports
- Plugins, `--facts`, source fixes, `-Wperf`, explicit `-Wodr`, `-Wunused-function` and requested caching
  (`--cache`, `--cache=on` or `FTLC_CACHE=1`)
- Custom allocators and allocation operators, function aliases, member function pointer conversions between
  base and derived classes, custom sections, `musttail` calls, deferred assembly diagnostics and ambiguous
  union initializers

If a worker discovers one of these conditions, the driver retries in unity. A worker error takes precedence
over a request to retry in unity. Automatic mode also retries in unity if it cannot create worker files
or processes. With workers, `--time` and `--time=json` report
partitioning and worker time as `shard_fork`, IR merging as `shard_merge` and profile processing as `profile`.

On Linux, `FTLC_UNIT_JOBS=4 ftlc -j8 -c a.c b.c c.c d.c` compiles up to four of the sources at once (largest
first), each with its share of the threads (here two); `-fsyntax-only` too. The default is one source at a time.
Diagnostics show in the order the command names the sources, and the exit status is the worst. Each source
compiling at once takes its own memory. A command that writes other files (`-o` with `-c`, `-MD`, `--fix`,
`--plugin-out`), reads standard input or names one object twice (`a/x.c b/x.c`) compiles one source at a time.

`-g` adds debug information. On x86-64 Linux at `-O0`, gdb stops at a function or a `file:line`, `bt` shows
names and lines, and locals, arguments and class members print; library types such as `std::string` show their
raw fields.

`--facts=<file>` writes one JSON object, `{"ftlc_facts": 1, "opt": 3, "functions": [...]}`, with an entry for
each function in the program: its `name`, where it is defined (`at`, as `file:line`), its size before and after
optimization (`ir_before`, `ir_after`) and in machine code (`code_bytes`), the calls it inlined (`inlined`), the
calls left and why each was not inlined (`calls`, e.g. `"callee too large (76 > 60 IR instructions)"`), its loops
and whether each was vectorized, or why not (`loops`), and whether it may throw, allocate or make a system call
(`may_throw`, `allocates`, `syscall`: `null`, or the call or instruction that does). `runtime` is `true` for the
standard library's own functions. The program is the same as without `--facts`. The file is written at the link:
with `-c` there is nothing to write.

## Language and target

```sh
ftlc -std=c17 main.c                    # C standard (default gnu23)
ftlc -std=c++26 main.cpp                # C++ is C++23; c++26 adds contracts
ftlc -I inc -D NAME=1 main.c            # headers from inc; define NAME as 1
ftlc -march=x86-64 main.c               # any x86-64 CPU (default: haswell)
ftlc -fsanitize=undefined main.c        # check for undefined behavior at run time
```

## Warnings and diagnostics

```sh
ftlc -Wall -Wextra main.c       # more warnings
ftlc -Wno-sign-compare main.c   # one warning off, by the [-W...] name it prints
ftlc -Werror main.c             # warnings as errors
ftlc --fix main.c               # apply the suggested fixes, build nothing (--fix-dry-run: a diff)
ftlc --diagnostics-format=json main.c   # one JSON object per diagnostic
```

See [diagnostics](diagnostics.md).

## Other commands

```sh
ftlc upgrade                    # install the newest release (x86-64 or arm64 Linux, macOS on Apple silicon)
ftlc upgrade --check            # only say whether there is one
```

`ftlc upgrade <version>` installs that release, newer or older. `--force` reinstalls this version, or installs
the latest release when it is older than this one.
