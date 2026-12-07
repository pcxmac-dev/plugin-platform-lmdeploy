# Changelog

## 0.1.3 (2026-12-07)

O17 follow-ups: the T47 review's L3 (Desktop/planning/logs/2026-12-04/t47/review.md) and the T43 verify3's item 2
(logs/2026-12-05/t43/verify3.md), with the O17 review's fixes (logs/2026-12-07/O17-followups/mcp-lmdeploy/review.md:
findings 1, 3, 4's words and 6).

- **A fallback written just before its log was moved is read** (`server.fell_back`, the T47 review's L3). An
  instance's log past its size is moved aside to a dated name (liminal-libs' `logs.move_aside`) and a new one begun;
  the check read only the live log's end, so a "Fallback to pytorch engine" warning, and the start line before it,
  written just before the move were missed and a server on PyTorch's engine ran on. When the live log was read whole
  (or is not there, a moment after a move) and holds no start line, the log is now read back through the files it was
  moved to (`children.last_lines`, newest first) to the last "liminal: NAME started (pid" line, and a warning after it
  stops the server. A start line in the live log's end is decided from it alone, as before. A live log longer than
  its end read (LOG_TAIL) whose end holds no start line is decided from that end alone, as in 0.1.2, never read back
  (the O17 review's finding 1): its last start is further back in the live log itself, and before liminal-libs 1.115.1
  (the floor, 1.99.0, admits them) `last_lines` went on to the moved file after a cut window, so an earlier run's
  start and fallback at that file's end were taken for this run's and a healthy server was stopped. `LOG_LINES`
  (LOG_TAIL // 2) is the count asked of `last_lines`, so its count never ends a read before its bytes do.
- **What a status draw costs.** A server whose log was moved since its start has no start line in its live log, so
  each status draw and each serving ask lists the log's folder and reads the end of the newest moved file, for each
  running instance, until it is started again (measured in the O17 review: about 1 ms a call, 4 ms beside 2,000
  files, against 0.2 to 0.3 ms). A server whose start line is in its live log's end reads that end alone.
- **Each test's own log folder** (tests/conftest.py's `nothing_outside`: LIMINAL_LOG_DIR = tmp_path/log, pinned by
  LIMINAL_LOG_PINNED=1). On liminal-libs 1.118.0 an instance's log is
  `<log folder>/plugin-lmdeploy/children/<name>.log`, one file for the whole test run: a test read the lines (and now
  would read the moved files) of the tests before it. Now they are the test's alone.
- Tests (test_server.py):
  - `test_each_test_has_its_own_log_folder`;
  - `test_a_fallback_written_just_before_its_log_was_moved_is_read` (the live log begun anew, not there yet, and
    begun anew with 500 lines: the review's finding 3, which fails with `LOG_LINES = 40`);
  - `test_an_earlier_runs_fallback_in_a_moved_file_is_not_this_ones`;
  - `test_the_live_logs_start_line_is_read_without_the_moved_files`;
  - `test_a_cut_live_log_is_decided_from_its_end_alone` (the review's finding 1: `last_lines` is never called for a
    cut live log, an earlier run's fallback in the moved file leaves the server running, a warning in the cut end
    stops it).
- Open (the review's finding 2, rare): moved files are read newest first by the time in their names, so a clock set
  back between two moves can put an earlier run's fallback first and stop a healthy server.

## 0.1.2 (2026-12-05)

Its tests hold on liminal-libs 1.118.0 (the T43 verify's blocking 1, Desktop/planning/logs/2026-12-05/t43/verify.md).
liminal-libs 1.118.0 (T43 of D23) keeps an instance's log under the log folder (`<log folder>/plugin-lmdeploy/
children/`), one per test run, no longer under each test's home. What the plugin does is unchanged; nothing of its own
code changed.

- The tests' stand-in child (conftest's `Kids`) writes at each start the line the library's child writes,
  `liminal: NAME started (pid N)`, as the plugin's fallback check (`fell_back`) reads from the last of them. Without
  it, a test's server read an earlier test's "Fallback to pytorch engine" warning in the same file and was stopped
  (test_a_turbomind_server_is_left_running_by_the_status, after the rest of test_server.py). The tests pass on
  liminal-libs 1.117.0 and 1.118.0.

## 0.1.1 (2026-11-26)

Its lookup at the Hub and the lookups forgotten are asked only from the page too: Liminal's complete review
(Monday-list item 14, findings P2-1 and P3-1) and the user's word of 2026-11-26 for reads made with a key or rights,
"Page-only".

- **`find` is page-only** (`PAGE_ONLY_HOOKS`, no longer in `READ_HOOKS`). It asks huggingface.co about a repository
  named by the asker (`/api/models/<repo>` and its `/treesize/main`), with your Hugging Face token where one is kept.
  Until now any plugin, and any program on this machine through the platform, could make it ask about a model of its
  choosing under your token, with no click.
- **`clear_found` is page-only** too: it empties the lookups the Models tab keeps, a change and a choice of the person
  at the page, and was declared a read.
- Another plugin's ask and an ask that names no one are refused (403) in words before anything is sent, and
  liminal-platform asks its login whether you are at the page (401 otherwise). The Models tab asks both as the page,
  as before. With them every hook of its own says who may ask it.
- The model server's reads and its two services (`serving`, `models_of`) stay as they were.

Tests: a lookup and the lookups forgotten asked by another plugin and by no one are refused, the Hub is not asked and
what is kept stays; the page's lookup is made with the token as a bearer, and its clear_found empties them. They fail
when the two are put back in `READ_HOOKS`. No new requirement.

## 0.1.0 (2026-11-26)

The first release: LMDeploy as the fourth of the platform's top four inference engines (the user, 2026-11-18: "top 4
inference engines, top 4 agentic harnesses (open source)", "both linux and windows compatibility"; 2026-11-25:
LMDeploy, TurboMind only, never the silent PyTorch fallback). A model server on liminal-libs 1.66.0's AI bases
(`ModelServer`, plugin API 2.2), `SECTION = "ai"`, `GROUP = "inference"`, `order = 513`, `ICON = "lmdeploy"`: the
standard interface of a model server, and four hooks of its own for its models. Needs liminal-libs>=1.99.0, whose
model server base asks its changes only from the page.

- **Install, Update, Uninstall** from the page, on Windows x64 and on Linux x86-64 with glibc 2.28 or newer (WSL 2
  included): uv 0.13.8, an environment on uv's CPython 3.12.16, LMDeploy 0.18.0's cp312 wheel and PyTorch 2.11.0's
  torch and torchvision wheels for CUDA 12.8, each fetched file checked against its pinned sha256, then
  `uv pip install --no-build --torch-backend=cu128`, then a windowless check that TurboMind's native module loads; put
  in use only then. The GPU, a driver older than CUDA 12.8 needs (572.61 on Windows, 570.124.06 on Linux) and too
  little room (20 GB) are refused first, in words. Its licence and what is not checked are said before it starts.
- **A server per model**, started offline as a windowless child (or at boot by a scheduled task or a systemd user
  unit): `lmdeploy serve api_server` on the snapshot's folder, on 127.0.0.1, TurboMind on one GPU, cross-origin
  answers narrowed to its own address, no media host, its docs and metrics off, no prompt logged, Ray kept out, its
  caches in the plugin's folder, the platform's own variables kept out. No key on any command line: its servers
  check none (`KEYED = False`), and none is shared beyond this machine from here.
- **TurboMind only**: a model whose config.json names an architecture TurboMind does not serve, a SmoothQuant model,
  or one without a config.json is refused before a start (LMDeploy's command would hand it to its PyTorch engine,
  which holds an unauthenticated loopback port in a second process); a server whose log says it fell back all the same
  is stopped when it is looked at. GPT-OSS is refused until its vocabulary is in the plugin's own folder.
- **Models** on the library's hub.py: looked up at the Hub's API (size, files, licence, gate), downloaded as a
  cancellable job with the environment's hf, listed with each one's architecture and format, deleted.
- **Its page** says what leaves this machine and its one port, what this system lacks, and its eight API cards. Its
  rows say it speaks chat and completions (no Responses API). Its `NEEDS` rows are written in the getattr idiom.
