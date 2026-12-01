---
name: agent-libos-coding-workspace
description: Locate source code by filename glob or grep, read numbered lines at an offset, and make a precise version-checked edit to a unique text fragment in an existing file.
allowed-tools: glob_files grep_files read_file_lines edit_text_file
---
# Locate and edit source code

## Search workflow

1. Use `glob_files` with a filename pattern such as `**/*parser*.py` to find the implementation and nearby tests. Both search tools accept a directory in `path`, relative to the process cwd. Each match is also relative to the process cwd. Pass its path directly to `read_file_lines` or `edit_text_file` while that cwd is current.
2. Use `grep_files` with a nonempty pattern to find a symbol, message or literal in source and tests. Narrow the search directory and include glob early, especially in a monorepo. Grep defaults to case-sensitive literal matches. Set literal to false for a Rust regular expression. Use character classes, groups, alternation and repetition. Look-around and backreferences are unsupported. Each match identifies a file, one-based line, and bounded preview. Read the candidate before choosing an edit.
3. Follow a non-null cursor with the same query to continue. A cursor belongs to its process, cwd and search settings. Each page observes the current workspace. Inspect incomplete and reasons before concluding that a symbol has no other callers. A binary file, expired scan budget or denied subtree can leave part of the search unanswered. Searches follow nested .gitignore rules; an ignored path can still be named explicitly in an authorized file read.

## Read and edit guide

- Use `read_file_lines` with path, one-based start_line and count to read around a match. Each row carries its line number and original line ending unless marked truncated. Use next_line for another page. The SHA-256 covers the entire file, including bytes outside the window. A long file can be inspected near its end while only a few lines enter model context. Binary files and files larger than the Host read ceiling give an explicit error.
- Use `edit_text_file` with path, the current expected_content_sha256, a unique old_text copied without line numbers, and its exact new_text. Include enough adjacent text to identify the change uniquely. Keep existing line endings and indentation in both strings. An empty new_text removes just the matched characters. Read the local diff and use the returned digest for a later change in the same file. Each file in a multi-file task has its own baseline. To create a missing file, activate workspace editing and use write_text_file with expected_content_sha256 set to missing.

## Verification and failure recovery

Choose verification in this order: the user's explicit command, the AGENTS.md guidance applicable to that file, then the nearest existing project test configuration or script. For a reproducible defect observe the failing check, edit source and regression coverage, rerun after the last edit, and inspect the command's actual exit code and output. Use the command execution Skill. A failed test identifies a new input to investigate. If verification is unavailable, report what you inspected and the blocker.

On an ambiguous match or stale digest, read the current window again and reconcile with intervening work. A denied read or write requires appropriate process authority. Stop when the provider cannot establish a conditional write. Respect separate deletion and command approvals. A completed command call carries an exit code; report nonzero, timeout, truncation or an unknown effect explicitly. Before claiming the fix works, check that the passing verification followed the latest source or test edit.

At exit, use the recorded command_verification entries to identify the check that followed the last edit. Report the observed return code and any failing test. The terminal records the opening request as both the goal and an acknowledged message. If the review asks for that message and its text is missing, use the supplied read_process_messages arguments with include_acked=true. Submit the review token and evidence in the shape returned by process_exit.
