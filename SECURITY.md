# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub: open the repository
[NoobBandi/CrocInfer](https://github.com/NoobBandi/CrocInfer), go to **Security > Advisories** and
choose **Report a vulnerability** (GitHub private vulnerability reporting). Do not open a public issue
or pull request for a vulnerability before it is fixed.

A useful report contains the affected commit, the command line of `crocinfer-serve` (or the tool), the
request or input that triggers the problem, and what happens (crash, hang, memory corruption, wrong
output). A reproducer that needs no GPU is ideal when the bug is in request handling.

Reports are acknowledged as soon as possible. The fix, and a security advisory where warranted,
follow once the issue is understood.

## Supported versions

Only the `main` branch is supported. There are no release branches; fixes land on `main`.

## Threat model

`crocinfer-serve` is a single-user inference server meant for a local machine.

- It has **no TLS** and serves **one sequence at a time** (further requests queue). It binds
  `127.0.0.1` by default. An optional API key (`CROCINFER_API_KEY`) guards the `/v1` routes; a bypass
  of that check is in scope. Beyond that, it must sit behind a reverse proxy (for example llama-swap
  or nginx) that handles TLS and rate limits. Exposing it directly on a public network is unsupported,
  and the absence of TLS or rate limiting is not a vulnerability.
- **Requests are untrusted input.** Bugs in handling them are in scope: the HTTP layer, JSON
  parsing, the chat rendering, the tokenizer, base64 and image decoding and preprocessing, sampling
  parameters, and the reasoning and tool-call parsers. Memory-safety bugs, crashes, hangs, unbounded
  memory or GPU use from a single request, and ways for request text to inject control tokens are all
  in scope.
- **Weight packs and model checkpoints are trusted input.** They are produced by the operator with
  `crocinfer-pack` from a checkpoint the operator chose. Loading a malicious or corrupted pack or checkpoint
  (`crocinfer-pack`, `crocinfer-serve --packs`, `--model`) is out of scope, as are the files read from the model
  directory (configuration, tokenizer files).
- The command line, environment and build image are under the operator's control and out of scope.
- Model output (what the model says, tool calls it proposes) is not a security boundary of the
  engine; clients that act on tool calls must validate them.
