# Citron Windows / RDNA4 change summary

## Provenance

This repository preserves the original Citron Git ancestry, rather than importing a ZIP.
The common upstream base is `1dae5ce`. The original Windows/RDNA4 branch and
pre-integration local snapshot are preserved, as is the integration merge
that brought in upstream `kazuho/citron` through `4c3325f`. The GitHub commits
replay the local changes and record their original IDs for reference. Private
project names in comments were generalized for the public copy.
Use `git diff 4c3325f HEAD` for the net upstream difference, or
`git log --first-parent --oneline` to see the focused tuning commits.

## What differs from upstream

The inherited Windows/local baseline contains the RubyInstaller/MSYS2 UCRT build,
RDNA4 cooperative matrix support, model aliases and server prefill batching. The
pre-integration snapshot additionally includes sparse expert placement and
residency following, cache/checkpoint persistence and selective restore,
DFlash2 adaptation, HTTP/tool-call and loop handling, local image support,
telemetry, prompt kernels, and diagnostics. That snapshot was already committed
as one unit; its historical changes were not rewritten or all attributed to
this tuning pass. Upstream changes already incorporated retain their authors.

The later commits separate these retained changes:

1. Warm server startup and stabilize opt-in DFlash2 scheduling after temporary
   residency stalls and transitions between reasoning, tools and prose.
2. Coalesce only contiguous Vulkan sparse page bindings with the same backing
   allocation, and reuse packed sparse-key words within the attention shader.
3. Destroy sparse exchange resources before their Vulkan device; select the
   sparse value scale from an explicitly active lane in both affected shaders.
4. Buffer GGUF header metadata reads and cache exact tokenized fragments with
   a bounded per-server LRU.
5. For a new keyed conversation, borrow only an exact already-checkpointed
   system/tool prefix. Do not copy donor user turns or reuse image token IDs.
6. Reserve Windows VRAM from the DFlash2 GPU arena plus a margin, rather than
   from the draft GGUF's total size.
7. Do not shrink GPU KV residency below the end of the current request while
   reading it in checkpoint segments.
8. Read startup weights in on-disk order without changing their format, values,
   destination offsets, or packing routines.

## Controlled measurements

These are local A/B measurements on a Radeon RX 9060 XT 16 GB, Ryzen 7 5800X3D,
the same Qwen4 35B-A3B IQ3 model, and a 262,144-token window unless noted. They
compare specific changes, **not** a single clean upstream-versus-fork benchmark.
Do not add percentages across workloads.

| Workload | Before → after |
| --- | --- |
| Cold launch with real SSD reads | 20.3–21.0 s → 19.8 s |
| Long-chat prefill, about 167K cached + 11.5K new | 1,453 → 1,481 tok/s (draft reservation A/B) |
| Synthetic fixed-output decode | 176 → 188 tok/s (draft reservation A/B; not live OpenCode) |
| Medium chat switches after a long chat | 113–131 ms less wait on two ~40K requests |
| New keyed chat with the same exact, parked system/tool prefix | 10.00 s → 0.43 s in the tested case |
| Cached small follow-up after the buffered-header/tokenization changes | 115 → 75 ms to first token in the tested case |

The tested releases kept expert following enabled, preserved the model and
precision, and passed exact-response checks, a 166,942-token cached-session
restore, and local vision/tool-call smoke tests. The 256K API boundary and the
GPU attention selector's tested edge cases passed. A/B improvements are not
a guarantee of the same gain in live OpenCode.

The larger 512K test was not deployed: changing only the capacity triggered
host K/V and a large staging buffer, displacing experts and lowering prefill.
The alternative pooled-attention residency, routed/backbone shader layouts, and
other experimental branches without repeatable wins were not installed and
are not part of this source export.

## Wide prefill and long-context attention

Two later, separately reviewable changes are adapted from
[Horrified-dev’s prefill tiling](https://github.com/horrified-dev/citron/commit/7833fdfa97338ed1d6555064150be3dfac4f10d3)
and [Masahito's ordered attention masks](https://github.com/masahitojp/citron/commit/702a66b).
The mask path is used only for prompt selection of up to 65,536 pools with
32- or 64-lane subgroups; other cases use the prior selector. It preserves
pool scores, order, tie handling and the attention budget. These changes do
not alter quantization, context limits, expert following or DFlash2 settings.

RX 9060 XT 16 GB, Qwen4 35B-A3B IQ3_XXS, Q8 DFlash2 drafter, Vulkan,
262,144 context and 4,096 prefill batch. Rates are tokens/s. Stock and
each isolated variant ran twice in counterbalanced order; the combined
column is a single smoke run, not a separately repeated benchmark.

| Workload | Stock | Tiling only | Masks only | Combined smoke |
| --- | ---: | ---: | ---: | ---: |
| 37K fresh prefill | 2,114 | 2,277 | 2,132 | 2,280 |
| 11.5K new, 167K cached | 1,507 | 1,579 | 1,571 | 1,633 |
| 1.1K new, 167K cached | 785 | 841 | 894 | 943 |
| Synthetic fixed-output decode | 202 | 202 | 205 | 204 |

Tested output hashes matched stock; the combined build also passed local
vision and structured tool-call smoke tests. The GPU mask tests matched
the CPU reference, including ties and the full 256K boundary. Long-cache
benchmarks used a copied synthetic fixture with a test-only compatibility
hook. Production keeps its existing cache fingerprint checks; an old
shader build's server cache may need to be rebuilt from the chat history.
The experimental incremental KV save is not included: it cut write volume
but was slower than stock on the measured follow-up.

## Opt-in exact-copy edits

Set CITRON_STOCK_COPY=1 to let greedy DFlash2 skip drafter work on strongly
matching copied text after four full eight-row rounds. It keeps the stock
eight-row verifier, checks every proposed token and leaves the end of the
source to the normal decoder. It stays off for sampled decoding and for
image-token histories. This is separate from the experimental sixteen-row
verifier, which changed a reply ending and is not included.

On the RX 9060 XT / IQ3_XXS, two stock and two shortcut runs produced
identical full replies across four fixtures, including closing prose.
YAML rose from 289.1 to 294.9 tok/s (+2.0%), and an edit with a closing
summary from 263.7 to 267.5 tok/s (+1.4%). The Python rewrite and
ordinary text did not trigger the shortcut.

## Windows memory backpressure

Citron checks available physical RAM before generation on Windows. The
default floor is 2,048 MiB; CITRON_MEMORY_FLOOR_MIB takes an integer MiB
value (0 disables it). Under pressure, Citron can evict an older parked
cache while preserving the active chat, checkpoint state and saved files.
A request still below the floor receives a retryable HTTP 503 rather than
starting inference.

A simulated low-memory HTTP test rejected streaming and non-streaming
requests, evicted only a parked fixture and then resumed the active
fixture with 9,533 of 9,534 prompt tokens cached.

## Local setup

See the project README for Windows build prerequisites and its pinned Git
submodules. The measured profile used 262,144 context, prefill batch 4096,
`CITRON_VRAM_FRACTION=0.90`, and active expert following. VRAM headroom is
hardware-dependent. The machine-specific launcher, model GGUFs, expert profiles,
session caches, logs, backups and generated binaries are not included.
