# Citron for Windows + RDNA4

Upstream keeps other hardware ports in its [wiki](https://github.com/kazuho/citron/wiki)
and the [macOS branch](https://github.com/kazuho/citron/tree/macOS).

A tuned branch of [kazuho/citron](https://github.com/kazuho/citron) for **Windows 11 and a 16 GiB Radeon RX 9060 XT**. The intended workload is a single local coding agent with a long chat. It uses Vulkan, not HIP, and keeps the original model and quantization. It is not a new inference engine or a hardware support guarantee.

**Test setup:** Radeon RX 9060 XT 16 GiB, Ryzen 7 5800X3D, 32 GB DDR4, NVMe SSD, Qwen4-35B-A3B GSQ-RCO IQ3_XXS with its companion Q8_0 lookup shard, and the Q8_0 DFlash2 drafter. Unless noted, runs used a 262,144-token context and a 4,096-token prefill batch. The window is shared by the prompt and the reply.

## What to expect

These are measured local API runs, not live OpenCode numbers or guarantees for other machines. Prefill counts only **new** tokens; cached tokens are listed separately. Counting output is an easy case for the drafter, not a coding-generation estimate.

| Workload | Result on the test PC |
| --- | ---: |
| Cold launch with real SSD reads | **19.8 s**, vs 20.3–21.0 s before file-order loading |
| Fresh prompt, 37,154 input tokens | **~2,089 tok/s** |
| ~34K cached + 11,494 new tokens | **~1,829 tok/s**; ~6.3 s to first token |
| ~167K cached + 11,495 new tokens | **~1,517 tok/s**; ~7.6 s to first token |
| Fixed 256-token synthetic generation | **176 → 188 tok/s** in the draft VRAM reservation A/B |
| Switch from a long chat to a ~40K prompt | **113–131 ms less wait** in two tested cases |
| New chat with an identical checkpointed system/tool prefix | **10.00 s → 0.43 s** in that specific replay |

These rows come from different test cases and A/B changes. Do not add them up or interpret them as a full upstream-versus-fork speed comparison. The retained changes matched tested outputs, restored a 166,942-token cached fixture, and passed local vision and tool-call smoke checks. They do not establish parity for every prompt, driver or model.

### Why 256K is the everyday profile

On the same ~34K-cached follow-up, raising the cap from 256K to 512K moved **531 more experts into RAM**, lowered prefill by about **5.5%**, and added about **0.36 s** before the first token. Above 256K the current allocator moves some attention caches to RAM and reserves a full-size GPU staging buffer for prefill. The 512K experiment was not adopted. Use a larger window only if the task needs the capacity, and remeasure on your own hardware.

## What this branch changes

- **Windows latency:** read model weights in file order, buffer GGUF headers, memoize exact token fragments, and optionally preload the server.
- **VRAM residency:** size the draft reserve from the DFlash2 GPU arena, coalesce compatible sparse page bindings, and avoid giving back KV pages that the same request will need later.
- **Long coding sessions:** reuse an exact checkpointed system/tool prefix across keyed chats without borrowing their user turns or image entries. Tune how DFlash2 reacts to brief residency stalls and reasoning/tool transitions.
- **Stability:** release sparse exchange resources before destroying their Vulkan device; fetch the sparse attention scale from an active subgroup lane.

This work builds on the original engine, [the community RDNA4 work](https://github.com/gdexkarma/citron/tree/community), and the upstream changes integrated through [`4c3325f`](https://github.com/kazuho/citron/commit/4c3325f4d340afb235dcd2149c364047f129916f). The active-lane correction was adapted from the community branch. This branch **does not** merge the [data-parallelism branch](https://github.com/marunsct/citron/tree/data-parallelism) or replace Citron with PolyStrata. It reads the same-model [PolyStrata-style expert profile format](https://github.com/simplexai-labs/PolyStrata/blob/main/docs/models/qwen4.md). No performance ranking of other forks is claimed.

See [commit provenance and measured changes](docs/windows-rdna4-tuning.md), [inherited build and model notes](README.upstream.md), and the [original benchmark suite](benchmark.md).

## Build and start on Windows

Use RubyInstaller with MSYS2 UCRT64, Rake, CMake, Ninja, GNU Make, an OpenMP-capable C/C++ toolchain, Vulkan headers/loader, `glslc`, SPIR-V Tools, Git LFS and `unzip`. Install the Ruby `webrick` gem for HTTP serving. Run the build with the UCRT tools on your PATH.

```powershell
git clone --branch windows-rdna4-review https://github.com/mourdo1-dot/citron.git
cd citron
git submodule update --init --recursive
rake
```

Download the paired [ISTA-DASLab GGUF files](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and place them together under `models`, using the filenames in the [model download notes](README.upstream.md#build). The Q8_0 drafter and optional vision projector are separate files. For the measured expert placement path, supply a **profile for this exact model** as `models/expert-profile.txt` or set `CITRON_EXPERT_PROFILE`. The file is one `layer expert count` record per line. Without a usable profile, Citron can fall back to moving whole layer groups; do not expect the same 256K speed. Model files, learned profiles, launch scripts from the test PC, and cached sessions are not included.

```powershell
$env:CITRON_PRELOAD = '1'
$env:CITRON_DFLASH2_FAST_START = '1'
$env:CITRON_EXPERT_FOLLOWING = 'on'
$env:CITRON_VRAM_FRACTION = '0.90'
New-Item -ItemType Directory -Force sessions | Out-Null
ruby bin/citron --listen 127.0.0.1:8081 --alias citron-256k `
  --model '.\models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf' `
  --draft '.\models\Qwen4-35B-A3B-DFlash2-Q8_0.gguf' `
  --context-size 262144 --prefill-batch 4096 --cache-file '.\sessions\citron-256k.sessions' `
  --langfix --temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 0
```

Set your client's OpenAI-compatible base URL to `http://127.0.0.1:8081/v1` and use the `citron-256k` model ID. The endpoint is deliberately loopback-only and has no authentication. If the driver reports less VRAM, try a lower context or batch before raising the VRAM budget. The 90% setting is the test PC's setting, not a universal recommendation.

The later [prefill-kernel A/B results](docs/windows-rdna4-tuning.md#wide-prefill-and-long-context-attention) cover two additional source commits. Keep old server cache files backed up when changing shader builds; the default compatibility check still applies.

### Width-2 verifier on RDNA4

After rebuilding the shaders, Citron uses two active Wave32s instead of four
waves (two masked) by default for the FFN router/quantization input dispatch
at speculative width 2. Set `$env:CITRON_VERIFY_INPUT2 = '0'` before launching
Citron to use the stock path. Other widths, weights, sampling, target
verification and rollback are unchanged.

On the RX 9060 XT 16 GB test system, scalar and verifier/rollback logit checks
matched exactly. Final-turn decode in two local OpenCode asset reviews went
from 91.6 to 100.7 tok/s and from 97.1 to 99.0 tok/s, respectively. Total job time
went from 17.59 to 16.57 s in one comparison and from 15.64 to 16.29 s in reverse
order. These are exploratory runs, not a guaranteed wall-clock improvement.

### Reproduce a comparison

1. Keep the model shards, draft, driver, expert profile, context and batch fixed. Compare one change at a time; don't run two engines on the GPU at once.
2. Send the same text through `/v1/completions` for fresh prefill; use a fixed seed and `temperature: 0` for output parity. Record input tokens, elapsed time and the returned `timings`.
3. For a cached follow-up, send the same message prefix and `prompt_cache_key`, then append the same new turn. Check the actual cached token count and report first-token wait separately from prefill and decode throughput.
4. For startup, time until `graph and session preload complete`. Separate a physical cold read from a restart with Windows' file cache warm. Report whether a saved session was restored.

Licensed as in the original repository. See [LICENSE](LICENSE).

### Qwen4 prefill mixer barrier

Eligible disjoint Q8 mixer dispatches share one Vulkan barrier by default.
On the RX 9060 XT, fixed-output 90K and 130K tests measured about 0.5%
faster prefill with identical output and cache state. Sampled OpenCode jobs
did not show an overall speedup. Set `CITRON_PREFILL_MIXER_BARRIER=0` to
restore the previous barrier behavior.

### Optional wave32 recurrent verification

Set `CITRON_VERIFY_DELTA_WAVE32=1` to try the separate wave32 verifier and
accepted-prefix commit kernels. If any matching base or workspace shader
is missing, Citron keeps using the existing kernels. The prefill shader,
PLE replay, scheduler, and sampling settings are unchanged. The RX 9060 XT
lab measured a small reduction in verifier time. At width four, the
optional uniform-address shader cut recurrent dispatch time about 2%
(roughly 0.006 ms per verification) versus the original wave32 shader,
without a material change in total verification time. Actual job throughput
depends on speculative acceptance and workload. The one-row commit kernel
reduced accepted-prefix commit latency by about 2–20% in paired microbenchmarks,
depending on the accepted count. This is not a whole-chat speed claim.

### Optional checkpoint thinning

Windows still defaults to the existing 8 GiB prompt-cache budget, with
`--cache-size` and `--cache-ram` accepted. Use `--cache-size 1024` if you
want upstream's 1 GiB budget. Separately, setting `CITRON_CACHE_THIN=1`
keeps fewer old recurrent checkpoints while preserving recent boundaries,
system-prefix pins and protected conversation branches until the normal hard
limits apply. This can save host RAM, but may reread more tokens when editing
far back. It does not change model weights, context capacity, or sampling.
It is not enabled by default.

For `rake test` with Minitest 6, install the `minitest-mock` gem alongside
`minitest`; Minitest 5 includes it. The HTTP server/tests also use `webrick`.
