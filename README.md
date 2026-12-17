**Ports to other hardware, including macOS, are available; see the [wiki](https://github.com/kazuho/citron/wiki).**

# Citron

Citron is a Ruby inference engine designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response). Other RDNA3 cards are supported, provided that they have enough memory.

At commit `595609a`, Citron achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,568.3 | 178.02 | 4,565.9 | 232.34 |
| Python | 4,571.2 | 170.48 | 4,567.3 | 304.16 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

## RDNA4 (RX 9070 XT) support

This fork also runs on RDNA4. RDNA4 lays out cooperative-matrix fragments differently from RDNA3: an A or B fragment holds 8 k values per lane instead of 16 repeated ones, and accumulator element `e` of lane `n` holds row `e+8*(n/16)` instead of `2*e+n/16`. Kernels that fill or read fragments by element therefore produce wrong results on RDNA4 if they assume the RDNA3 layout, without any error. [`shaders/wmma_layout.glsl`](shaders/wmma_layout.glsl) describes both layouts. Specialization constant 7 selects one when each pipeline is built, so the RDNA3 code is unchanged. [`diagnostics/coopmat-layout`](diagnostics/coopmat-layout) measures the layout on the installed GPU.

Citron picks the layout from the device name. Set `CITRON_WMMA=gfx11` or `CITRON_WMMA=gfx12` to override it.

Measured on one RX 9070 XT 16 GB (RADV, Mesa 26.2.4), IQ3_XXS, no drafter, greedy:

| Test | Result |
| --- | --- |
| 21,098-token report, three factual questions | correct with the RDNA4 layout; with the RDNA3 layout the model reads the prompt as noise |
| Prefill, 21,098 tokens | 3,717 tok/s (RDNA3 layout on the same card: 3,832, wrong output) |
| Decode | 166–171 tok/s |
| Peak VRAM, `--context-size 65536` | 15.5 GB of 16.3, no spill to system memory after load |
| Peak VRAM, `--context-size 98304` | 15.9 GB, no spill after load |
| `--context-size 131072` | does not fit: spills to system memory and decode drops to 46 tok/s |

While loading, the driver briefly places about 3 GB in system memory for the upload staging buffer; it is released before the first token. With `--listen` this happens on the first request, when the graph is built.

#### 128K on a 16 GB card

For this model, Citron's automatic prompt batch is 4,096 once the context reaches 32K. That scratch space is what pushes 128K past 16 GB. `--prefill-batch` now also works with `--listen`, and `--prefill-batch 512` fits 128K:

| Setup (RX 9070 XT, IQ3_XXS) | VRAM in use | Prefill | Decode |
| --- | ---: | ---: | ---: |
| 128K, `--prefill-batch 512`, 108,734-token prompt (three codes at start, middle and end, all found) | 15.9 GB | 3,216 tok/s | 165 tok/s |
| 80K, `--prefill-batch 512`, DFlash2 Q8, 70,084-token prompt | 15.9 GB | 3,702 tok/s | 287 tok/s |
| 80K with DFlash2, short prompts | 15.9 GB | — | 373 code / 174 Portuguese prose |

With DFlash2, 96K uses 16.1 GB and leaves no room for anything else on the card; 112K and 128K spill into system memory. The drafter keeps about 0.36 GB of readback buffers in system memory by design. Without the drafter, 8 code tasks × 12 seeded samples passed 86/96 at a mean 170.6 tok/s.

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The chat UI also requires the Ruby `webrick` gem.

From the checkout, build Citron with the following commands:

```sh
git submodule update --init
rake
```

We recommend using the GSQ-RCO models from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Save them with the names below:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Citron also supports [Unsloth's UD-IQ4_XS or UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

## Using Citron

Start the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`. Pass the first shard with `--model`; Citron finds the second shard in the same directory.

```sh
bin/citron --listen --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/).

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `bin/citron --help` for all options.

### DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to the `bin/citron` command to enable DFlash2.

### Images

To accept images, download the [vision projector (903 MB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) and pass its path with `--mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf`. Chat messages can then include images as `image_url` parts with base64 data URLs. Citron encodes each image on the CPU with llama.cpp’s mtmd, which maps the projector (about 0.9 GB) from the file, so the system can reclaim its pages between images.

### Fixing Language Mixtures

Use `--langfix` to reduce unintended language switching in the answer. Citron skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Three-pass Adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. Add `--draft "$draft_gguf"` to use DFlash2 with the three-pass target.

### Contexts Larger Than VRAM

`--context-size` accepts up to the model's 1,048,576 tokens. When the arenas do not fit in VRAM, Citron keeps the K/V caches of the first attention layers in system memory and prints which layers it moved. Decode reads the selected positions of those caches over PCIe; the indexer's pooled keys stay in VRAM. Prefill attention reads a VRAM copy of each moved cache, refilled before the layer. Citron compares the arenas with the driver's VRAM budget, less the VRAM that other programs use, less `CITRON_VRAM_MARGIN_MIB` (default 256). To choose the layers, set `CITRON_HOST_KV=3,7`. To keep every cache in VRAM, set `CITRON_HOST_KV=none`.

On an RX 7900 XTX that also drove the desktop, each moved layer cost about 1.5% of decode speed. A 945,623-token prompt with `--context-size 1048576` moved five layers, prefilled at 2,796 tokens/s and decoded at 163 tokens/s.

### Command-line Mode

Without `--listen`, Citron reads a prompt from stdin and writes its response to stdout.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [wiki](https://github.com/kazuho/citron/wiki).

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.

See the [Windows / RDNA4 tuning summary](docs/windows-rdna4-tuning.md) for fork history, changes, and measured results.
