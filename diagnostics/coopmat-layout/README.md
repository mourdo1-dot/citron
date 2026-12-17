# Cooperative-matrix layout probe

Reports which matrix element each lane holds in a 16x16 cooperative matrix
in wave32, for float16 A and B operands and float32 and int32 accumulators,
and checks the result against the two layouts in `shaders/wmma_layout.glsl`.

```sh
make -C diagnostics/coopmat-layout          # summary
PROBE_VERBOSE=1 make -C diagnostics/coopmat-layout   # every lane
```

Measured on an RX 9070 XT (RADV GFX1201, Mesa 26.2.4):

```
fragment               elements  gfx11  gfx12
A float16                     8  -      match
B float16                     8  -      match
accumulator float32           8  -      match
accumulator int32             8  -      match
layout: gfx12 (RDNA4)
```

If your card reports `UNKNOWN`, please open an issue with the verbose output.
