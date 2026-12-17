// Lane layout of 16x16 cooperative-matrix fragments in wave32.
//
// The driver fixes WMMA_GFX12 when it builds each pipeline, so every
// branch on it folds away and RDNA3 compiles exactly as before.
//
// RDNA3 (gfx11): an A or B fragment holds all 16 k values on every lane,
// repeated in both half-waves, and accumulator element e of lane n holds
// row 2*e+n/16 of column n%16.
// RDNA4 (gfx12): an A or B fragment holds 8 k values, k = e+8*(n/16), and
// accumulator element e of lane n holds row e+8*(n/16) of column n%16.
// diagnostics/coopmat-layout measures both on the installed GPU.
layout(constant_id=7) const uint WMMA_GFX12=0u;

// Elements per lane in a float16 A or B fragment, and the k index of one.
#define WMMA_AB_LEN (WMMA_GFX12!=0u ? 8u : 16u)
#define WMMA_AB_K(i,lane) (WMMA_GFX12!=0u ? (i)+8u*((lane)>>4) : (i))

// Accumulator row of element e.
#define WMMA_ACC_ROW(e,lane) (WMMA_GFX12!=0u ? (e)+8u*((lane)>>4) : 2u*(e)+((lane)>>4))

// Several kernels use only rows 0..7 of an accumulator. On gfx11 they sit in
// elements 0..3 of every lane; on gfx12 in elements 0..7 of lanes 0..15.
#define WMMA_TOP_LEN (WMMA_GFX12!=0u ? 8u : 4u)
#define WMMA_HAS_TOP(lane) (WMMA_GFX12==0u || (lane)<16u)
