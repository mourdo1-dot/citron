#ifndef SUM64_TYPE
#define SUM64_TYPE float
#endif
SUM64_TYPE sum64(SUM64_TYPE x) {
#ifdef QWEN4
    // Match the shared-memory reduction tree, including the first pair 32
    // lanes apart. RADV can schedule the 64 invocations in one or two waves.
    if(gl_SubgroupSize>=32) {
        if(gl_SubgroupSize==32) {
            scratch[lane]=x;
            barrier();
            precise SUM64_TYPE s32=scratch[lane%32]+scratch[32+lane%32];
            x=s32;
            barrier();
        } else {
            precise SUM64_TYPE s32=x+subgroupShuffleXor(x,32);
            x=s32;
        }
        precise SUM64_TYPE s16=x+subgroupShuffleXor(x,16);
        precise SUM64_TYPE s8=s16+subgroupShuffleXor(s16,8);
        precise SUM64_TYPE s4=s8+subgroupShuffleXor(s8,4);
        precise SUM64_TYPE s2=s4+subgroupShuffleXor(s4,2);
        precise SUM64_TYPE s1=s2+subgroupShuffleXor(s2,1);
        return s1;
    }
#endif
    scratch[lane] = x;
    barrier();
    for (uint s=32; s>0; s/=2) {
        if (lane<s) scratch[lane] += scratch[lane+s];
        barrier();
    }
    SUM64_TYPE total = scratch[0];
    barrier();
    return total;
}
