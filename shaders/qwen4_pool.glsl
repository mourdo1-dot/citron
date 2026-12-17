// Normalize the mean of a four-key pool, rotate it to the (t, h, w) position
// of its first member (rp, see rope_norm), and store it in slot pos/4.
void write_pool(float ss,uint pos,uvec3 rp,uint dest,uint norm,uint eps,uint rope,uint freq) {
    precise float inv=inversesqrt(sum64(ss)/128.0+uintBitsToFloat(eps));
    for(uint i=lane;i<128;i+=64) { precise float d=pooled_dims[i]*(inv*readf(norm+i)); pooled_dims[i]=d; }
    barrier();
    precise vec2 r;
    for(uint j=0;j<2;j++) {
        uint i=2*lane+j;
        r[j]=pooled_dims[i];
        if(i<rope) {
            uint pair=i%(rope/2), other=i<rope/2 ? i+rope/2 : i-rope/2;
            precise float angle=float(rp[pair%3])*pow(uintBitsToFloat(freq),-2.0*float(pair)/float(rope));
            r[j]=r[j]*cos(angle)+(i<rope/2 ? -1 : 1)*pooled_dims[other]*sin(angle);
        }
    }
    w[dest+pos/4*64+lane]=packHalf2x16(r);
}
