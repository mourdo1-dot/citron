const uint IQ1_Q3=9, Q2=10, Q5=11;
const uint F16_PLANES=15, BF16_RAW=16;
const uint F16=1, IQ2=2, IQ3_XXS=3, IQ3_S=4, I8=5, Q4=6;

uint negate_bytes(uint v,uint signs) {
    uint sign=((signs&15)*0x00204081u)&0x01010101u;
    return (v^(sign*255))+sign;
}

uvec2 grid_octet(uint format,uint header,uint signs,uint lo,uint hi,uint j) {
    bool iq3=format==IQ3_S || format==IQ3_XXS;
    uint extra=(header>>(24+2*j))&3, a,b;
    if(iq3) {
        uint pair=((j<2 ? lo : hi)>>(16*(j%2)))&65535;
        uint table=p.tables+(format==IQ3_S ? 512 : 1024);
        a=w[table+(pair&255)+((extra&1)<<8)];
        b=w[table+(pair>>8)+((extra&2)<<7)];
    } else {
        uint table=p.tables+(format==7 ? 3328 : format==8 ? 1280 : 0);
        uint code=((lo>>(8*j))&255)|(extra<<8);
        a=w[table+2*code]; b=w[table+2*code+1];
    }
    uint mask=signs>>(8*j);
    return uvec2(negate_bytes(a,mask),negate_bytes(b,mask>>4));
}

float grid_values(uint format,uint header,uint signs,uint lo,uint hi,uint q,float scale) {
    int s0=0,s1=0;
    for(uint j=0;j<4;j++) {
        uvec2 pair=grid_octet(format,header,signs,lo,hi,j);
        int v=dotPacked4x8EXT(int(pair.x),int(w[q+1+2*j]))+
              dotPacked4x8EXT(int(pair.y),int(w[q+2+2*j]));
        if(j<2) s0+=v; else s1+=v;
    }
    float d=unpackHalf2x16(header).x*scale;
    uint sc=(header>>16)&15;
    if(format==IQ3_S) return d*float(1+2*sc)*float(s0+s1);
    if(format==IQ3_XXS) return d*(0.5+float(sc))*0.5*float(s0+s1);
    return d*0.25*dot(vec2(s0,s1),vec2(sc,(header>>20)&15)+0.5);
}

float grid_dot(uint weight,uint format,uint tile,uint lane,uint q,float scale) {
    bool iq3=format==IQ3_S || format==IQ3_XXS;
    uint base=weight+tile*(iq3 ? 128 : 96)+lane;
    uint header=w[base], signs=w[base+32],lo=w[base+64], hi=iq3 ? w[base+96] : 0;
    return grid_values(format,header,signs,lo,hi,q,scale);
}

#include "compact_dot.glsl"

uint xbase;
float block_dot(uint weight,uint format,uint row,uint col,uint lane,uint tile,uint q,float scale) {
    if(format>=32) return compact_dot(weight,format-32,tile*32+lane,q,scale);
    if(format==BF16_RAW) {
        precise float sum=0;
        uint start=weight+(row*p.cols+col)/2;
        for(uint j=0;j<16;j++) {
            uint word=w[start+j];
            vec2 a=uintBitsToFloat(uvec2(word<<16,word&0xffff0000u));
            vec2 b=uintBitsToFloat(uvec2(w[xbase+col+2*j],w[xbase+col+2*j+1]));
            precise float d=fma(a.y,b.y,a.x*b.x);
            sum+=d;
        }
        return sum;
    }
    if(format==F16 || format==F16_PLANES) {
        uint block=row*(p.cols/32)+col/32;
        uint base=weight+(format==F16 ? block*16 : block/32*512+block%32);
        uint stride=format==F16 ? 1 : 32;
        precise float sum=0;
        for(uint j=0;j<16;j++) {
            vec2 a=unpackHalf2x16(w[base+j*stride]);
            vec2 b=uintBitsToFloat(uvec2(w[xbase+col+2*j],w[xbase+col+2*j+1]));
            precise float d=fma(a.y,b.y,a.x*b.x);
            sum+=d;
        }
        return sum;
    }
    if(format==Q2) {
        uint base=weight+tile*128+lane;
        float result=0;
        for(uint h=0;h<2;h++) {
            uint codes=w[base+32*(2+h)];
            int sum=0, xsum=0;
            for(uint j=0;j<4;j++) {
                int x=int(w[q+1+4*h+j]);
                sum+=dotPacked4x8EXT(int((codes>>(2*j))&0x03030303u),x);
                xsum+=dotPacked4x8EXT(0x01010101,x);
            }
            result+=dot(unpackHalf2x16(w[base+32*h]),vec2(sum,xsum));
        }
        return result*scale;
    }
    if(format!=Q4 && format!=I8 && format!=IQ1_Q3 && format!=Q5) return grid_dot(weight,format,tile,lane,q,scale);
    uint stride=format!=Q4 ? 9 : 5;
    uint base=weight+tile*(32*stride)+lane;
    uint header=w[base];
    int s0=0,s1=0;
    for(uint j=0;j<4;j++) {
        uint lo,hi;
        if(format!=Q4) {
            lo=w[base+32*(1+2*j)];
            hi=w[base+32*(2+2*j)];
        } else {
            uint packed=w[base+32*(1+j)];
            lo=packed&0x0f0f0f0fu; hi=(packed>>4)&0x0f0f0f0fu;

        }
        int v=dotPacked4x8EXT(int(lo),int(w[q+1+2*j]))+dotPacked4x8EXT(int(hi),int(w[q+2+2*j]));
        if(j<2) s0+=v; else s1+=v;
    }

    if(format==IQ1_Q3) return scale*dot(unpackHalf2x16(header),vec2(s0,s1));
    if(format==Q4 || format==Q5) return scale*dot(unpackHalf2x16(header),vec2(s0+s1,int(w[q+9])));
    return scale*uintBitsToFloat(header)*float(s0+s1);
}
