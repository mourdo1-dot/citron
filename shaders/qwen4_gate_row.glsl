float project_row(uint gate,uint up,uint row,uint lane,bool shared_expert) {
    precise vec2 sum=vec2(0);
    for(uint block=lane;block<64;block+=32) {
        uint index=row*64+block, q=p.quantized+10*(gl_WorkGroupID.y*64+block);
        float scale=uintBitsToFloat(w[q]);
        if(shared_expert) {
            sum.x+=block_dot(gate,shared_format,row,32*block,index%32,index/32,q,scale);
            sum.y+=block_dot(up,shared_format,row,32*block,index%32,index/32,q,scale);
        } else {
            sum.x+=block_dot(gate,routed_format,row,32*block,index%32,index/32,q,scale);
            sum.y+=block_dot(up,routed_format,row,32*block,index%32,index/32,q,scale);
        }
    }
    precise vec2 total=subgroupClusteredAdd(sum,32);
    precise float outv=(total.x/(1.0+exp(-total.x)))*total.y;
    return outv;
}
