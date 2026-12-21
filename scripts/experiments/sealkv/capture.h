// Diagnostic-only tap. Synchronous copies are intentional: never use this build for timing.
// One sequence, D=256, GQA8, QSA pages of four. Record only the selected 16-token groups.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <memory>
#include <vector>
#include "rad_device.h"

namespace rad {
namespace seallab {
struct Selection {
    int *pages = nullptr, *last = nullptr, *pos = nullptr;
    int pitch = 0;
    std::unordered_map<void *,int> layers;
    std::unordered_map<uint64_t,bool> done;
};

extern "C" int seal_launch(void *, int, int, int, int, int, const uint16_t*, const int*,
                           const int*, const int*, uint16_t*, int*, int*, uint8_t*, uint8_t*);
struct Overlay {
    RadArgs args;
    RadTensor tensors[16];
};

struct Workspace {
    uint8_t *ptr = nullptr;
    ~Workspace() { if(ptr) rad_dev_free(ptr,RAD_MEM_DEVICE); }
};

extern "C" int seal_gather_trace(void *,const uint16_t *,const int *,const int *,int,int,uint16_t *);

// QBT1 stores an entire step. Keep both physical tables and logical group ids so
// a replay can reconstruct fragmentation without depending on this allocator.
static int batch_trace(const char *root, Selection &s, const RadArgs &a, RadStream stream,
                       int rank, int layer, int len, int rows) {
    if (layer!=0 && layer!=5 && layer!=9 && layer!=10) return RAD_OK;
    const int targets[]={2048,8192,65536,131072,524288,1046528,1048256};
    bool take=false;
    for (int v:targets) if (len==v || (v==1048256 && len>v && len<=v+4)) take=true;
    if (!take) return RAD_OK;
    const auto *t=a.t;
    const int np=(len+3)/4, pitch=513;
    if (np>s.pitch || rows<1 || rows>2048 || t[0].stride[0]!=2048 ||
        t[1].stride[0]!=2048 || t[2].stride[0]!=pitch || t[3].stride[0]!=1 ||
        t[1].dtype!=RAD_BF16 || t[0].dtype!=RAD_BF16) return RAD_E_STATE;
    auto copy=[&](void *dst,const void *src,size_t bytes) {
        return rad_memcpy_async(dst,src,bytes,stream)>=0 && rad_stream_sync(stream)>=0;
    };
    std::vector<int> table(np),used(rows),sel(rows*pitch),pos(rows);
    std::vector<uint16_t> query(rows*2048);
    if (!copy(table.data(),s.pages,np*4) || !copy(sel.data(),t[2].data,sel.size()*4) ||
        !copy(pos.data(),s.pos+1-rows,rows*4) || !copy(used.data(),t[3].data,rows*4) ||
        !copy(query.data(),t[0].data,query.size()*2)) return RAD_E_STATE;
    // A speculative draft step may use padded or repeated positions. QBT1
    // describes strictly consecutive queries only. Do not serialize padding.
    if (rows<=8) {
        for(int r=0;r<rows;++r) {
            if(pos[r]!=len-rows+r || used[r]<1 || used[r]>pos[r]+1) {
                std::fprintf(stderr,"skip padded QBT1 rank=%d layer=%d pos=%d len=%d r=%d/%d used=%d\n",
                             rank,layer,pos[r],len,r,rows,used[r]);
                return RAD_OK;
            }
        }
    }
    std::vector<int> inv(t[1].shape[0],-1), chosen((np+3)/4), groups;
    for (int p=0;p<np;++p) {
        if (table[p]<0 || size_t(table[p])>=inv.size() || inv[table[p]]!=-1) return RAD_E_STATE;
        inv[table[p]]=p;
    }
    for (int r=0;r<rows;++r) {
        int count=(used[r]+3)/4;
        if (pos[r]!=len-rows+r || count<1 || count>pitch) return RAD_E_STATE;
        for (int j=0;j<count;++j) {
            int page=sel[r*pitch+j];
            if (page<0 || size_t(page)>=inv.size() || inv[page]<0 || inv[page]*4>pos[r])
                return RAD_E_STATE;
            chosen[inv[page]/4]=1;
        }
        std::fill(sel.begin()+r*pitch+count,sel.begin()+(r+1)*pitch,0);
    }
    for (size_t i=0;i<chosen.size();++i) if(chosen[i]) groups.push_back(i);
    char file[1024];
    std::snprintf(file,sizeof(file),"%s/r%d-l%02d-n%d-t%d.qbt",root,rank,layer,len,rows);
    std::unique_ptr<FILE,decltype(&std::fclose)> f(std::fopen(file,"wb"),std::fclose);
    if (!f) return RAD_E_STATE;
    const int hdr[]={0x31544251,rank,layer,len,rows,np,int(groups.size()),pitch};
    auto put=[&](const void *ptr,size_t n){return std::fwrite(ptr,1,n,f.get())==n;};
    if (!put(hdr,sizeof(hdr)) || !put(pos.data(),rows*4) || !put(used.data(),rows*4) ||
        !put(table.data(),np*4) || !put(sel.data(),sel.size()*4) ||
        !put(groups.data(),groups.size()*4) || !put(query.data(),query.size()*2)) return RAD_E_STATE;
    constexpr int chunk=512;
    static thread_local Workspace stage;
    if (!stage.ptr) stage.ptr=(uint8_t*)rad_dev_alloc(chunk*(16384+4),RAD_MEM_DEVICE);
    if (!stage.ptr) return RAD_E_STATE;
    auto ids=(int*)stage.ptr;
    auto out=(uint16_t*)(ids+chunk);
    std::vector<uint16_t> data(chunk*8192);
    for (int off=0;off<int(groups.size());off+=chunk) {
        int n=std::min(chunk,int(groups.size())-off);
        if (!copy(ids,groups.data()+off,n*4) ||
            seal_gather_trace(stream,(uint16_t*)t[1].data,s.pages,ids,n,len,out)<0 ||
            !copy(data.data(),out,n*16384) || !put(data.data(),n*16384)) return RAD_E_STATE;
    }
    return std::fflush(f.get())==0?RAD_OK:RAD_E_STATE;
}

static int capture(const char *op, const RadArgs *&args, RadStream stream, int rank, Overlay &overlay) {
    const RadArgs &a=*args;
    const char *root=std::getenv("RADIANCE_SEAL_CAPTURE");
    const char *view=std::getenv("RADIANCE_SEAL_VIEW");
    if ((!root && !view) || !op) return RAD_OK;
    static thread_local Selection s;
    const auto *t=a.t;
    if (!std::strcmp(op,"qsa_select_i32")) {
        if (t[1].shape[0]!=1 || t[3].shape[0]<1) return RAD_E_STATE;
        s.pages=(int*)t[1].data;
        s.pitch=(int)t[1].shape[1];
        s.last=(int*)t[5].data+(t[3].shape[0]-1)*t[5].stride[0];
        s.pos=(int*)t[3].data+t[3].shape[0]-1;
        return RAD_OK;
    }
    if (!std::strstr(op,"attn_") || !std::strstr(op,"h256_gqa8_bs4_bf16kv"))
        return RAD_OK;
    const int end=int(t[0].shape[0])-1;
    if (!s.last || end<0 || (int*)t[2].data+end*t[2].stride[0]!=s.last)
        return view ? RAD_E_STATE : RAD_OK;
    int *sel=s.last;
    s.last=nullptr;
    auto copy=[&](void *dst, const void *src, size_t bytes) {
        return rad_memcpy_async(dst,src,bytes,stream)>=0 && rad_stream_sync(stream)>=0;
    };
    int pos=0;
    if (!copy(&pos,s.pos,4)) return RAD_E_STATE;
    int len=pos+1;
    if (view && *view!='R') {
        // One reusable scratch allocation per worker. Bounded, diagnostic use only.
        constexpr int cap=40960, maxPages=65536, maxTable=2048*520;
        if (*view<'A' || *view>'E' || len<=end || len>cap || (len+3)/4>s.pitch ||
            a.n_t>16 || t[1].shape[0]>maxPages || t[1].stride[0]!=2048 ||
            t[2].stride[0]<1 || t[2].stride[0]*(end+1)>maxTable || t[3].stride[0]!=1)
            return RAD_E_STATE;
        static thread_local Workspace work;
        if (!work.ptr) {
            work.ptr=(uint8_t*)rad_dev_alloc(cap*(2048+260+68)+4*(maxPages+maxTable),RAD_MEM_DEVICE);
            if(!work.ptr) return RAD_E_STATE;
            std::fprintf(stderr,"seal BF16 simulation %s rank=%d\n",view,rank);
        }
        uint8_t *raw=work.ptr+cap*2048, *means=raw+cap*260;
        auto inv=(int*)(means+cap*68);
        auto routed=inv+maxPages;
        if (seal_launch(stream,*view,view[1]!='0',len,end+1,int(t[2].stride[0]),
                        (uint16_t*)t[1].data,s.pages,(int*)t[2].data,(int*)t[3].data,
                        (uint16_t*)work.ptr,routed,inv,raw,means)<0) return RAD_E_STATE;
        overlay.args=a;
        std::copy_n(t,a.n_t,overlay.tensors);
        overlay.args.t=overlay.tensors;
        overlay.tensors[1].data=work.ptr;
        overlay.tensors[1].shape[0]=2*((len+3)/4);
        overlay.tensors[2].data=routed;
        args=&overlay.args;
    }
    if(!root) return RAD_OK;
    auto it=s.layers.emplace(t[1].data,int(s.layers.size())).first;
    const int layer=it->second;
    if (std::getenv("RADIANCE_SEAL_BATCH_TRACE"))
        return batch_trace(root,s,a,stream,rank,layer,len,end+1);
    const int target = len>=1048256 ? 1048256 : len>=131072 ? 131072 : len>=32768 ? 32768 :
                       len>=8192 ? 8192 : 4096;
    if (len<target || len>target+8) return RAD_OK;
    // At most one prefill and one decode sample per target and KV allocation.
    uint64_t key=(uint64_t(target)<<20) | (uint64_t(layer)<<1) | (end<8);
    if (!s.done.emplace(key,true).second) return RAD_OK;
    int used=0;
    if (!copy(&used,(int*)t[3].data+end*t[3].stride[0],4)) return RAD_E_STATE;
    const int n=(used+3)/4, np=(len+3)/4;
    if (used<=0 || used>2051 || used>len || np>s.pitch || t[0].dtype!=RAD_BF16 ||
        t[0].stride[0]!=2048 || t[1].dtype!=RAD_BF16 || t[1].stride[0]!=2048 ||
        n>t[2].stride[0]) {
        std::fprintf(stderr,"seal bad geometry pos=%d used=%d pitch=%d strides=%lld/%lld/%lld\n",
                     pos,used,s.pitch,(long long)t[0].stride[0],(long long)t[1].stride[0],
                     (long long)t[2].stride[0]);
        return RAD_E_STATE;
    }
    std::vector<int> map(np),ids(n),groups;
    uint16_t query[2048];
    if (!copy(map.data(),s.pages,np*4) || !copy(ids.data(),sel,n*4) ||
        !copy(query,(uint16_t*)t[0].data+end*2048,sizeof(query))) return RAD_E_STATE;
    std::unordered_map<int,int> inv;
    for(int i=0;i<np;i++) {
        if(map[i]<0 || map[i]>=t[1].shape[0] || !inv.emplace(map[i],i).second) return RAD_E_STATE;
    }
    for (auto &id : ids) {
        const auto found=inv.find(id);
        if(found==inv.end()) return RAD_E_STATE;
        id=found->second;
        groups.push_back(id/4);
    }
    std::sort(groups.begin(),groups.end());
    groups.erase(std::unique(groups.begin(),groups.end()),groups.end());
    std::vector<uint16_t> rows(groups.size()*16*512);
    for (size_t i=0;i<groups.size();i++) {
        int first=groups[i]*4, stop=std::min(first+4,np);
        for (int page=first;page<stop;) {
            int limit=page+1;
            while(limit<stop && map[limit]==map[page]+limit-page) ++limit;
            int count=std::min((limit-page)*4,len-page*4);
            if(rad_memcpy_async(rows.data()+i*8192+(page-first)*2048,
                    (uint16_t*)t[1].data+map[page]*2048,count*1024,stream)<0) return RAD_E_STATE;
            page=limit;
        }
    }
    if (rad_stream_sync(stream)<0) return RAD_E_STATE;
    char file[1024];
    std::snprintf(file,sizeof(file),"%s/r%d-l%02d-n%d-t%d.kvq",root,rank,layer,len,end+1);
    FILE *f=std::fopen(file,"wb");
    if(!f) return RAD_E_STATE;
    const int hdr[]={0x314c5351,rank,layer,len,end+1,used,int(groups.size())};
    bool good=std::fwrite(hdr,sizeof(hdr),1,f)==1 &&
              std::fwrite(ids.data(),4,ids.size(),f)==ids.size() &&
              std::fwrite(groups.data(),4,groups.size(),f)==groups.size() &&
              std::fwrite(query,sizeof(query),1,f)==1 &&
              std::fwrite(rows.data(),2,rows.size(),f)==rows.size();
    if (std::fclose(f)!=0 || !good) return RAD_E_STATE;
    std::fprintf(stderr,"seal sample %s %s\n",file,op);
    return RAD_OK;
}
} // seallab
} // rad
