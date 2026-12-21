#include <cstdlib>
#include <cstring>
#include "rad_abi.h"
#include "rad_abi_layout.h"

extern "C" int seal_attend_slow(const RadArgs *, RadStream);

extern "C" int seal_store(const RadArgs *, RadStream);
extern "C" int seal_attend(const RadArgs *, RadStream);

namespace {
const RadPluginInfo info={RAD_PLUGIN_KERNEL,"sealkv","0.2.0",
                         "Qwen4 paged K4V4/K4V2 with 16-token means, B1", "gfx1201"};
const RadParamSpec params[]={{"M",RAD_P_INT,1,0},{"row_bytes",RAD_P_INT,1,0}};
const RadOperandSpec store[]={
    {"k",0,0},{"v",0,0},{"position",0,0},{"slot",0,0},{"table",0,0},
    {"kv",RAD_OPD_INOUT,0},{"live",RAD_OPD_INOUT,0}};
const RadOperandSpec read[]={
    {"q",0,0},{"kv",0,0},{"selected",0,0},{"used",0,0},{"position",0,0},{"table",0,0},
    {"live",0,0},{"output",RAD_OPD_OUT,0},{"gate",0,0},{"codes",RAD_OPD_OUT,0},
    {"scales",RAD_OPD_OUT,0}};
const RadOpSchema schema[]={
    {"seal_store",params,2,store,7,"Append BF16 and encode newly visible cold groups"},
    {"seal_attend",params,2,read,8,"Sparse attention with protected KV and shared means"},
    {"seal_attend_gate",params,2,read,11,"Sparse attention with sigmoid gate and quantization"}};
int64_t scratch(const RadArgs*) {
    return int64_t(2048)*8*2*258*4;
}
RadKernelInfo row(int i) {
    RadKernelInfo r{};
    const char* reader=std::getenv("RADIANCE_SEAL_READER");
    const bool slow=reader && std::strcmp(reader,"scalar")==0;
    r.name=!i ? "seal_store_d256" :
        slow ? (i==2?"seal_attend_gate_scalar_d256_gqa8":"seal_attend_scalar_d256_gqa8") :
               (i==2?"seal_attend_gate_wmma_d256_gqa8":"seal_attend_wmma_d256_gqa8");
    r.op=schema[i].op;
    r.family="attn";
    r.computes=schema[i].doc;
    r.shape="Qwen4 B1 D256 GQA8, pages of four";
    r.dtypes="bf16, K4V4/K4V2";
    r.domain=RAD_DOMAIN_DEVICE;
    r.priority=10;
    r.launch=i?(slow?seal_attend_slow:seal_attend):seal_store;
    r.scratch=i?scratch:nullptr;
    return r;
}
const RadKernelInfo rows[]={row(0),row(1),row(2)};
}
extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info() { return &info; }
extern "C" int rad_kernel_schema_count() { return 3; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return (unsigned)i<3 ? &schema[i] : nullptr; }
extern "C" int rad_kernel_count() { return 3; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return (unsigned)i<3 ? &rows[i] : nullptr; }
