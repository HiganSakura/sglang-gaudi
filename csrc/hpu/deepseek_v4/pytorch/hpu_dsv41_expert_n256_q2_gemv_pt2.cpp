// SPDX-License-Identifier: Apache-2.0
// One activation row a route times its two-bit N256 expert (kernels/deepseek_v41_expert_n256_q2_gemv_gaudi2.c).
#include <ATen/ATen.h>
#include <torch/library.h>
#include "hpu_ops/op_backend.h"
namespace {
constexpr auto schema="custom_op::custom_deepseek_v41_expert_n256_q2_gemv_gaudi2";
habana::PartialOutputMetaDataVector metadata(const at::Stack& s) {
    const auto ids=s.at(0).toTensor(),x=s.at(1).toTensor(),q=s.at(2).toTensor(),planes=s.at(3).toTensor();
    TORCH_CHECK(ids.scalar_type()==at::kInt&&ids.dim()==1&&x.scalar_type()==at::kFloat&&x.dim()==3&&
               x.size(0)==ids.size(0)&&x.size(1)==1&&x.size(2)%32==0&&q.scalar_type()==at::kChar&&q.dim()==3&&
               q.size(2)==x.size(2)*64&&planes.scalar_type()==at::kChar&&planes.dim()==3&&
               planes.size(0)==q.size(0)&&planes.size(1)==q.size(1)&&planes.size(2)==x.size(2)*8,
               "Invalid two-bit expert GEMV shape/dtype");
    for(unsigned i=0;i<4;++i){const auto t=s.at(i).toTensor();
        TORCH_CHECK(t.is_contiguous()&&!t.requires_grad()&&t.device()==x.device(),
                   "Two-bit expert GEMV needs contiguous operands on one device");}
    return {{at::kFloat,{x.size(0),1,q.size(1)*256}}};
}
const bool registered=[] {
    habana::custom_op::registerUserCustomOp(schema,schema+11,metadata,
        [](const at::Stack&,size_t& bytes)->std::shared_ptr<void>{bytes=0;return nullptr;});return true;
}();
template<bool Fake> at::Tensor gemv(const at::Tensor& ids,const at::Tensor& x,const at::Tensor& q,
                                    const at::Tensor& planes) {
    const auto meta=metadata({ids,x,q,planes});
    if(Fake)return at::empty(meta[0].shape,x.options().dtype(at::kFloat));
    TORCH_CHECK(registered&&x.device().type()==at::kHPU);
    auto op=habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(schema);
    return op.execute({ids,x,q,planes}).at(0);
}
}
TORCH_LIBRARY_FRAGMENT(custom_op,m) {
    m.def("custom_deepseek_v41_expert_n256_q2_gemv_gaudi2(Tensor ids, Tensor x, Tensor q, Tensor planes) -> Tensor");
}
TORCH_LIBRARY_IMPL(custom_op,HPU,m) {m.impl("custom_deepseek_v41_expert_n256_q2_gemv_gaudi2",gemv<false>);}
TORCH_LIBRARY_IMPL(custom_op,Meta,m) {m.impl("custom_deepseek_v41_expert_n256_q2_gemv_gaudi2",gemv<true>);}
