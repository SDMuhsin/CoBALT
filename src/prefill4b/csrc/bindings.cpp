#include <torch/extension.h>
void gemm_w4(std::vector<torch::Tensor> A, std::vector<torch::Tensor> Asum, std::vector<int64_t> seg_end,
             torch::Tensor W, torch::Tensor SZ, torch::Tensor out, int64_t mode, int64_t splits, int64_t codebook,
             c10::optional<torch::Tensor> lut, c10::optional<torch::Tensor> ocs, int64_t prescale, int64_t raster,
             c10::optional<torch::Tensor> zero);
void embed(torch::Tensor ids, torch::Tensor data, torch::Tensor scale, torch::Tensor zero, torch::Tensor h, double escale);
void row_op(torch::Tensor src, c10::optional<torch::Tensor> w_post, c10::optional<torch::Tensor> w_pre, torch::Tensor h,
            torch::Tensor cs, torch::Tensor out, torch::Tensor asum, double eps, int64_t conv);
void asum_of(torch::Tensor A, torch::Tensor asum);
void sum_partials(torch::Tensor part, torch::Tensor out);
void pack_sz(torch::Tensor scale, torch::Tensor zero, torch::Tensor out, int64_t mode);
void qk_rope(torch::Tensor qkv, c10::optional<torch::Tensor> wq, c10::optional<torch::Tensor> wk, torch::Tensor inv_freq,
             torch::Tensor kcache, torch::Tensor vcache, int64_t T, int64_t nq, int64_t nkv, int64_t D, double eps,
             int64_t pos0, int64_t conv, c10::optional<torch::Tensor> posT);
void expand_blk1632(torch::Tensor src, torch::Tensor zero, torch::Tensor dst, int64_t blocks);
void lm_head(torch::Tensor x, torch::Tensor data, torch::Tensor scale, torch::Tensor zero, torch::Tensor logits);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_w4", &gemm_w4, "bf16 x W4 GEMM", py::arg("A"), py::arg("Asum"), py::arg("seg_end"), py::arg("W"), py::arg("SZ"),
        py::arg("out"), py::arg("mode"), py::arg("splits"), py::arg("codebook"), py::arg("lut"), py::arg("ocs"), py::arg("prescale"),
        py::arg("raster") = 0, py::arg("zero") = c10::nullopt);
  m.def("embed", &embed);
  m.def("row_op", &row_op, py::arg("src"), py::arg("w_post"), py::arg("w_pre"), py::arg("h"), py::arg("cs"),
        py::arg("out"), py::arg("asum"), py::arg("eps"), py::arg("conv") = 0);
  m.def("asum_of", &asum_of);
  m.def("sum_partials", &sum_partials);
  m.def("pack_sz", &pack_sz);
  m.def("qk_rope", &qk_rope, py::arg("qkv"), py::arg("wq"), py::arg("wk"), py::arg("inv_freq"), py::arg("kcache"),
        py::arg("vcache"), py::arg("T"), py::arg("nq"), py::arg("nkv"), py::arg("D"), py::arg("eps"), py::arg("pos0"),
        py::arg("conv") = 0, py::arg("posT") = c10::nullopt);
  m.def("expand_blk1632", &expand_blk1632, py::arg("src"), py::arg("zero"), py::arg("dst"), py::arg("blocks") = 0);
  m.def("lm_head", &lm_head);
}
