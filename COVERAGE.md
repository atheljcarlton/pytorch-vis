# Observed operation coverage

Generated with PyTorch 2.16.0+cpu across 34 presets. Observed 133 overloads.

Each listed preset is exercised by the execution and scene endpoint tests. Dtypes, devices and layouts are observed examples. Endpoint checks do not validate every scalar formula. See the test suite and limitations for the scope of numerical checks.

| Overload | Level | Primitive | Dtypes | Devices | Layouts | Regression presets | Limits |
|---|---|---|---|---|---|---|---|
| aten._coalesce.default | compositional | sparse | float32 | cpu | sparse_coo | sparse | Sparse structural explanation. Duplicate indices add |
| aten._fft_c2c.default | compositional | fourier | complex64 | cpu | strided | complex | Direct DFT identity. FFT schedule unobserved |
| aten._linalg_svd.default | partial | decompose | float32 | cpu | strided | linear_algebra | Reconstruction identity only. No solver steps or factor lineage inferred |
| aten._local_scalar_dense.default | exact | observe | float32 | cpu | strided | training, transformer_train | Python scalar result |
| aten._log_softmax.default | compositional | softmax | float32 | cpu | strided | cross_entropy, transformer_train | Conceptual normalization |
| aten._log_softmax_backward_data.default | compositional | softmax | float32 | cpu | strided | cross_entropy, transformer_train | Conceptual normalization |
| aten._prelu_kernel.default | compositional | prelu | float32 | cpu | strided | spatial_grad | Channel-wise slope |
| aten._prelu_kernel_backward.default | compositional | prelu | float32 | cpu | strided | spatial_grad | Channel-wise slope |
| aten._scaled_dot_product_flash_attention_for_cpu.default | compositional | attention | float32 | cpu | strided | fused | Conceptual attention. Backend internals unobserved |
| aten._softmax.default | compositional | softmax | float32 | cpu | strided | attention, cache, experts, normalization, transformer, transformer_train | Conceptual normalization |
| aten._softmax_backward_data.default | compositional | softmax | float32 | cpu | strided | transformer_train | Conceptual normalization |
| aten._sparse_addmm.default | compositional | sparse | float32 | cpu | sparse_coo, strided | sparse | Sparse structural explanation. Duplicate indices add |
| aten._sparse_coo_tensor_with_dims_and_tensors.default | compositional | sparse | float32, int64 | cpu | sparse_coo, strided | sparse | Sparse structural explanation. Duplicate indices add |
| aten._to_copy.default | exact | map | float32, int64 | cpu | strided | precision |  |
| aten._to_dense.default | compositional | sparse | float32 | cpu | sparse_coo, strided | sparse | Sparse structural explanation. Duplicate indices add |
| aten._to_sparse_csr.default | symbolic | sparsify | float32 | cpu | sparse_csr, strided | quant_sparse_csr | Logical value and observed sparse coordinates |
| aten._unsafe_view.default | exact | map | float32, int64 | cpu | strided | einsum, permute_view, rank, swiglu_rope, transformer, transformer_train |  |
| aten.abs.default | exact | point | float32 | cpu | strided | linear_algebra |  |
| aten.add.Tensor | exact | point | float32, int64 | cpu | strided | broadcast, matmul, rank, residual, swiglu_rope, transformer, transformer_train |  |
| aten.add_.Tensor | exact | point | float32, int64 | cpu | strided | aliases, rnn_lstm, spatial_grad, training, transformer_train |  |
| aten.addcdiv_.default | exact | point | float32 | cpu | strided | training, transformer_train |  |
| aten.addcmul_.default | exact | point | float32 | cpu | strided | training, transformer_train |  |
| aten.addmm.default | compositional | contract | float32 | cpu | strided | cache, experts, mlp_autograd, residual, rnn_lstm, training, transformer, transformer_train | Conceptual product and sum order |
| aten.arange.default | exact | source | float32, int64 | cpu | strided | collisions, complex, grid, lookup, rank, swiglu_rope, transformer | Observed output only |
| aten.arange.start | exact | source | float32 | cpu | strided | permute_view, reduce_combine | Observed output only |
| aten.argmax.default | symbolic | reduce | float32, int64 | cpu | strided | cache, experts |  |
| aten.avg_pool2d.default | compositional | window | float32 | cpu | strided | spatial | Conceptual receptive field |
| aten.binary_cross_entropy.default | compositional | loss | float32 | cpu | strided | binary | Class or element contributions with the specified reduction |
| aten.binary_cross_entropy_backward.default | compositional | loss | float32 | cpu | strided | binary | Class or element contributions with the specified reduction |
| aten.bitwise_and.Tensor | exact | point | bool | cpu | strided | transformer |  |
| aten.bitwise_not.default | exact | point | bool | cpu | strided | transformer, transformer_train |  |
| aten.bmm.default | compositional | contract | float32 | cpu | strided | einsum, transformer, transformer_train | Conceptual product and sum order |
| aten.bucketize.Tensor | symbolic | route | float32, int64 | cpu | strided | binary | Observed mask or ordered comparison domain |
| aten.cat.default | exact | assemble | float32, int64 | cpu | strided | cache, reduce_combine |  |
| aten.clone.default | exact | map | float32, int64 | cpu | strided | aliases, permute_view, rank, transformer |  |
| aten.col2im.default | exact | patch | float32 | cpu | strided | grid | Strided window coordinates |
| aten.complex.default | exact | point | complex64, float32 | cpu | strided | complex |  |
| aten.constant_pad_nd.default | exact | assemble | float32 | cpu | strided | reduce_combine |  |
| aten.convolution.default | compositional | window | float32 | cpu | strided | conv2d, spatial, spatial_grad | Conceptual receptive field |
| aten.convolution_backward.default | compositional | conv_vjp | float32 | cpu | strided | spatial_grad | Gradient products by spatial index |
| aten.cos.default | exact | point | float32 | cpu | strided | complex, swiglu_rope |  |
| aten.dequantize.self | exact | point | float32, quint8 | cpu | strided | quant_sparse_csr |  |
| aten.detach.default | exact | map | float32 | cpu | strided | binary, cache, cnn_grad, cross_entropy, experts, indexed_grad, mlp_autograd, residual, rnn_lstm, spatial_grad, training, transformer, transformer_train |  |
| aten.diagonal.default | exact | map | float32 | cpu | strided | einsum |  |
| aten.div.Scalar | exact | point | float32 | cpu | strided | residual, training |  |
| aten.div.Tensor | exact | point | float32 | cpu | strided | attention, cache, training, transformer, transformer_train |  |
| aten.embedding.default | exact | index | float32, int64 | cpu | strided | cache, indexed_grad, lookup, transformer, transformer_train |  |
| aten.embedding_dense_backward.default | symbolic | backscatter | float32, int64 | cpu | strided | indexed_grad, transformer_train | Scatter incoming gradients into input coordinates |
| aten.empty.memory_format | exact | source | float32, uint8 | cpu | strided | cache, experts, mlp_autograd, normalization, precision, residual, rnn_lstm, spatial_grad, training, transformer, transformer_train | Uninitialized |
| aten.eq.Scalar | exact | point | bool, int64 | cpu | strided | experts |  |
| aten.eq.Tensor | exact | point | bool, float32 | cpu | strided | precision |  |
| aten.expand.default | exact | map | float32 | cpu | strided | aliases, cnn_grad, indexed_grad, residual, training, transformer |  |
| aten.fill_.Scalar | exact | source | float32 | cpu | strided | precision, spatial_grad | Observed output only |
| aten.gather.default | exact | index | float32, int64 | cpu | strided | collisions |  |
| aten.gelu.default | exact | point | float32 | cpu | strided | conv2d, transformer |  |
| aten.grid_sampler_2d.default | compositional | grid | float32 | cpu | strided | grid | Grid coordinates and boundary weights |
| aten.gt.Scalar | exact | point | bool, float32 | cpu | strided | binary, lookup |  |
| aten.im2col.default | exact | patch | float32 | cpu | strided | grid | Strided window coordinates |
| aten.index.Tensor | symbolic | index | bool, float32, int64 | cpu | strided | experts, lookup | Exact selected data. Mask references describe the selection domain |
| aten.index_add.default | symbolic | scatter | float32, int64 | cpu | strided | experts | Competing replacements have no inferred winner |
| aten.index_put.default | symbolic | scatter | float32, int64 | cpu | strided | indexed_grad | Index domain recorded by logical tags |
| aten.index_select.default | exact | index | float32, int64 | cpu | strided | experts, quant_sparse_csr |  |
| aten.is_coalesced.default | exact | observe | float32 | cpu | sparse_coo | sparse | Python scalar result |
| aten.lerp_.Scalar | exact | point | float32 | cpu | strided | training, transformer_train |  |
| aten.lift_fresh.default | exact | map | bool, float32, int64 | cpu | strided | binary, broadcast, cache, collisions, cross_entropy, grid, indexed_grad, lookup, matmul, mlp_autograd, precision, quant_sparse_csr, sparse, spatial_grad, swiglu_rope, training, transformer, transformer_train |  |
| aten.linalg_qr.default | partial | decompose | float32 | cpu | strided | linear_algebra | Reconstruction identity only. No solver steps or factor lineage inferred |
| aten.masked_fill.Scalar | exact | index | bool, float32 | cpu | strided | transformer, transformer_train |  |
| aten.masked_scatter.default | symbolic | route | bool, float32 | cpu | strided | binary | Observed mask or ordered comparison domain |
| aten.max.default | symbolic | reduce | float32 | cpu | strided | linear_algebra |  |
| aten.max_pool2d_with_indices.default | compositional | window | float32, int64 | cpu | strided | cnn_grad, conv2d | Conceptual receptive field |
| aten.max_pool2d_with_indices_backward.default | symbolic | backscatter | float32, int64 | cpu | strided | cnn_grad | Scatter incoming gradients into input coordinates |
| aten.mean.default | symbolic | reduce | float32 | cpu | strided | residual, training |  |
| aten.mean.dim | symbolic | reduce | float32 | cpu | strided | swiglu_rope |  |
| aten.mm.default | compositional | contract | float32 | cpu | strided | attention, cache, einsum, linear_algebra, matmul, mlp_autograd, residual, swiglu_rope, training, transformer_train | Conceptual product and sum order |
| aten.mse_loss.default | symbolic | reduce | float32 | cpu | strided | mlp_autograd |  |
| aten.mse_loss_backward.default | exact | point | float32 | cpu | strided | mlp_autograd |  |
| aten.mul.Scalar | exact | point | float32 | cpu | strided | indexed_grad, residual, training |  |
| aten.mul.Tensor | exact | point | float32 | cpu | strided | broadcast, complex, experts, indexed_grad, linear_algebra, reduce_combine, residual, rnn_lstm, swiglu_rope, training |  |
| aten.mul_.Tensor | exact | point | float32 | cpu | strided | training, transformer_train |  |
| aten.native_batch_norm.default | compositional | normalize | float32 | cpu | strided | normalization, spatial_grad | Conceptual statistics and affine map |
| aten.native_batch_norm_backward.default | compositional | norm_vjp | float32 | cpu | strided | spatial_grad | VJP using the saved normalization statistics |
| aten.native_group_norm.default | compositional | normalize | float32 | cpu | strided | normalization | Conceptual statistics and affine map |
| aten.native_layer_norm.default | compositional | normalize | float32 | cpu | strided | normalization, spatial_grad, transformer, transformer_train | Conceptual statistics and affine map |
| aten.native_layer_norm_backward.default | compositional | norm_vjp | float32 | cpu | strided | spatial_grad, transformer_train | VJP using the saved normalization statistics |
| aten.ne.Scalar | exact | point | bool, int64 | cpu | strided | transformer |  |
| aten.neg.default | exact | point | float32 | cpu | strided | reduce_combine |  |
| aten.nll_loss_backward.default | compositional | loss | float32, int64 | cpu | strided | cross_entropy, transformer_train | Class or element contributions with the specified reduction |
| aten.nll_loss_forward.default | compositional | loss | float32, int64 | cpu | strided | cross_entropy, transformer_train | Class or element contributions with the specified reduction |
| aten.nonzero.default | symbolic | nonzero | bool, int64 | cpu | strided | experts | Row-major nonzero prefix |
| aten.normal_.default | exact | source | float32 | cpu | strided | cache, transformer, transformer_train | Observed draw only. No RNG replay |
| aten.ones.default | exact | source | bool, float32 | cpu | strided | aliases, indexed_grad, spatial_grad, transformer, transformer_train | Observed output only |
| aten.ones_like.default | exact | source | float32 | cpu | strided | binary, cnn_grad, cross_entropy, indexed_grad, mlp_autograd, residual, training, transformer_train | Observed output only |
| aten.permute.default | exact | map | float32, int64 | cpu | strided | einsum, permute_view, rank, transformer, transformer_train |  |
| aten.pow.Tensor_Scalar | exact | point | float32 | cpu | strided | indexed_grad, residual, swiglu_rope, training |  |
| aten.quantize_per_tensor.default | exact | point | float32, quint8 | cpu | strided | quant_sparse_csr |  |
| aten.randn.default | exact | source | float32 | cpu | strided | attention, cnn_grad, conv2d, cross_entropy, einsum, experts, fused, indexed_grad, linear_algebra, mlp_autograd, normalization, residual, rnn_lstm, sparse, spatial, spatial_grad, swiglu_rope, training | Observed output only |
| aten.randn_like.default | exact | source | float32 | cpu | strided | spatial_grad | Observed output only |
| aten.relu.default | exact | point | float32 | cpu | strided | matmul |  |
| aten.repeat_interleave.Tensor | symbolic | repeats | int64 | cpu | strided | quant_sparse_csr | Prefix counts determine the repeated index |
| aten.rsqrt.default | exact | point | float32 | cpu | strided | swiglu_rope |  |
| aten.scatter_add.default | symbolic | scatter | float32, int64 | cpu | strided | collisions | Competing replacements have no inferred winner |
| aten.scatter_reduce.two | symbolic | scatter | float32, int64 | cpu | strided | collisions | Competing replacements have no inferred winner |
| aten.searchsorted.Tensor | symbolic | route | float32, int64 | cpu | strided | binary | Observed mask or ordered comparison domain |
| aten.select.int | exact | map | float32 | cpu | strided | precision, rnn_lstm |  |
| aten.sigmoid_.default | exact | point | float32 | cpu | strided | rnn_lstm |  |
| aten.silu.default | exact | point | float32 | cpu | strided | residual, swiglu_rope |  |
| aten.silu_backward.default | exact | point | float32 | cpu | strided | residual |  |
| aten.sin.default | exact | point | float32 | cpu | strided | complex, swiglu_rope |  |
| aten.slice.Tensor | exact | map | float32, int64 | cpu | strided | aliases, cache, experts |  |
| aten.sort.stable | exact | order | float32, int64 | cpu | strided | lookup | Observed indices select winners |
| aten.split.Tensor | exact | assemble | float32 | cpu | strided | cache |  |
| aten.sqrt.default | exact | point | float32 | cpu | strided | training, transformer_train |  |
| aten.squeeze.dim | exact | map | float32 | cpu | strided | einsum, transformer_train |  |
| aten.stack.default | exact | assemble | float32 | cpu | strided | reduce_combine, rnn_lstm, swiglu_rope |  |
| aten.sub.Tensor | exact | point | float32 | cpu | strided | linear_algebra, swiglu_rope |  |
| aten.sum.default | symbolic | reduce | float32 | cpu | strided | cnn_grad, indexed_grad |  |
| aten.sum.dim_IntList | symbolic | reduce | float32 | cpu | strided | mlp_autograd, reduce_combine, residual, spatial_grad, training, transformer_train |  |
| aten.t.default | exact | map | float32 | cpu | strided | aliases, attention, cache, experts, mlp_autograd, residual, rnn_lstm, training, transformer, transformer_train |  |
| aten.tanh.default | exact | point | float32 | cpu | strided | mlp_autograd, rnn_lstm |  |
| aten.tanh_.default | exact | point | float32 | cpu | strided | rnn_lstm |  |
| aten.tanh_backward.default | exact | point | float32 | cpu | strided | mlp_autograd |  |
| aten.transpose.int | exact | map | float32 | cpu | strided | permute_view, transformer, transformer_train |  |
| aten.tril.default | exact | map | bool | cpu | strided | transformer, transformer_train |  |
| aten.unbind.int | exact | assemble | float32 | cpu | strided | fused, swiglu_rope, transformer |  |
| aten.uniform_.default | exact | source | float32 | cpu | strided | cache, experts, mlp_autograd, residual, rnn_lstm, spatial_grad, training, transformer, transformer_train | Observed output only |
| aten.unsafe_split.Tensor | exact | assemble | float32 | cpu | strided | rnn_lstm |  |
| aten.unsqueeze.default | exact | map | bool, float32 | cpu | strided | einsum, swiglu_rope, transformer, transformer_train |  |
| aten.upsample_bilinear2d.default | compositional | interpolate | float32 | cpu | strided | spatial | Conceptual sample weights |
| aten.view.default | exact | map | float32, int64 | cpu | strided | collisions, einsum, experts, grid, lookup, mlp_autograd, permute_view, rank, reduce_combine, residual, spatial_grad, swiglu_rope, training, transformer, transformer_train |  |
| aten.view_as_real.default | exact | map | complex64, float32 | cpu | strided | complex |  |
| aten.zero_.default | exact | source | float32, int64 | cpu | strided | spatial_grad | Observed output only |
| aten.zeros.default | exact | source | float32 | cpu | strided | cache, rnn_lstm, sparse, spatial_grad | Observed output only |
| aten.zeros_like.default | exact | source | float32 | cpu | strided | collisions, experts, training, transformer_train | Observed output only |
