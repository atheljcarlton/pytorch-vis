# Observed operation coverage

Generated with PyTorch 2.16.0+cpu across 29 presets. Observed 113 overloads.

Each listed preset is exercised by the execution and scene endpoint tests. Dtypes, devices and layouts are observed examples. Endpoint checks do not validate every scalar formula. See the test suite and limitations for the scope of numerical checks.

| Overload | Level | Primitive | Dtypes | Devices | Layouts | Regression presets | Limits |
|---|---|---|---|---|---|---|---|
| aten._coalesce.default | compositional | sparse | float32 | cpu | sparse_coo | sparse | Sparse structural explanation. Duplicate indices add |
| aten._fft_c2c.default | compositional | fourier | complex64 | cpu | strided | complex | Direct DFT identity. FFT schedule unobserved |
| aten._linalg_svd.default | partial | opaque | float32 | cpu | strided | linear_algebra | Numerical result only. Backend algorithm unobserved |
| aten._local_scalar_dense.default | unsupported | opaque | float32 | cpu | strided | training | External namespace or no observable tensor result |
| aten._scaled_dot_product_flash_attention_for_cpu.default | compositional | attention | float32 | cpu | strided | fused | Conceptual attention. Backend internals unobserved |
| aten._softmax.default | compositional | softmax | float32 | cpu | strided | attention, cache, experts, normalization, transformer | Conceptual normalization |
| aten._sparse_addmm.default | compositional | sparse | float32 | cpu | sparse_coo, strided | sparse | Sparse structural explanation. Duplicate indices add |
| aten._sparse_coo_tensor_with_dims_and_tensors.default | compositional | sparse | float32, int64 | cpu | sparse_coo, strided | sparse | Sparse structural explanation. Duplicate indices add |
| aten._to_copy.default | exact | map | float32, int64 | cpu | strided | precision |  |
| aten._to_dense.default | compositional | sparse | float32 | cpu | sparse_coo, strided | sparse | Sparse structural explanation. Duplicate indices add |
| aten._to_sparse_csr.default | partial | opaque | float32 | cpu | sparse_csr, strided | quant_sparse_csr | Sparse or nested layout. Structure only |
| aten._unsafe_view.default | exact | map | float32, int64 | cpu | strided | einsum, permute_view, rank, swiglu_rope, transformer |  |
| aten.abs.default | exact | point | float32 | cpu | strided | linear_algebra |  |
| aten.add.Tensor | exact | point | float32, int64 | cpu | strided | broadcast, matmul, rank, residual, swiglu_rope, transformer |  |
| aten.add_.Tensor | exact | point | float32 | cpu | strided | aliases, rnn_lstm, training |  |
| aten.addcdiv_.default | exact | point | float32 | cpu | strided | training |  |
| aten.addcmul_.default | exact | point | float32 | cpu | strided | training |  |
| aten.addmm.default | compositional | contract | float32 | cpu | strided | cache, experts, mlp_autograd, residual, rnn_lstm, training, transformer | Conceptual product and sum order |
| aten.arange.default | exact | source | float32, int64 | cpu | strided | collisions, complex, lookup, rank, swiglu_rope, transformer | Observed output only |
| aten.arange.start | exact | source | float32 | cpu | strided | permute_view, reduce_combine | Observed output only |
| aten.argmax.default | symbolic | reduce | float32, int64 | cpu | strided | cache, experts |  |
| aten.avg_pool2d.default | compositional | window | float32 | cpu | strided | spatial | Conceptual receptive field |
| aten.bitwise_and.Tensor | exact | point | bool | cpu | strided | transformer |  |
| aten.bitwise_not.default | exact | point | bool | cpu | strided | transformer |  |
| aten.bmm.default | compositional | contract | float32 | cpu | strided | einsum, transformer | Conceptual product and sum order |
| aten.cat.default | exact | assemble | float32, int64 | cpu | strided | cache, reduce_combine |  |
| aten.clone.default | exact | map | float32, int64 | cpu | strided | aliases, permute_view, rank, transformer |  |
| aten.complex.default | exact | point | complex64, float32 | cpu | strided | complex |  |
| aten.constant_pad_nd.default | exact | assemble | float32 | cpu | strided | reduce_combine |  |
| aten.convolution.default | compositional | window | float32 | cpu | strided | conv2d, spatial | Conceptual receptive field |
| aten.cos.default | exact | point | float32 | cpu | strided | complex, swiglu_rope |  |
| aten.dequantize.self | exact | point | float32, quint8 | cpu | strided | quant_sparse_csr |  |
| aten.detach.default | exact | map | float32 | cpu | strided | cache, cnn_grad, experts, indexed_grad, mlp_autograd, residual, rnn_lstm, training, transformer |  |
| aten.diagonal.default | exact | map | float32 | cpu | strided | einsum |  |
| aten.div.Scalar | exact | point | float32 | cpu | strided | residual, training |  |
| aten.div.Tensor | exact | point | float32 | cpu | strided | attention, cache, training, transformer |  |
| aten.embedding.default | exact | index | float32, int64 | cpu | strided | cache, indexed_grad, lookup, transformer |  |
| aten.embedding_dense_backward.default | symbolic | backscatter | float32, int64 | cpu | strided | indexed_grad | Scatter incoming gradients into input coordinates |
| aten.empty.memory_format | exact | source | float32, uint8 | cpu | strided | cache, experts, mlp_autograd, normalization, precision, residual, rnn_lstm, training, transformer | Uninitialized |
| aten.eq.Scalar | exact | point | bool, int64 | cpu | strided | experts |  |
| aten.eq.Tensor | exact | point | bool, float32 | cpu | strided | precision |  |
| aten.expand.default | exact | map | float32 | cpu | strided | aliases, cnn_grad, indexed_grad, residual, training, transformer |  |
| aten.fill_.Scalar | exact | source | float32 | cpu | strided | precision | Observed output only |
| aten.gather.default | exact | index | float32, int64 | cpu | strided | collisions |  |
| aten.gelu.default | exact | point | float32 | cpu | strided | conv2d, transformer |  |
| aten.gt.Scalar | exact | point | bool, float32 | cpu | strided | lookup |  |
| aten.index.Tensor | symbolic | index | bool, float32, int64 | cpu | strided | experts, lookup | Exact selected data. Mask references describe the selection domain |
| aten.index_add.default | symbolic | scatter | float32, int64 | cpu | strided | experts | Competing replacements have no inferred winner |
| aten.index_put.default | symbolic | scatter | float32, int64 | cpu | strided | indexed_grad | Index domain recorded by logical tags |
| aten.index_select.default | exact | index | float32, int64 | cpu | strided | experts, quant_sparse_csr |  |
| aten.is_coalesced.default | unsupported | opaque | float32 | cpu | sparse_coo | sparse | External namespace or no observable tensor result |
| aten.lerp_.Scalar | exact | point | float32 | cpu | strided | training |  |
| aten.lift_fresh.default | exact | map | bool, float32, int64 | cpu | strided | broadcast, cache, collisions, indexed_grad, lookup, matmul, mlp_autograd, precision, quant_sparse_csr, sparse, swiglu_rope, training, transformer |  |
| aten.linalg_qr.default | partial | opaque | float32 | cpu | strided | linear_algebra | Numerical result only. Backend algorithm unobserved |
| aten.masked_fill.Scalar | exact | index | bool, float32 | cpu | strided | transformer |  |
| aten.max.default | symbolic | reduce | float32 | cpu | strided | linear_algebra |  |
| aten.max_pool2d_with_indices.default | compositional | window | float32, int64 | cpu | strided | cnn_grad, conv2d | Conceptual receptive field |
| aten.max_pool2d_with_indices_backward.default | symbolic | backscatter | float32, int64 | cpu | strided | cnn_grad | Scatter incoming gradients into input coordinates |
| aten.mean.default | symbolic | reduce | float32 | cpu | strided | residual, training |  |
| aten.mean.dim | symbolic | reduce | float32 | cpu | strided | swiglu_rope |  |
| aten.mm.default | compositional | contract | float32 | cpu | strided | attention, cache, einsum, linear_algebra, matmul, mlp_autograd, residual, swiglu_rope, training | Conceptual product and sum order |
| aten.mse_loss.default | symbolic | reduce | float32 | cpu | strided | mlp_autograd |  |
| aten.mse_loss_backward.default | exact | point | float32 | cpu | strided | mlp_autograd |  |
| aten.mul.Scalar | exact | point | float32 | cpu | strided | indexed_grad, residual, training |  |
| aten.mul.Tensor | exact | point | float32 | cpu | strided | broadcast, complex, experts, indexed_grad, linear_algebra, reduce_combine, residual, rnn_lstm, swiglu_rope, training |  |
| aten.mul_.Tensor | exact | point | float32 | cpu | strided | training |  |
| aten.native_batch_norm.default | compositional | normalize | float32 | cpu | strided | normalization | Conceptual statistics and affine map |
| aten.native_group_norm.default | compositional | normalize | float32 | cpu | strided | normalization | Conceptual statistics and affine map |
| aten.native_layer_norm.default | compositional | normalize | float32 | cpu | strided | normalization, transformer | Conceptual statistics and affine map |
| aten.ne.Scalar | exact | point | bool, int64 | cpu | strided | transformer |  |
| aten.neg.default | exact | point | float32 | cpu | strided | reduce_combine |  |
| aten.nonzero.default | symbolic | nonzero | bool, int64 | cpu | strided | experts | Row-major nonzero prefix |
| aten.normal_.default | partial | source | float32 | cpu | strided | cache, transformer | Observed sample. Distribution dependencies omitted |
| aten.ones.default | exact | source | bool, float32 | cpu | strided | aliases, indexed_grad, transformer | Observed output only |
| aten.ones_like.default | exact | source | float32 | cpu | strided | cnn_grad, indexed_grad, mlp_autograd, residual, training | Observed output only |
| aten.permute.default | exact | map | float32, int64 | cpu | strided | einsum, permute_view, rank, transformer |  |
| aten.pow.Tensor_Scalar | exact | point | float32 | cpu | strided | indexed_grad, residual, swiglu_rope, training |  |
| aten.quantize_per_tensor.default | exact | point | float32, quint8 | cpu | strided | quant_sparse_csr |  |
| aten.randn.default | exact | source | float32 | cpu | strided | attention, cnn_grad, conv2d, einsum, experts, fused, indexed_grad, linear_algebra, mlp_autograd, normalization, residual, rnn_lstm, sparse, spatial, swiglu_rope, training | Observed output only |
| aten.relu.default | exact | point | float32 | cpu | strided | matmul |  |
| aten.repeat_interleave.Tensor | partial | source | int64 | cpu | strided | quant_sparse_csr | Observed repeat index expansion |
| aten.rsqrt.default | exact | point | float32 | cpu | strided | swiglu_rope |  |
| aten.scatter_add.default | symbolic | scatter | float32, int64 | cpu | strided | collisions | Competing replacements have no inferred winner |
| aten.scatter_reduce.two | symbolic | scatter | float32, int64 | cpu | strided | collisions | Competing replacements have no inferred winner |
| aten.select.int | exact | map | float32 | cpu | strided | precision, rnn_lstm |  |
| aten.sigmoid_.default | exact | point | float32 | cpu | strided | rnn_lstm |  |
| aten.silu.default | exact | point | float32 | cpu | strided | residual, swiglu_rope |  |
| aten.silu_backward.default | exact | point | float32 | cpu | strided | residual |  |
| aten.sin.default | exact | point | float32 | cpu | strided | complex, swiglu_rope |  |
| aten.slice.Tensor | exact | map | float32, int64 | cpu | strided | aliases, cache, experts |  |
| aten.sort.stable | exact | order | float32, int64 | cpu | strided | lookup | Observed indices select winners |
| aten.split.Tensor | exact | assemble | float32 | cpu | strided | cache |  |
| aten.sqrt.default | exact | point | float32 | cpu | strided | training |  |
| aten.squeeze.dim | exact | map | float32 | cpu | strided | einsum |  |
| aten.stack.default | exact | assemble | float32 | cpu | strided | reduce_combine, rnn_lstm, swiglu_rope |  |
| aten.sub.Tensor | exact | point | float32 | cpu | strided | linear_algebra, swiglu_rope |  |
| aten.sum.default | symbolic | reduce | float32 | cpu | strided | cnn_grad, indexed_grad |  |
| aten.sum.dim_IntList | symbolic | reduce | float32 | cpu | strided | mlp_autograd, reduce_combine, residual, training |  |
| aten.t.default | exact | map | float32 | cpu | strided | aliases, attention, cache, experts, mlp_autograd, residual, rnn_lstm, training, transformer |  |
| aten.tanh.default | exact | point | float32 | cpu | strided | mlp_autograd, rnn_lstm |  |
| aten.tanh_.default | exact | point | float32 | cpu | strided | rnn_lstm |  |
| aten.tanh_backward.default | partial | opaque | float32 | cpu | strided | mlp_autograd | Explicit output buffer |
| aten.transpose.int | exact | map | float32 | cpu | strided | permute_view, transformer |  |
| aten.tril.default | exact | map | bool | cpu | strided | transformer |  |
| aten.unbind.int | exact | assemble | float32 | cpu | strided | fused, swiglu_rope, transformer |  |
| aten.uniform_.default | exact | source | float32 | cpu | strided | cache, experts, mlp_autograd, residual, rnn_lstm, training, transformer | Observed output only |
| aten.unsafe_split.Tensor | exact | assemble | float32 | cpu | strided | rnn_lstm |  |
| aten.unsqueeze.default | exact | map | bool, float32 | cpu | strided | einsum, swiglu_rope, transformer |  |
| aten.upsample_bilinear2d.default | compositional | interpolate | float32 | cpu | strided | spatial | Conceptual sample weights |
| aten.view.default | exact | map | float32, int64 | cpu | strided | collisions, einsum, experts, lookup, mlp_autograd, permute_view, rank, reduce_combine, residual, swiglu_rope, training, transformer |  |
| aten.view_as_real.default | exact | map | complex64, float32 | cpu | strided | complex |  |
| aten.zeros.default | exact | source | float32 | cpu | strided | cache, rnn_lstm, sparse | Observed output only |
| aten.zeros_like.default | exact | source | float32 | cpu | strided | collisions, experts, training | Observed output only |
