#include <cnnl.h>
#include <cnnl_extra.h>
#include <cnrt.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string error;

void cnnl_check(cnnlStatus_t status, const char *operation) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": CNNL status " + std::to_string(status));
}
void cnrt_check(cnrtRet_t status, const char *operation) {
  if (status != CNRT_RET_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": CNRT status " + std::to_string(status));
}
#define CNNL(call) cnnl_check((call), #call)
#define CNRT(call) cnrt_check((call), #call)

struct Operation {
  int kind = 0;
  int batches = 1, chunks = 0, heads = 0, state_width = 0;
  cnrtQueue_t queue = nullptr;
  cnnlHandle_t handle = nullptr;
  cnnlTensorDescriptor_t x = nullptr, y = nullptr, z = nullptr, out = nullptr;
  cnnlActivationDescriptor_t activation = nullptr;
  cnnlTransformerAttentionDescriptor_t attention = nullptr;
  cnnlMatMulDescriptor_t matmul = nullptr;
  cnnlMatMulAlgo_t algorithm = nullptr;
  cnnlMatMulHeuristicResult_t heuristic = nullptr;
  cnnlOpTensorDescriptor_t state_update = nullptr;
  cnnlTransposeDescriptor_t gate_transpose = nullptr;
  cnnlTensorDescriptor_t packed_gate_desc = nullptr;
  void *gates = nullptr, *packed_gates = nullptr;
  void *workspace = nullptr;
  size_t workspace_size = 0;

  ~Operation() {
    if (gates) cnrtFree(gates);
    if (packed_gates) cnrtFree(packed_gates);
    if (workspace) cnrtFree(workspace);
    if (state_update) cnnlDestroyOpTensorDescriptor(state_update);
    if (gate_transpose) cnnlDestroyTransposeDescriptor(gate_transpose);
    if (packed_gate_desc) cnnlDestroyTensorDescriptor(packed_gate_desc);
    if (heuristic) cnnlDestroyMatMulHeuristicResult(heuristic);
    if (algorithm) cnnlMatMulAlgoDestroy(algorithm);
    if (matmul) cnnlMatMulDescDestroy(matmul);
    if (activation) cnnlDestroyActivationDescriptor(activation);
    if (attention) cnnlDestroyTransformerAttentionDescriptor(attention);
    if (out) cnnlDestroyTensorDescriptor(out);
    if (z) cnnlDestroyTensorDescriptor(z);
    if (y) cnnlDestroyTensorDescriptor(y);
    if (x) cnnlDestroyTensorDescriptor(x);
    if (handle) cnnlDestroy(handle);
  }
};

void tensor(cnnlTensorDescriptor_t &descriptor, cnnlDataType_t dtype,
            cnnlTensorLayout_t layout, std::initializer_list<int> shape) {
  CNNL(cnnlCreateTensorDescriptor(&descriptor));
  CNNL(cnnlSetTensorDescriptor(descriptor, layout, dtype, shape.size(), shape.begin()));
}

int dimension(int64_t value) {
  if (value <= 0 || value > std::numeric_limits<int>::max())
    throw std::runtime_error("CNNL baseline dimension is outside the descriptor range");
  return static_cast<int>(value);
}
}

extern "C" const char *intent_cnnl_error() { return error.c_str(); }

// Descriptors, heuristic selection, and workspace belong to preparation.
// The queue is supplied and owned by the caller.
extern "C" int intent_cnnl_create(int kind, cnrtQueue_t queue, int bits,
                                   int64_t rows, int64_t columns, int64_t reduction,
                                   int64_t batch, float scale,
                                   void **result) {
  try {
    auto operation = std::make_unique<Operation>();
    operation->kind = kind;
    operation->queue = queue;
    if (bits != 16 && bits != 32) throw std::runtime_error("CNNL baseline dtype is unsupported");
    cnnlDataType_t dtype = bits == 16 ? CNNL_DTYPE_HALF : CNNL_DTYPE_FLOAT;
    const int m = dimension(rows), n = dimension(columns);
    CNNL(cnnlCreate(&operation->handle));
    CNNL(cnnlSetQueue(operation->handle, queue));
    if (kind == 0) {
      tensor(operation->x, dtype, CNNL_LAYOUT_ARRAY, {m, n});
      tensor(operation->out, dtype, CNNL_LAYOUT_ARRAY, {m, n});
      CNNL(cnnlCreateActivationDescriptor(&operation->activation));
      CNNL(cnnlSetActivationDescriptor_v6(operation->activation, CNNL_ACTIVATION_RELU,
          CNNL_ACTIVATION_HIGH_PRECISION, CNNL_PROPAGATE_NAN, 0.0f, 0, 0.0f, 0.0f, true, false));
    } else if (kind == 1) {
      // LOW_DIMENSION normalizes the final dimension of the required 3D view.
      tensor(operation->x, dtype, CNNL_LAYOUT_ARRAY, {1, m, n});
      tensor(operation->out, dtype, CNNL_LAYOUT_ARRAY, {1, m, n});
    } else if (kind == 2) {
      const int k = dimension(reduction);
      tensor(operation->x, dtype, CNNL_LAYOUT_NCHW, {m, k});
      tensor(operation->y, dtype, CNNL_LAYOUT_NCHW, {k, n});
      tensor(operation->out, dtype, CNNL_LAYOUT_NCHW, {m, n});
      CNNL(cnnlSetTensorDescriptorOnchipDataType(operation->out, CNNL_DTYPE_FLOAT));
      CNNL(cnnlMatMulDescCreate(&operation->matmul));
      cnnlDataType_t compute_type = CNNL_DTYPE_FLOAT;
      int32_t disabled = 0;
      CNNL(cnnlSetMatMulDescAttr(operation->matmul, CNNL_MATMUL_DESC_COMPUTE_TYPE,
          &compute_type, sizeof(compute_type)));
      for (auto attribute : {CNNL_MATMUL_DESC_TRANSA, CNNL_MATMUL_DESC_TRANSB,
                             CNNL_MATMUL_USE_BETA, CNNL_MATMUL_ALLOW_TF32})
        CNNL(cnnlSetMatMulDescAttr(operation->matmul, attribute, &disabled, sizeof(disabled)));
      CNNL(cnnlMatMulAlgoCreate(&operation->algorithm));
      CNNL(cnnlCreateMatMulHeuristicResult(&operation->heuristic));
      int returned = 0;
      CNNL(cnnlGetMatMulAlgoHeuristic(operation->handle, operation->matmul,
          operation->x, operation->y, operation->out, operation->out, nullptr,
          1, &operation->heuristic, &returned));
      if (returned != 1) throw std::runtime_error("CNNL returned no matching MatMul algorithm");
      CNNL(cnnlGetMatMulHeuristicResult(operation->heuristic, operation->algorithm,
          &operation->workspace_size));
      if (operation->workspace_size)
        CNRT(cnrtMalloc(&operation->workspace, operation->workspace_size));
    } else if (kind == 3) {
      const int batches = dimension(batch);
      tensor(operation->x, dtype, CNNL_LAYOUT_ARRAY, {batches, m, 1, n});
      tensor(operation->y, dtype, CNNL_LAYOUT_ARRAY, {batches, m, 1, n});
      tensor(operation->z, dtype, CNNL_LAYOUT_ARRAY, {batches, m, 1, n});
      tensor(operation->out, dtype, CNNL_LAYOUT_ARRAY, {batches, m, 1, n});
      CNNL(cnnlCreateTransformerAttentionDescriptor(&operation->attention));
      CNNL(cnnlSetTransformerAttentionDescriptor(operation->attention, CNNL_DTYPE_FLOAT,
          CNNL_ACTIVATION_HIGH_PRECISION, CNNL_ATTN_MASK_CAUSAL, false, 0, scale, true, false));
      CNNL(cnnlSetTransformerAttentionDescriptorAllowTF32(operation->attention, 0));
      CNNL(cnnlSetTransformerAttentionSeqDataLayout(operation->attention, CNNL_SEQDATA_NTBC));
      CNNL(cnnlGetTransformerAttentionWorkspaceSize(operation->handle, operation->attention,
          nullptr, operation->x, operation->y, operation->z, &operation->workspace_size));
      if (operation->workspace_size)
        CNRT(cnrtMalloc(&operation->workspace, operation->workspace_size));
    } else if (kind == 4) {
      if (bits != 32) throw std::runtime_error("CNNL state passing requires FP32 inputs and outputs");
      operation->batches = dimension(batch);
      operation->chunks = dimension(reduction);
      operation->heads = m;
      operation->state_width = n;
      tensor(operation->x, dtype, CNNL_LAYOUT_ARRAY, {m, n});
      tensor(operation->out, dtype, CNNL_LAYOUT_ARRAY, {m, n});
      tensor(operation->y, dtype, CNNL_LAYOUT_ARRAY, {operation->batches, m, operation->chunks});
      tensor(operation->z, dtype, CNNL_LAYOUT_ARRAY, {m, 1});
      tensor(operation->packed_gate_desc, dtype, CNNL_LAYOUT_ARRAY, {operation->batches, operation->chunks, m});
      CNNL(cnnlCreateTransposeDescriptor(&operation->gate_transpose));
      const int permutation[] = {0, 2, 1};
      CNNL(cnnlSetTransposeDescriptor(operation->gate_transpose, 3, permutation));
      CNNL(cnnlCreateOpTensorDescriptor(&operation->state_update));
      CNNL(cnnlSetOpTensorDescriptor(operation->state_update, CNNL_OP_TENSOR_MUL,
          CNNL_DTYPE_FLOAT, CNNL_PROPAGATE_NAN));
      CNNL(cnnlGetOpTensorWorkspaceSize(operation->handle, operation->x, operation->z,
          operation->out, &operation->workspace_size));
      size_t transpose_workspace = 0;
      CNNL(cnnlGetTransposeWorkspaceSize(operation->handle, operation->y,
          operation->gate_transpose, &transpose_workspace));
      if (transpose_workspace > operation->workspace_size) operation->workspace_size = transpose_workspace;
      if (operation->workspace_size)
        CNRT(cnrtMalloc(&operation->workspace, operation->workspace_size));
      CNRT(cnrtMalloc(&operation->gates,
          size_t(operation->batches) * m * operation->chunks * sizeof(float)));
      CNRT(cnrtMalloc(&operation->packed_gates,
          size_t(operation->batches) * m * operation->chunks * sizeof(float)));
    } else {
      throw std::runtime_error("unknown CNNL baseline operation");
    }
    *result = operation.release();
    return 0;
  } catch (const std::exception &exception) {
    error = exception.what();
    return 1;
  }
}

extern "C" int intent_cnnl_launch(void *context, const void *x, const void *y, const void *z, void *out, void *final_state) {
  try {
    auto &operation = *static_cast<Operation *>(context);
    if (operation.kind == 0) {
      CNNL(cnnlActivationForward(operation.handle, operation.activation,
          nullptr, operation.x, x, nullptr, operation.out, out));
    } else if (operation.kind == 1) {
      CNNL(cnnlSoftmaxForward_v2(operation.handle, CNNL_SOFTMAX_ACCURATE,
          CNNL_SOFTMAX_MODE_LOW_DIMENSION, CNNL_COMPUTATION_HIGH_PRECISION,
          nullptr, operation.x, x, nullptr, operation.out, out));
    } else if (operation.kind == 2) {
      const float alpha = 1.0f, beta = 0.0f;
      CNNL(cnnlMatMul_v2(operation.handle, operation.matmul, operation.algorithm,
          &alpha, operation.x, x, operation.y, y, &beta, operation.out, out,
          operation.workspace, operation.workspace_size, operation.out, out));
    } else if (operation.kind == 3) {
      CNNL(cnnlTransformerAttention(operation.handle, operation.attention, nullptr,
          operation.x, x, operation.y, y, operation.z, z,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, operation.workspace, operation.workspace_size,
          nullptr, nullptr, operation.out, out));
    } else {
      CNNL(cnnlExp_v2(operation.handle, CNNL_COMPUTATION_HIGH_PRECISION,
          operation.y, y, operation.y, operation.gates));
      CNNL(cnnlTranspose_v2(operation.handle, operation.gate_transpose,
          operation.y, operation.gates, operation.packed_gate_desc, operation.packed_gates,
          operation.workspace, operation.workspace_size));
      const float one = 1.0f;
      const size_t elements = size_t(operation.heads) * operation.state_width;
      const size_t bytes = elements * sizeof(float);
      for (int batch = 0; batch < operation.batches; ++batch) {
        float *previous = static_cast<float *>(out) + size_t(batch) * operation.chunks * elements;
        CNRT(cnrtMemcpyAsync(previous, const_cast<float *>(static_cast<const float *>(z) + size_t(batch) * elements),
            bytes, operation.queue, cnrtMemcpyDevToDev));
        for (int chunk = 0; chunk < operation.chunks; ++chunk) {
          float *next = chunk + 1 == operation.chunks
              ? static_cast<float *>(final_state) + size_t(batch) * elements : previous + elements;
          CNRT(cnrtMemcpyAsync(next,
              const_cast<float *>(static_cast<const float *>(x) + (size_t(batch) * operation.chunks + chunk) * elements),
              bytes, operation.queue, cnrtMemcpyDevToDev));
          // beta*C retains the chunk contribution while the two inputs supply
          // the previous state and its per-head decay. Each next incoming state
          // is written directly into its required output slice.
          CNNL(cnnlOpTensor(operation.handle, operation.state_update,
              &one, operation.x, previous,
              &one, operation.z, static_cast<float *>(operation.packed_gates) +
                  (size_t(batch) * operation.chunks + chunk) * operation.heads,
              operation.workspace, operation.workspace_size, &one, operation.out, next));
          previous = next;
        }
      }
    }
    return 0;
  } catch (const std::exception &exception) {
    error = exception.what();
    return 1;
  }
}

extern "C" void intent_cnnl_destroy(void *context) { delete static_cast<Operation *>(context); }
