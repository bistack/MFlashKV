#include "sgl_sq_dump.h"
#include "rdma.cuh"
#include <cstdio>
#include <cstring>
#include <string>

namespace {
constexpr uint32_t kSignaled = DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE;
constexpr uint32_t kFence = DOCA_GPUNETIO_MLX5_WQE_CTRL_FENCE;

__device__ uint32_t load_be32(const unsigned char* p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return doca_gpu_dev_verbs_bswap32(v);
}

__global__ void sgl_walk_sq(mflashkv::cuda::DeviceLink* link, WqeInfo* out, uint32_t max, SqView* view) {
    if (blockIdx.x || threadIdx.x)
        return;
    auto* qp = &link->remote.connection->nic;
    // On a queue pair with no earlier I/O everything posted starts at entry 0.
    const uint64_t posted = link->state.nic.sq_reclaim_index + link->state.nic.sq_pending_blocks;
    const uint32_t data_rkey = link->remote.memory.data.rkey;
    uint32_t count = 0;
    uint64_t at = 0;
    for (; at < posted && count < max;) {
        const auto* w = reinterpret_cast<const unsigned char*>(doca_gpu_dev_verbs_get_wqe_ptr(qp, uint16_t(at)));
        doca_gpu_dev_verbs_wqe_ctrl_seg cseg{};
        memcpy(&cseg, w, sizeof(cseg));
        const uint32_t w0 = doca_gpu_dev_verbs_bswap32(cseg.opmod_idx_opcode);
        const uint32_t opcode = w0 & 0xff, ds = doca_gpu_dev_verbs_bswap32(cseg.qpn_ds) & 0x3f;
        if (!ds)
            break;
        // A scatter WQE starts with control, remote address and local data segments.
        const bool rdma = opcode == DOCA_GPUNETIO_MLX5_OPCODE_RDMA_READ || opcode == MLX5_OPCODE_RDMA_WRITE;
        const uint32_t bytes = rdma ? load_be32(w + 32) : 0;
        out[count++] = {uint32_t(at), (w0 >> DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) & 0xffff, opcode, ds,
                        cseg.fm_ce_se, bytes, rdma && load_be32(w + 24) == data_rkey};
        at += (ds + 3) / 4;
    }
    *view = {count, count == max && at < posted, qp->sq_wqe_num, posted};
}

const char* opcode_name(uint32_t opcode) {
    switch (opcode) {
    case MLX5_OPCODE_RDMA_WRITE: return "RDMA_WRITE";
    case DOCA_GPUNETIO_MLX5_OPCODE_RDMA_READ: return "RDMA_READ";
    case DOCA_GPUNETIO_MLX5_OPCODE_DUMP: return "DUMP";
    default: return "?";
    }
}
} // namespace

cudaError_t sgl_dump_sq(mflashkv::cuda::DeviceLink* link, WqeInfo* out, uint32_t max, SqView* view,
                        cudaStream_t stream) {
    WqeInfo* wqes = nullptr;
    SqView* seen = nullptr;
    cudaError_t e = cudaMalloc(&wqes, size_t(max) * sizeof(WqeInfo));
    if (e == cudaSuccess)
        e = cudaMalloc(&seen, sizeof(SqView));
    if (e == cudaSuccess) {
        sgl_walk_sq<<<1, 1, 0, stream>>>(link, wqes, max, seen);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(out, wqes, size_t(max) * sizeof(WqeInfo), cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(view, seen, sizeof(SqView), cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess)
        e = cudaStreamSynchronize(stream);
    cudaFree(seen);
    cudaFree(wqes);
    return e;
}

uint32_t sgl_print_sq(const WqeInfo* wqes, const SqView& view) {
    uint32_t scatter = 0, total = 0;
    std::string pages;
    for (uint32_t i = 0; i < view.recorded; ++i) {
        const WqeInfo& w = wqes[i];
        // Without CQ_UPDATE a WQE completes only on error.
        std::string flags = w.fm_ce_se & kSignaled ? "signaled" : "on-error";
        if (w.fm_ce_se & kFence)
            flags += "+fence";
        const uint32_t other = w.fm_ce_se & ~(kSignaled | kFence);
        if (other) {
            char extra[16];
            std::snprintf(extra, sizeof(extra), "+0x%02x", other);
            flags += extra;
        }
        std::printf("SQ[%u] wqebb=%u wqe_idx=%u opcode=0x%02x %-10s ds=%u", i, w.wqebb, w.wqe_idx, w.opcode,
                    opcode_name(w.opcode), w.ds);
        if (w.bytes)
            std::printf(" bytes=%u", w.bytes);
        std::printf(" flags=%s\n", flags.c_str());
        if (w.opcode == DOCA_GPUNETIO_MLX5_OPCODE_RDMA_READ && w.data) {
            pages += (scatter ? " " : "") + std::to_string(w.ds - 2);
            total += w.ds - 2;
            ++scatter;
        }
    }
    std::printf("scatter reads: %u WQEs, %u pages, pages per WQE: %s\n", scatter, total, pages.c_str());
    if (view.truncated)
        std::printf("note: more than %u WQEs were posted; the list above is cut off\n", view.recorded);
    if (view.posted > view.ring)
        std::printf("note: the send queue wrapped (%llu of %u entries posted); earlier entries were overwritten\n",
                    (unsigned long long)view.posted, view.ring);
    return total;
}
