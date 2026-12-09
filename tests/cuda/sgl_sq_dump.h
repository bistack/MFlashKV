#pragma once
#include "mflashkv/cuda_link.hpp"
#include <cuda_runtime_api.h>
#include <cstdint>

// Control segment of one WQE as the library left it in the NIC send queue.
struct WqeInfo {
    uint32_t wqebb;   // send-queue entry where the WQE starts
    uint32_t wqe_idx; // WQE counter stored by the library
    uint32_t opcode;  // mlx5 opcode
    uint32_t ds;      // 16-byte segments; a scatter read carries ds - 2 pages
    uint32_t fm_ce_se;
    uint32_t bytes;   // RDMA read/write length
    uint32_t data;    // 1 when the WQE targets the exported data pool
};
struct SqView {
    uint32_t recorded;  // WQEs written to the array
    uint32_t truncated; // 1 when more WQEs were posted than the array holds
    uint32_t ring;      // send-queue entries
    uint64_t posted;    // entries posted since the queue pair was created
};

// Walks the send queue from its first entry and records up to `max` WQEs of a
// queue pair that has carried no earlier I/O.
cudaError_t sgl_dump_sq(mflashkv::cuda::DeviceLink* link, WqeInfo* out, uint32_t max, SqView* view,
                        cudaStream_t stream);
// Prints them, then the page count of every scatter read WQE. Returns the
// pages those WQEs fetch, which the link statistics report as data_reads.
uint32_t sgl_print_sq(const WqeInfo* wqes, const SqView& view);
