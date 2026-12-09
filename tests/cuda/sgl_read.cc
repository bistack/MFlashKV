// Multi-request scatter read test. One batch reads up to kQueueDepth - 1 blocks,
// each into a page of its own, so the read path builds multi-page scatter WQEs.
// It is read-only on the SSD.
//   sgl_read RUN_DIRECTORY GPU HCA GID_INDEX BLOCKS_FILE SHARED|PERPAGE FUSED|PIPELINED
#include "common.hpp"
#include "sgl_sq_dump.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::cuda;

namespace {
struct Allocation {
    uint8_t* memory;
    uint32_t first_page, pages;
};
struct Descriptor { // device-side inputs of the one batch
    IoRequest* requests = nullptr;
    uint32_t* count = nullptr;
    IoStatus* results = nullptr;
    IoBatch* batch = nullptr;
};
const char* code_name(IoCode code) {
    switch (code) {
    case IoCode::Pending: return "pending";
    case IoCode::Success: return "success";
    case IoCode::NvmeError: return "nvme_error";
    case IoCode::TransportError: return "transport_error";
    case IoCode::NotCompleted: return "not_completed";
    }
    return "unknown";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr,
                     "Usage: sgl_read RUN_DIRECTORY GPU HCA GID_INDEX BLOCKS_FILE SHARED|PERPAGE FUSED|PIPELINED\n");
        return 2;
    }
    const std::string dir = argv[1];
    const bool shared = !std::strcmp(argv[6], "SHARED"), perpage = !std::strcmp(argv[6], "PERPAGE");
    const bool fused = !std::strcmp(argv[7], "FUSED"), pipelined = !std::strcmp(argv[7], "PIPELINED");
    io::IoContext* context = nullptr;
    io::IoLink link;
    Descriptor d;
    std::vector<Allocation> allocations;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    int exit_code = 0;
    try {
        if ((shared == perpage) || (fused == pipelined))
            throw std::runtime_error("REG must be SHARED or PERPAGE and POLICY must be FUSED or PIPELINED");
        std::vector<uint64_t> blocks;
        {
            std::ifstream file(argv[5]);
            for (uint64_t block; file >> block;)
                blocks.push_back(block);
            if (blocks.empty() || blocks.size() > io::kQueueDepth - 1)
                throw std::runtime_error("BLOCKS_FILE must list 1 to kQueueDepth-1 blocks");
        }
        const uint32_t n = uint32_t(blocks.size());
        io::ContextOptions options;
        options.gpu = std::stoi(argv[2]);
        options.hca = argv[3];
        options.gid_index = std::stoi(argv[4]);
        example::check(io::create_context(options, &context), "create_context");
        io::LinkOptions remote;
        std::ifstream target(dir + "/target.bin", std::ios::binary);
        if (!target.read(reinterpret_cast<char*>(&remote.endpoint), sizeof(remote.endpoint)))
            throw std::runtime_error("Cannot read " + dir + "/target.bin");
        mflashkv_endpoint peer{};
        example::check(io::prepare_link(context, remote, &link, &peer), "prepare_link");
        for (const uint64_t block : blocks)
            if (block >= link.remote.nvme.block_count)
                throw std::runtime_error("A block lies outside the link's range");
        example::save(dir + "/peer.bin", &peer, sizeof(peer));
        std::fprintf(stderr, "Connect peer.bin on the target, then press Enter.\n");
        if (std::getchar() == EOF)
            throw std::runtime_error("Missing target connection acknowledgement");
        example::check(io::activate_link(&link), "activate_link");

        // SHARED: one registration covers all pages. PERPAGE: every page is its own
        // allocation and registration, so the scatter segments carry distinct keys.
        std::vector<io::IoBuffer> buffers(n);
        std::vector<IoRequest> requests(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (shared && i) {
                requests[i] = {blocks[i], allocations[0].memory + size_t(i) * kBlockBytes, requests[0].lkey};
                continue;
            }
            const uint32_t pages = shared ? n : 1;
            Allocation allocation{nullptr, i, pages};
            example::check(cudaMalloc(&allocation.memory, size_t(pages) * kBlockBytes));
            allocations.push_back(allocation);
            // Pages start with a pattern, so one the SSD never filled stands out.
            example::check(cudaMemset(allocation.memory, 0xa5, size_t(pages) * kBlockBytes));
            example::check(io::register_buffer(context, allocation.memory, size_t(pages) * kBlockBytes,
                                               &buffers[i]),
                           "register_buffer");
            requests[i] = {blocks[i], allocation.memory, buffers[i].view.lkey};
        }

        std::vector<IoStatus> results(n);
        const size_t results_bytes = size_t(n) * sizeof(IoStatus);
        example::check(cudaMalloc(&d.requests, n * sizeof(IoRequest)));
        example::check(cudaMalloc(&d.count, sizeof(uint32_t)));
        example::check(cudaMalloc(&d.results, results_bytes));
        example::check(cudaMalloc(&d.batch, sizeof(IoBatch)));
        const IoBatch batch{link.device, {d.requests, d.count, n}, d.results};
        example::check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        example::check(cudaMemcpyAsync(d.requests, requests.data(), n * sizeof(IoRequest),
                                       cudaMemcpyHostToDevice, stream));
        example::check(cudaMemcpyAsync(d.count, &n, sizeof(n), cudaMemcpyHostToDevice, stream));
        example::check(cudaMemcpyAsync(d.batch, &batch, sizeof(batch), cudaMemcpyHostToDevice, stream));
        example::check(cudaStreamSynchronize(stream));
        example::check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        int rc = io::submit_batches(d.batch, 1, stream, Operation::Read);
        if (!rc)
            rc = io::finish_batches(d.batch, 1, stream,
                                    pipelined ? io::ReadPolicy::Pipelined : io::ReadPolicy::Fused);
        const auto capture = cudaStreamEndCapture(stream, &graph);
        example::check(rc, "submit/finish");
        example::check(capture);
        example::check(cudaGraphInstantiate(&exec, graph, 0));
        example::check(cudaGraphLaunch(exec, stream));
        example::check(
            cudaMemcpyAsync(results.data(), d.results, results_bytes, cudaMemcpyDeviceToHost, stream));
        example::check(cudaStreamSynchronize(stream));

        io::DeviceLink state{};
        // A DEPTH=256 queue pair is too small to post more WQEs than this per run.
        WqeInfo wqes[256];
        SqView view{};
        example::check(cudaMemcpy(&state, link.device, sizeof(state), cudaMemcpyDeviceToHost));
        example::check(sgl_dump_sq(link.device, wqes, 256, &view, stream));

        uint32_t codes[5] = {}, pattern = 0;
        std::set<uint32_t> keys;
        std::vector<uint8_t> data(size_t(n) * kBlockBytes);
        for (const Allocation& allocation : allocations) {
            const size_t bytes = size_t(allocation.pages) * kBlockBytes;
            uint8_t* page = data.data() + size_t(allocation.first_page) * kBlockBytes;
            example::check(cudaMemcpy(page, allocation.memory, bytes, cudaMemcpyDeviceToHost));
            for (uint32_t i = 0; i < allocation.pages; ++i, page += kBlockBytes)
                pattern += std::all_of(page, page + kBlockBytes, [](uint8_t b) { return b == 0xa5; });
        }
        for (const IoStatus& status : results)
            ++codes[unsigned(status.code)];
        for (const IoRequest& request : requests)
            keys.insert(request.lkey);
        const auto& s = state.statistics;
        std::fprintf(stderr,
                     "statistics: submitted=%llu data_reads=%llu cq_reads=%llu rdma_ops=%llu batches=%llu "
                     "failures=%llu sq_tail=%u cq_head=%u\n",
                     (unsigned long long)s.nvme_submitted, (unsigned long long)s.data_reads,
                     (unsigned long long)s.cq_reads, (unsigned long long)s.rdma_ops,
                     (unsigned long long)s.batches, (unsigned long long)s.failures, state.state.nvme.sq_tail,
                     state.state.nvme.cq_head);
        example::save(dir + "/sgl_pages.bin", data.data(), data.size()); // pages in request order
        const uint32_t scatter_pages = sgl_print_sq(wqes, view);
        for (uint32_t i = 0; i < n; ++i)
            if (results[i].code != IoCode::Success)
                std::fprintf(stderr, "request %u (block %llu): %s sct=%u sc=%u\n", i,
                             (unsigned long long)blocks[i], code_name(results[i].code), results[i].nvme_sct,
                             results[i].nvme_sc);
        std::printf(
            "summary: n=%u registration=%s policy=%s success=%u nvme_error=%u transport_error=%u "
            "not_completed=%u pending=%u distinct_lkeys=%zu pages_still_pattern=%u fault=%u "
            "scatter_pages=%u data_reads=%llu\n",
            n, shared ? "shared" : "perpage", pipelined ? "pipelined" : "fused", codes[unsigned(IoCode::Success)],
            codes[unsigned(IoCode::NvmeError)], codes[unsigned(IoCode::TransportError)],
            codes[unsigned(IoCode::NotCompleted)], codes[unsigned(IoCode::Pending)], keys.size(), pattern,
            state.state.fault, scatter_pages, (unsigned long long)s.data_reads);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    // Retire the graph, then let the context release registrations before the pages go.
    if (exec && cudaGraphExecDestroy(exec) != cudaSuccess)
        exit_code = 1;
    if (graph && cudaGraphDestroy(graph) != cudaSuccess)
        exit_code = 1;
    if (context)
        if (int rc = io::close_context(&context)) {
            std::fprintf(stderr, "close_context: %s\n", std::strerror(-rc));
            return 1;
        }
    if (stream && cudaStreamDestroy(stream) != cudaSuccess)
        exit_code = 1;
    for (void* memory : {static_cast<void*>(d.requests), static_cast<void*>(d.count),
                         static_cast<void*>(d.results), static_cast<void*>(d.batch)})
        if (memory && cudaFree(memory) != cudaSuccess)
            exit_code = 1;
    for (const Allocation& allocation : allocations)
        if (cudaFree(allocation.memory) != cudaSuccess)
            exit_code = 1;
    return exit_code;
}
