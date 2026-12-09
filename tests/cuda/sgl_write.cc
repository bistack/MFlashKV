// Multi-request scatter write test. One batch writes up to kQueueDepth - 1
// blocks, one page per request, so the write path builds multi-page WQEs.
// It writes to the SSD: the blocks must be ones that may be overwritten.
//   sgl_write RUN_DIRECTORY GPU HCA GID_INDEX BLOCKS_FILE SHARED|PERPAGE SEED
#include "common.hpp"
#include "sgl_sq_dump.h"
#include <charconv>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::cuda;

namespace {
constexpr uint32_t kRdmaWrite = 0x08;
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
// splitmix64 stream over (seed, index, block), behind a 64-byte readable header.
void fill_page(uint8_t* page, uint32_t seed, uint32_t index, uint64_t block) {
    uint64_t x = uint64_t(seed) * 0x9E3779B97F4A7C15ull ^ uint64_t(index) * 0xBF58476D1CE4E5B9ull ^
                 block * 0x94D049BB133111EBull;
    for (uint32_t k = 0; k < kBlockBytes / 8; ++k) {
        x += 0x9E3779B97F4A7C15ull;
        uint64_t z = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        memcpy(page + k * 8, &(z ^= z >> 31), 8);
    }
    char header[64] = {};
    std::snprintf(header, sizeof(header), "MFLASHKV-WRITE seed=%u request=%u block=%llu", seed, index,
                  (unsigned long long)block);
    memcpy(page, header, sizeof(header));
}
// The payload of a write batch leaves in RDMA_WRITEs to the data pool. A WQE
// with several segments carries one page per segment; a single segment carries
// its whole length.
void print_data_writes(const WqeInfo* wqes, const SqView& view) {
    uint32_t writes = 0, pages = 0;
    std::string per_wqe;
    for (uint32_t i = 0; i < view.recorded; ++i) {
        const WqeInfo& w = wqes[i];
        if (w.opcode != kRdmaWrite || !w.data)
            continue;
        const uint32_t in_wqe = w.ds > 3 ? w.ds - 2 : w.bytes / kBlockBytes;
        std::printf("SQ[%u] wqebb=%u wqe_idx=%u opcode=0x%02x RDMA_WRITE ds=%u bytes=%u flags=0x%02x pages=%u\n",
                    i, w.wqebb, w.wqe_idx, w.opcode, w.ds, w.bytes, w.fm_ce_se, in_wqe);
        per_wqe += (writes ? " " : "") + std::to_string(in_wqe);
        pages += in_wqe;
        ++writes;
    }
    std::printf("data writes: %u WQEs, %u pages, pages per WQE: %s\n", writes, pages, per_wqe.c_str());
    if (view.truncated)
        std::printf("note: more than %u WQEs were posted; the list above is cut off\n", view.recorded);
    if (view.posted > view.ring)
        std::printf("note: the send queue wrapped (%llu of %u entries posted)\n", (unsigned long long)view.posted,
                    view.ring);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr,
                     "Usage: sgl_write RUN_DIRECTORY GPU HCA GID_INDEX BLOCKS_FILE SHARED|PERPAGE SEED\n");
        return 2;
    }
    const std::string dir = argv[1];
    const bool shared = !std::strcmp(argv[6], "SHARED"), perpage = !std::strcmp(argv[6], "PERPAGE");
    const char* seed_end = argv[7] + std::strlen(argv[7]);
    uint32_t seed = 0;
    const auto seed_parsed = std::from_chars(argv[7], seed_end, seed);
    io::IoContext* context = nullptr;
    io::IoLink link;
    Descriptor d;
    std::vector<Allocation> allocations;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    int exit_code = 0;
    try {
        if (shared == perpage || seed_parsed.ec != std::errc{} || seed_parsed.ptr != seed_end)
            throw std::runtime_error("REG must be SHARED or PERPAGE and SEED an unsigned 32-bit number");
        std::vector<uint64_t> blocks;
        {
            std::ifstream file(argv[5]);
            for (uint64_t block; file >> block;)
                blocks.push_back(block);
            if (blocks.empty() || blocks.size() > io::kQueueDepth - 1)
                throw std::runtime_error("BLOCKS_FILE must list 1 to kQueueDepth-1 blocks");
            // Write block uniqueness is a caller invariant of the library.
            if (std::set<uint64_t>(blocks.begin(), blocks.end()).size() != blocks.size())
                throw std::runtime_error("BLOCKS_FILE must not repeat a block");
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

        std::vector<uint8_t> pattern(size_t(n) * kBlockBytes);
        for (uint32_t i = 0; i < n; ++i)
            fill_page(pattern.data() + size_t(i) * kBlockBytes, seed, i, blocks[i]);
        // The pages the SSD must end up holding, in request order.
        example::save(dir + "/sgl_pattern.bin", pattern.data(), pattern.size());

        // SHARED: one registration covers all pages, so they are contiguous and
        // the library posts one RDMA_WRITE for the whole batch. PERPAGE: every
        // page is its own allocation and registration, so the payload leaves
        // in scatter WQEs.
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
            const uint8_t* source = pattern.data() + size_t(i) * kBlockBytes;
            example::check(cudaMemcpy(allocation.memory, source, size_t(pages) * kBlockBytes, cudaMemcpyHostToDevice));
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
        int rc = io::submit_batches(d.batch, 1, stream, Operation::Write);
        if (!rc)
            rc = io::finish_batches(d.batch, 1, stream);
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

        // The source pages are only read by the NIC, so they must still hold
        // their patterns.
        std::vector<uint8_t> data(size_t(n) * kBlockBytes);
        for (const Allocation& allocation : allocations) {
            const size_t bytes = size_t(allocation.pages) * kBlockBytes;
            uint8_t* page = data.data() + size_t(allocation.first_page) * kBlockBytes;
            example::check(cudaMemcpy(page, allocation.memory, bytes, cudaMemcpyDeviceToHost));
        }
        const bool sources_unchanged = data == pattern;
        uint32_t codes[5] = {};
        std::set<uint32_t> keys;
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
        for (uint32_t i = 0; i < n; ++i)
            if (results[i].code != IoCode::Success)
                std::fprintf(stderr, "request %u (block %llu): %s sct=%u sc=%u\n", i,
                             (unsigned long long)blocks[i], code_name(results[i].code), results[i].nvme_sct,
                             results[i].nvme_sc);
        std::printf(
            "summary: n=%u registration=%s seed=%u success=%u nvme_error=%u transport_error=%u "
            "not_completed=%u pending=%u distinct_lkeys=%zu sources_unchanged=%u fault=%u\n",
            n, shared ? "shared" : "perpage", seed, codes[unsigned(IoCode::Success)],
            codes[unsigned(IoCode::NvmeError)], codes[unsigned(IoCode::TransportError)],
            codes[unsigned(IoCode::NotCompleted)], codes[unsigned(IoCode::Pending)], keys.size(),
            sources_unchanged, state.state.fault);
        print_data_writes(wqes, view);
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
