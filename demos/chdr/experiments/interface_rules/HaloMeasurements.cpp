/** @file HaloMeasurements.cpp
 * @brief Count actual MPI payloads for IPPL HaloCells in this executable only.
 * @details HaloCells posts byte sends, then receives and waits for the entire batch.
 * Keep staged sends live until that wait. The installed MPI is host only. A device
 * buffer is copied only on its own rank. Never stage a complete field.
 */
#include <Kokkos_Core.hpp>

#include <cstdint>
#include <mpi.h>
#include <vector>

namespace chdr::twocolor {
    bool counting          = false;
    std::uint64_t messages = 0, payload = 0;
    double communication = 0;

#ifdef KOKKOS_ENABLE_CUDA
    using Staging = Kokkos::View<unsigned char*, Kokkos::CudaHostPinnedSpace>;
    std::vector<Staging> sendBuffers;
    Staging receiveBuffer;
    size_t inUse = 0;

    /// Restrict the adapter to the byte archives issued by IPPL.
    bool device(const void* address, MPI_Datatype type) {
        cudaPointerAttributes attr{};
        return type == MPI_BYTE && address
               && cudaPointerGetAttributes(&attr, address) == cudaSuccess
               && attr.type == cudaMemoryTypeDevice;
    }
    void transfer(void* to, const void* from, int length, cudaMemcpyKind direction) {
        Kokkos::fence();
        if (cudaMemcpy(to, from, length, direction) != cudaSuccess)
            MPI_Abort(MPI_COMM_WORLD, 7);
    }
#endif

    void clearStaging() {
#ifdef KOKKOS_ENABLE_CUDA
        receiveBuffer = Staging();
        sendBuffers.clear();
#endif
    }
}  // namespace chdr::twocolor

extern "C" int MPI_Isend(const void* buffer, int count, MPI_Datatype type, int to, int tag,
                         MPI_Comm comm, MPI_Request* request) {
    using namespace chdr::twocolor;
    const double start = PMPI_Wtime();
    if (counting && type == MPI_BYTE) {
        ++messages;
        payload += count;
    }
#ifdef KOKKOS_ENABLE_CUDA
    if (device(buffer, type)) {
        if (sendBuffers.size() == inUse)
            sendBuffers.emplace_back();
        auto& slot = sendBuffers[inUse++];
        if (slot.extent(0) < unsigned(count))
            slot = Staging("Outgoing MPI halo", count);
        transfer(slot.data(), buffer, count, cudaMemcpyDeviceToHost);
        buffer = slot.data();
    }
#endif
    int code = PMPI_Isend(buffer, count, type, to, tag, comm, request);
    if (counting)
        communication += PMPI_Wtime() - start;
    return code;
}

extern "C" int MPI_Recv(void* buffer, int count, MPI_Datatype type, int from, int tag,
                        MPI_Comm comm, MPI_Status* status) {
    using namespace chdr::twocolor;
    const double start = PMPI_Wtime();
    void* target       = buffer;
#ifdef KOKKOS_ENABLE_CUDA
    if (device(buffer, type)) {
        if (receiveBuffer.extent(0) < unsigned(count))
            receiveBuffer = Staging("Incoming MPI halo", count);
        target = receiveBuffer.data();
    }
#endif
    int code = PMPI_Recv(target, count, type, from, tag, comm, status);
#ifdef KOKKOS_ENABLE_CUDA
    if (target != buffer && code == MPI_SUCCESS)
        transfer(buffer, target, count, cudaMemcpyHostToDevice);
#endif
    if (counting)
        communication += PMPI_Wtime() - start;
    return code;
}

extern "C" int MPI_Waitall(int count, MPI_Request* requests, MPI_Status* status) {
    using namespace chdr::twocolor;
    const double start = PMPI_Wtime();
    int code           = PMPI_Waitall(count, requests, status);
#ifdef KOKKOS_ENABLE_CUDA
    inUse = 0;
#endif
    if (counting)
        communication += PMPI_Wtime() - start;
    return code;
}
