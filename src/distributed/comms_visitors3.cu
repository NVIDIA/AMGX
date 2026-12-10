// SPDX-FileCopyrightText: 2011 - 2025 NVIDIA CORPORATION. All Rights Reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

#include <distributed/comms_mpi_hostbuffer_stream.h>//
#include <distributed/comms_mpi_gpudirect.h>//
#include <cassert>//
#include <cutil.h>//
#include <tuple>//

namespace amgx
{

namespace
{
template <typename TConfig>
static void error_vector_too_small(const Vector<TConfig> &v, int required_size)
{
    std::stringstream ss;
    ss << "Vector size too small: not enough space for halo elements." << std::endl;
    ss << "Vector: {tag = " << v.tag << ", " << "size = " << v.size() << "}" << std::endl;
    ss << "Required size: " << required_size << std::endl;
    FatalError(ss.str(), AMGX_ERR_INTERNAL);
}

}//unnamed



//required by do_exchange_halo()
//{
//
//step 1:
//
template<typename TConfig, typename Tb>
void ExcHalo1Functor<TConfig, Tb>::operator()(CommsMPIHostBufferStream<TConfig> &comm)
{
    Tb &b = get_b();
    cudaStream_t stream = get_stream();

    if (b.buffer_size != 0)
    {
        cudaMemcpyAsync(&(b.explicit_host_buffer[0]), b.buffer->raw(), b.buffer_size * sizeof(typename Tb::value_type), cudaMemcpyDefault, stream);
        cudaCheckError();
        cudaStreamSynchronize(stream);
        cudaCheckError();
    }

#ifdef AMGX_WITH_MPI
    const Matrix<TConfig> &m = get_m();
    int neighbors = comm.get_neighbors();
    int bsize = b.get_block_size();
    int num_cols = b.get_num_cols();
    int offset = 0;
    MPI_Comm mpi_comm = comm.get_mpi_comm();

    for (int i = 0; i < neighbors; i++)
    {
        int size = m.manager->getB2Lrings()[i][m_num_rings] * bsize * num_cols;

        if (size != 0)
            MPI_Isend(&(b.explicit_host_buffer[offset]),
                      size * sizeof(typename Tb::value_type),
                      MPI_BYTE,
                      m.manager->neighbors[i],
                      m_tag,
                      mpi_comm,
                      &b.requests[i]);
        else
        {
            MPI_Isend(&(b.host_buffer[0]),
                      size * sizeof(typename Tb::value_type),
                      MPI_BYTE,
                      m.manager->neighbors[i],
                      m_tag,
                      mpi_comm,
                      &b.requests[i]);
        }

        offset += size;
    }

#endif
}

template<typename TConfig, typename Tb>
void ExcHalo1Functor<TConfig, Tb>::operator()(CommsMPIDirect<TConfig> &comm)
{
#ifdef AMGX_WITH_MPI
    Tb &b = get_b();
    const Matrix<TConfig> &m = get_m();
    int bsize = b.get_block_size();
    int neighbors = m.manager->num_neighbors();
    int num_cols = b.get_num_cols();
    int num_rings = get_num_rings();
    MPI_Comm mpi_comm = comm.get_mpi_comm();

    cudaStream_t stream = get_stream();
    cudaStreamSynchronize(stream);
    cudaCheckError();

    //#####################################################################
    //#     RULE: for send use what Hostbuffer copies from, in step 1;    #
    //#               start position: where it starts copying from;       #
    //#               size: same as for hostbuffer;                       #
    //#                                                                   #
    //#           for recv use what Hostbuffer copies into, in step 3;    #
    //#               start position: where it starts copying to;         #
    //#               size: same as for hostbuffer;                       #
    //#####################################################################
    for (int i = 0; i < neighbors; i++)
    {
        int size = m.manager->getB2Lrings()[i][num_rings] * bsize * num_cols;
        MPI_Isend(b.linear_buffers[i],
                  size * sizeof(typename Tb::value_type),
                  MPI_BYTE,
                  m.manager->neighbors[i],
                  m_tag,
                  mpi_comm,
                  &b.requests[i]);
    }

#endif
}

//step 2:
//
template<typename TConfig, typename Tb>
void ExcHalo2Functor<TConfig, Tb>::operator()(CommsMPIHostBufferStream<TConfig> &comm)
{
#ifdef AMGX_WITH_MPI
    Tb &b = get_b();
    const Matrix<TConfig> &m = get_m();
    int num_rings = get_num_rings();
    int neighbors = comm.get_neighbors();
    int bsize = b.get_block_size();
    int num_cols = b.get_num_cols();
    int offset = 0;
    MPI_Comm mpi_comm = comm.get_mpi_comm();

    for (int i = 0; i < neighbors; i++)
    {
        // Count total size to receive from one neighbor
        int size = 0;

        for (int j = 0; j < num_rings; j++)
        {
            size += (m.manager->halo_offset(j * neighbors + i + 1) - m.manager->halo_offset(j * neighbors + i)) * bsize * num_cols;
        }

        if (size != 0)
            MPI_Irecv(&(b.explicit_host_buffer[b.buffer_size + offset]),
                      size * sizeof(typename Tb::value_type),
                      MPI_BYTE,
                      m.manager->neighbors[i],
                      m.manager->neighbors[i],
                      mpi_comm,
                      &b.requests[neighbors + i]);
        else
            MPI_Irecv(&(b.host_buffer[0]),
                      size * sizeof(typename Tb::value_type),
                      MPI_BYTE,
                      m.manager->neighbors[i],
                      m.manager->neighbors[i],
                      mpi_comm,
                      &b.requests[neighbors + i]);

        offset += size;
        int required_size = m.manager->halo_offset(0) * bsize * num_cols + offset;

        if (required_size > b.size())
        {
            error_vector_too_small(b, required_size);
        }
    }

    get_offset() = offset;
#endif
}

template<typename TConfig, typename Tb>
void ExcHalo2Functor<TConfig, Tb>::operator()(CommsMPIDirect<TConfig> &comm)
{
#ifdef AMGX_WITH_MPI
    Tb &b = get_b();
    const Matrix<TConfig> &m = get_m();
    int num_rings = get_num_rings();
    int bsize = b.get_block_size();
    int neighbors = m.manager->num_neighbors();
    int num_cols = b.get_num_cols();
    int offset = 0;
    MPI_Comm mpi_comm = comm.get_mpi_comm();
    //#####################################################################
    //#     RULE: for send use what Hostbuffer copies from, in step 1;    #
    //#               start position: where it starts copying from;       #
    //#               size: same as for hostbuffer;                       #
    //#                                                                   #
    //#           for recv use what Hostbuffer copies into, in step 3;    #
    //#               start position: where it starts copying to;         #
    //#               size: same as for hostbuffer;                       #
    //#####################################################################
    for (int i = 0; i < neighbors; i++)
    {
        // Count total size to receive from one neighbor
        int size = 0;

        for (int j = 0; j < num_rings; j++)
        {
            size += (m.manager->halo_offset(j * neighbors + i + 1) - m.manager->halo_offset(j * neighbors + i)) * bsize * num_cols;
        }

        MPI_Irecv(b.buffer->raw() + b.buffer_size + offset,
                  size * sizeof(typename Tb::value_type),
                  MPI_BYTE,
                  m.manager->neighbors[i],
                  m.manager->neighbors[i],
                  mpi_comm,
                  &b.requests[neighbors + i]);
        offset += size;
        int required_size =  m.manager->halo_offset(i) * bsize * num_cols + size;

        if (required_size > b.size())
        {
            error_vector_too_small(b, required_size);
        }

        get_offset() = offset;
    }

#endif
}

//step 3:
//
#ifdef AMGX_WITH_MPI
namespace
{
template<typename TConfig, typename Tb>
bool copy_received_halo_to_vector_async(Tb &b,
                                        const Matrix<TConfig> &m,
                                        const typename Tb::value_type *recv_base,
                                        int neighbors,
                                        int num_rings,
                                        int offset,
                                        cudaStream_t stream)
{
    typedef typename Tb::value_type value_type;
    int bsize = b.get_block_size();
    int num_cols = b.get_num_cols();
    bool copied = false;

    if (num_rings == 1)
    {
        if (num_cols == 1)
        {
            if (offset != 0)
            {
                cudaMemcpyAsync(b.raw() + m.manager->halo_offset(0) * bsize, recv_base, offset * sizeof(value_type), cudaMemcpyDefault, stream);
                cudaCheckError();
                copied = true;
            }
        }
        else
        {
            int lda = b.get_lda();
            const value_type *rank_start = recv_base;

            for (int i = 0; i < neighbors; ++i)
            {
                int halo_size = m.manager->halo_offset(i + 1) - m.manager->halo_offset(i);

                if (halo_size != 0)
                {
                    for (int s = 0; s < num_cols; ++s)
                    {
                        value_type *halo_start = b.raw() + lda * s + m.manager->halo_offset(i);
                        const value_type *received_halo = rank_start + s * halo_size;
                        cudaMemcpyAsync(halo_start, received_halo, halo_size * sizeof(value_type), cudaMemcpyDefault, stream);
                        cudaCheckError();
                        copied = true;
                    }
                }

                rank_start += num_cols * halo_size;
            }
        }
    }
    else
    {
        if (num_cols != 1)
        {
            FatalError("num_rings != 1 && num_cols != 1 not supported\n", AMGX_ERR_NOT_IMPLEMENTED);
        }

        int ring_offset = 0;

        // Copy into b, one neighbor at a time, one ring at a time
        for (int i = 0; i < neighbors; i++)
        {
            for (int j = 0; j < num_rings; j++)
            {
                int size = m.manager->halo_offset(j * neighbors + i + 1) * bsize - m.manager->halo_offset(j * neighbors + i) * bsize;

                if (size != 0)
                {
                    cudaMemcpyAsync(b.raw() + m.manager->halo_offset(j * neighbors + i) * bsize, recv_base + ring_offset, size * sizeof(value_type), cudaMemcpyDefault, stream);
                    cudaCheckError();
                    copied = true;
                }

                ring_offset += size;
            }
        }
    }

    return copied;
}
} // namespace
#endif

template<typename TConfig, typename Tb>
void ExcHalo3Functor<TConfig, Tb>::operator()(CommsMPIHostBufferStream<TConfig> &comm)
{
#ifdef AMGX_WITH_MPI
    Tb &b = get_b();
    cudaStream_t stream = get_stream();
    const Matrix<TConfig> &m = get_m();
    int num_rings = get_num_rings();
    int neighbors = comm.get_neighbors();
    int offset = get_offset();
    typedef typename Tb::value_type value_type;
    b.in_transfer = IDLE;

    const value_type *recv_base = (b.explicit_host_buffer != NULL) ? &(b.explicit_host_buffer[b.buffer_size]) : NULL;
    if (copy_received_halo_to_vector_async(b, m, recv_base, neighbors, num_rings, offset, stream))
    {
        // Complete H2D DMA before returning so explicit_host_buffer can be safely reused
        // on back-to-back blocking exchanges (including receive-only ranks with buffer_size == 0).
        cudaStreamSynchronize(stream);
        cudaCheckError();
    }
#endif
}

template<typename TConfig, typename Tb>
void ExcHalo3Functor<TConfig, Tb>::operator()(CommsMPIDirect<TConfig> &comm)
{
#ifdef AMGX_WITH_MPI
    Tb &b = get_b();
    cudaStream_t stream = get_stream();
    b.in_transfer = IDLE;

    const Matrix<TConfig> &m = get_m();
    int num_rings = get_num_rings();
    int neighbors = comm.get_neighbors();
    int offset = get_offset();
    typedef typename Tb::value_type value_type;

    const value_type *recv_base = (b.buffer != NULL) ? (b.buffer->raw() + b.buffer_size) : NULL;
    if (copy_received_halo_to_vector_async(b, m, recv_base, neighbors, num_rings, offset, stream))
    {
        cudaStreamSynchronize(stream);
        cudaCheckError();
    }
#endif
}
//} end do_exchange_halo()

//do_exchange_halo_async():
//{
//step 2:
//
template<typename TConfig, typename Tb>
void ExcHalo2AsyncFunctor<TConfig, Tb>::operator()(CommsMPIHostBufferStream<TConfig> &comm)
{
#ifdef AMGX_WITH_MPI
    Tb &b = get_b();
    const Matrix<TConfig> &m = get_m();
    int neighbors = comm.get_neighbors();
    int bsize = b.get_block_size();
    int num_cols = b.get_num_cols();
    int offset = 0;
    int tag = get_tag();
    MPI_Comm mpi_comm = comm.get_mpi_comm();

    for (int i = 0; i < neighbors; i++)
    {
        int size = (m.manager->halo_offset(i + 1) - m.manager->halo_offset(i)) * bsize * num_cols;

        if (size != 0)
            MPI_Irecv(&(b.explicit_host_buffer[b.buffer_size + offset]),
                      size * sizeof(typename Tb::value_type),
                      MPI_BYTE,
                      m.manager->neighbors[i],
                      tag,
                      mpi_comm,
                      &b.requests[neighbors + i]);
        else
        {
            MPI_Irecv(&(b.host_buffer[0]),
                      size * sizeof(typename Tb::value_type),
                      MPI_BYTE,
                      m.manager->neighbors[i],
                      tag,
                      mpi_comm,
                      &b.requests[neighbors + i]);
        }

        offset += size;
        int required_size = m.manager->halo_offset(0) * bsize * num_cols + offset;

        if (required_size > b.size())
        {
            error_vector_too_small(b, required_size);
        }
    }

#endif
}

template<typename TConfig, typename Tb>
void ExcHalo2AsyncFunctor<TConfig, Tb>::operator()(CommsMPIDirect<TConfig> &comm)
{
    //#####################################################################
    //#     RULE: for send use what Hostbuffer copies from, in step 1;    #
    //#               start position: where it starts copying from;       #
    //#               size: same as for hostbuffer;                       #
    //#                                                                   #
    //#           for recv use what Hostbuffer copies into, in step 3;    #
    //#               start position: where it starts copying to;         #
    //#               size: same as for hostbuffer;                       #
    //#####################################################################
#ifdef AMGX_WITH_MPI
    Tb &b = get_b();
    const Matrix<TConfig> &m = get_m();
    int bsize = b.get_block_size();
    int neighbors = m.manager->num_neighbors();
    int tag = get_tag();
    int num_cols = b.get_num_cols();
    int offset = 0;
    MPI_Comm mpi_comm = comm.get_mpi_comm();

    for (int i = 0; i < neighbors; i++)
    {
        int size = (m.manager->halo_offset(i + 1) - m.manager->halo_offset(i)) * bsize * num_cols;
        MPI_Irecv(b.raw() + m.manager->halo_offset(0)*bsize + offset,
                  size * sizeof(typename Tb::value_type),
                  MPI_BYTE,
                  m.manager->neighbors[i],
                  tag,
                  mpi_comm,
                  &b.requests[neighbors + i]);
        offset += size;
        int required_size = m.manager->halo_offset(i) * bsize * num_cols + size;

        if (required_size > b.size())
        {
            error_vector_too_small(b, required_size);
        }
    }

#endif
}

//step 3:
//
template<typename TConfig, typename Tb>
void ExcHalo3AsyncFunctor<TConfig, Tb>::operator()(CommsMPIHostBufferStream<TConfig> &comm)
{
    Tb &b = get_b();
    cudaStream_t stream = get_stream();
    const Matrix<TConfig> &m = get_m();
    int num_rings = get_num_rings();
    int neighbors = comm.get_neighbors();
    int bsize = b.get_block_size();
    int num_cols = b.get_num_cols();
    int offset = get_offset();
    typedef typename Tb::value_type value_type;
#ifdef AMGX_WITH_MPI
    b.in_transfer = IDLE;
    int size = (m.manager->halo_offset(neighbors) - m.manager->halo_offset(0)) * bsize;

    if (size != 0)
    {
        cudaMemcpyAsync(b.raw() + m.manager->halo_offset(0)*bsize, &(b.explicit_host_buffer[b.buffer_size]), size * sizeof(typename Tb::value_type), cudaMemcpyDefault, stream);
        cudaCheckError();
        cudaStreamSynchronize(stream);
        cudaCheckError();
    }

#endif
}

template<typename TConfig, typename Tb>
void ExcHalo3AsyncFunctor<TConfig, Tb>::operator()(CommsMPIDirect<TConfig> &comm)
{
    Tb &b = get_b();
    b.in_transfer = IDLE;
}
//} end do_exchange_halo_async()

//###################################### Explicit Instantiations: #############################
// (must be in same translation unit, no effect if in another translation unit...)

#include <distributed/comms_visitors3_eti.h>

}  // namespace amgx
