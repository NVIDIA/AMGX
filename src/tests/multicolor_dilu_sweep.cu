// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION. All Rights Reserved.
//
// SPDX-License-Identifier: BSD-3-Clause

#include "unit_test.h"
#include "solvers/solver.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace amgx
{

// One MULTICOLOR_DILU sweep against a host reference, for every block size the smoother has
// kernels for. The sweep kernels for block sizes 2 to 10 exchange block entries between the lanes
// of a warp through shared memory. Run under Compute Sanitizer as well as the normal launcher: a
// missing exchange barrier need not change the result on every GPU, but synccheck must be clean and
// racecheck must report no hazard in the DILU_forward and DILU_backward kernels.
DECLARE_UNITTEST_BEGIN(MulticolorDILUSweep);

typedef std::vector<double> Block; // row-major b x b

struct BlockRow
{
    std::vector<int> cols;     // off-diagonal block columns
    std::vector<Block> blocks; // A_ij for each column
    Block diagonal;
};

// Block row i couples to i +- 1, and to i +- 5 when the lower of the two is a multiple of three,
// so the rows sharing a warp have different numbers of nonzero blocks. The pattern is symmetric.
static bool coupled(int i, int j)
{
    return std::abs(i - j) == 1 || (std::abs(i - j) == 5 && std::min(i, j) % 3 == 0);
}

static Block multiply(int b, const Block &x, const Block &y)
{
    Block z(b * b, 0.);

    for (int i = 0; i < b; ++i)
        for (int k = 0; k < b; ++k)
            for (int j = 0; j < b; ++j)
            {
                z[i * b + j] += x[i * b + k] * y[k * b + j];
            }

    return z;
}

// Gauss-Jordan with partial pivoting; the blocks are diagonally dominant.
static Block invert(int b, Block a)
{
    Block inv(b * b, 0.);

    for (int i = 0; i < b; ++i) { inv[i * b + i] = 1.; }

    for (int col = 0; col < b; ++col)
    {
        int pivot = col;

        for (int r = col + 1; r < b; ++r)
            if (std::fabs(a[r * b + col]) > std::fabs(a[pivot * b + col])) { pivot = r; }

        for (int c = 0; c < b; ++c)
        {
            std::swap(a[col * b + c], a[pivot * b + c]);
            std::swap(inv[col * b + c], inv[pivot * b + c]);
        }

        const double d = 1. / a[col * b + col];

        for (int c = 0; c < b; ++c)
        {
            a[col * b + c] *= d;
            inv[col * b + c] *= d;
        }

        for (int r = 0; r < b; ++r)
        {
            if (r == col) { continue; }

            const double f = a[r * b + col];

            for (int c = 0; c < b; ++c)
            {
                a[r * b + c] -= f * a[col * b + c];
                inv[r * b + c] -= f * inv[col * b + c];
            }
        }
    }

    return inv;
}

// y[i] += sign * B x[j], on block vectors.
static void apply(int b, const Block &B, const std::vector<double> &x, int j, double sign, std::vector<double> &y, int i)
{
    for (int r = 0; r < b; ++r)
        for (int c = 0; c < b; ++c)
        {
            y[i * b + r] += sign * B[r * b + c] * x[j * b + c];
        }
}

static const Block &block_at(const BlockRow &row, int j)
{
    return row.blocks[std::find(row.cols.begin(), row.cols.end(), j) - row.cols.begin()];
}

// x + w Delta with Delta = (E + L) E^-1 (E + U) \ (b - A x), where L and U hold the blocks of
// earlier and later colors and E_i = D_i - sum over earlier colors j of A_ij E_j^-1 A_ji.
static std::vector<double> reference_sweep(int b, const std::vector<BlockRow> &A, const IVector_h &colors, int num_colors,
                                           const std::vector<double> &rhs, const std::vector<double> &x, double weight)
{
    const int n = int(A.size());
    std::vector<Block> Einv(n);

    for (int color = 0; color < num_colors; ++color)
        for (int i = 0; i < n; ++i)
        {
            if (colors[i] != color) { continue; }

            Block E = A[i].diagonal;

            for (size_t k = 0; k < A[i].cols.size(); ++k)
            {
                const int j = A[i].cols[k];

                if (colors[j] >= color) { continue; }

                const Block correction = multiply(b, multiply(b, A[i].blocks[k], Einv[j]), block_at(A[j], i));

                for (int e = 0; e < b * b; ++e) { E[e] -= correction[e]; }
            }

            Einv[i] = invert(b, E);
        }

    std::vector<double> residual(rhs), delta(n * b, 0.), Delta(n * b, 0.);

    for (int i = 0; i < n; ++i)
    {
        apply(b, A[i].diagonal, x, i, -1., residual, i);

        for (size_t k = 0; k < A[i].cols.size(); ++k) { apply(b, A[i].blocks[k], x, A[i].cols[k], -1., residual, i); }
    }

    for (int color = 0; color < num_colors; ++color)
        for (int i = 0; i < n; ++i)
        {
            if (colors[i] != color) { continue; }

            std::vector<double> t(residual.begin() + i * b, residual.begin() + (i + 1) * b);

            for (size_t k = 0; k < A[i].cols.size(); ++k)
                if (colors[A[i].cols[k]] < color) { apply(b, A[i].blocks[k], delta, A[i].cols[k], -1., t, 0); }

            apply(b, Einv[i], t, 0, 1., delta, i);
        }

    for (int color = num_colors - 1; color >= 0; --color)
        for (int i = 0; i < n; ++i)
        {
            if (colors[i] != color) { continue; }

            std::vector<double> t(b, 0.);

            for (size_t k = 0; k < A[i].cols.size(); ++k)
                if (colors[A[i].cols[k]] > color) { apply(b, A[i].blocks[k], Delta, A[i].cols[k], 1., t, 0); }

            for (int r = 0; r < b; ++r) { Delta[i * b + r] = delta[i * b + r]; }

            apply(b, Einv[i], t, 0, -1., Delta, i);
        }

    std::vector<double> result(x);

    for (int i = 0; i < n * b; ++i) { result[i] += weight * Delta[i]; }

    return result;
}

void check_case(int b, int n, bool couplings, bool separate_diagonal)
{
    const int bsq = b * b;
    std::vector<BlockRow> A(n);
    int nnz = 0;

    for (int i = 0; i < n; ++i)
    {
        // Diagonally dominant, nonsymmetric blocks; the off-diagonal blocks differ per block row.
        A[i].diagonal.resize(bsq);

        for (int r = 0; r < b; ++r)
            for (int c = 0; c < b; ++c)
            {
                A[i].diagonal[r * b + c] = double(ValueTypeA(r == c ? b + 1 + i % 3 : 0.1 * ((i + 2 * r + 3 * c) % 5 - 2)));
            }

        for (int j = 0; couplings && j < n; ++j)
        {
            if (!coupled(i, j)) { continue; }

            Block block(bsq);

            for (int e = 0; e < bsq; ++e) { block[e] = double(ValueTypeA(0.125 * ((i + 2 * j + 3 * (e / b) + e % b) % 5 - 2))); }

            A[i].cols.push_back(j);
            A[i].blocks.push_back(block);
        }

        nnz += int(A[i].cols.size()) + (separate_diagonal ? 0 : 1);
    }

    Matrix_h host;
    host.addProps(CSR);

    if (separate_diagonal) { host.addProps(DIAG); }

    host.resize(n, n, nnz, b, b, 1);
    int position = 0;
    host.row_offsets[0] = 0;

    for (int i = 0; i < n; ++i)
    {
        // Columns in increasing order; with separate_diagonal the diagonal block goes after the rows.
        const int diagonal_position = int(std::lower_bound(A[i].cols.begin(), A[i].cols.end(), i) - A[i].cols.begin());

        for (int k = 0; k <= int(A[i].cols.size()); ++k)
        {
            if (k == diagonal_position)
            {
                const int slot = separate_diagonal ? nnz + i : position++;

                if (!separate_diagonal) { host.col_indices[slot] = i; }

                for (int e = 0; e < bsq; ++e) { host.values[slot * bsq + e] = ValueTypeA(A[i].diagonal[e]); }
            }

            if (k == int(A[i].cols.size())) { break; }

            host.col_indices[position] = A[i].cols[k];

            for (int e = 0; e < bsq; ++e) { host.values[position * bsq + e] = ValueTypeA(A[i].blocks[k][e]); }

            ++position;
        }

        host.row_offsets[i + 1] = position;
    }

    host.computeDiagonal();
    host.set_initialized(1);
    Matrix_d matrix = host;
    Vector_h rhs(n * b), guess(n * b);
    rhs.set_block_dimy(b);
    guess.set_block_dimy(b);
    std::vector<double> rhs_ref(n * b), guess_ref(n * b);

    for (int i = 0; i < n * b; ++i)
    {
        rhs[i] = ValueTypeB(0.25 * ((3 * i) % 7 - 3));
        guess[i] = ValueTypeB(0.5 * ((5 * i) % 9 - 4));
        rhs_ref[i] = double(rhs[i]);
        guess_ref[i] = double(guess[i]);
    }

    const double weight = 0.75;
    AMG_Config cfg;
    cfg.parseParameterString("solver=MULTICOLOR_DILU, max_iters=1, monitor_residual=0, relaxation_factor=0.75, "
                             "coloring_level=1, matrix_coloring_scheme=MIN_MAX, max_uncolored_percentage=0.0, determinism_flag=1");
    Solver<TConfig> *smoother = SolverFactory<TConfig>::allocate(cfg, "default", "solver");
    UNITTEST_ASSERT_TRUE(smoother != NULL);
    smoother->setup(matrix, false);
    Vector_d b_d = rhs, x_d = guess;
    smoother->solve(b_d, x_d, false);
    cudaCheckError();
    Vector_h x = x_d;
    IVector_h colors = matrix.getMatrixColoring().getRowColors();
    const int num_colors = matrix.getMatrixColoring().getNumColors();
    delete smoother;
    const std::vector<double> expected = reference_sweep(b, A, colors, num_colors, rhs_ref, guess_ref, weight);
    // Single precision anywhere rounds E^-1 and the products to about 1e-7.
    const bool single = sizeof(ValueTypeA) == 4 || sizeof(ValueTypeB) == 4;
    const double tolerance = single ? 1e-5 : 1e-12;

    for (int i = 0; i < n * b; ++i)
    {
        this->PrintOnFail("block=%d rows=%d couplings=%d separate_diagonal=%d entry=%d: %g, expected %g\n",
                          b, n, couplings, separate_diagonal, i, double(x[i]), expected[i]);
        UNITTEST_ASSERT_TRUE(std::fabs(double(x[i]) - expected[i]) <= tolerance * (1. + std::fabs(expected[i])));
    }
}

void run()
{
    // 1x1, 2x2 to 5x5 (4x4 has its own kernels), and the 8x8 and 10x10 kernels for large blocks.
    for (int b : {1, 2, 3, 4, 5, 8, 10})
        for (int n : {1, 11, 97, 1000})
        {
            // Without couplings the sweep is D^-1 applied to the residual.
            check_case(b, n, false, false);
            check_case(b, n, true, false);
            check_case(b, n, true, true);
        }
}

DECLARE_UNITTEST_END(MulticolorDILUSweep);

#define AMGX_CASE_LINE(CASE) MulticolorDILUSweep<TemplateMode<CASE>::Type> MulticolorDILUSweep_##CASE;
AMGX_FORALL_BUILDS_DEVICE(AMGX_CASE_LINE)
#undef AMGX_CASE_LINE

} // namespace amgx
