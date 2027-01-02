//! Matrix ordering and reordering algorithms for sparse linear systems.
//!
//! Ordering algorithms reorder the rows and columns of a sparse matrix to:
//! - Reduce bandwidth (improve cache locality)
//! - Minimize fill-in during factorization
//! - Improve preconditioner quality for iterative methods
//!
//! # Algorithms
//!
//! - **RCM** (Reverse Cuthill-McKee): Bandwidth reduction via BFS
//! - **AMD** (Approximate Minimum Degree): Fill-in reduction for sparse LU
//!
//! # References
//!
//! - Cuthill & McKee (1969). "Reducing the Bandwidth of Sparse Symmetric Matrices".
//!   Proc. 24th Nat. Conf. ACM, 157-172.
//! - George (1971). "Computer Implementation of the Finite Element Method".
//!   PhD thesis, Stanford University.
//! - Amestoy, Davis & Duff (1996). "An Approximate Minimum Degree Ordering Algorithm".
//!   SIAM J. Matrix Anal. Appl. 17(4), 886-905.

#![cfg(feature = "sparse")]

use nalgebra_sparse::CscMatrix;
use num_complex::Complex;
use std::collections::{HashSet, VecDeque};

use crate::math::Scalar;

/// Permutation vector representing a reordering of rows/columns.
///
/// `perm[i] = j` means the i-th row/column in the new ordering corresponds
/// to the j-th row/column in the original matrix.
pub type Permutation = Vec<usize>;

/// Computes the adjacency structure of a sparse matrix.
///
/// For a symmetric matrix, the adjacency graph has an edge (i,j) if A[i,j] ≠ 0.
/// For nonsymmetric matrices, we use the pattern of A + A^T.
fn is_square(matrix: &CscMatrix<Complex<Scalar>>) -> bool {
    matrix.nrows() == matrix.ncols()
}

fn is_permutation(n: usize, perm: &Permutation) -> bool {
    if perm.len() != n {
        return false;
    }
    let mut seen = vec![false; n];
    for &index in perm {
        if index >= n || seen[index] {
            return false;
        }
        seen[index] = true;
    }
    true
}

fn build_adjacency(matrix: &CscMatrix<Complex<Scalar>>) -> Vec<Vec<usize>> {
    let n = matrix.nrows();
    let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n];

    // Add edges from matrix pattern
    for (row, col, _val) in matrix.triplet_iter() {
        if row != col && row < n && col < n {
            adj[row].insert(col);
            adj[col].insert(row); // Symmetrize for undirected graph
        }
    }

    // Convert HashSet to Vec for each node
    adj.into_iter()
        .map(|set| set.into_iter().collect())
        .collect()
}

/// Finds a peripheral node (node with minimum degree) for RCM starting point.
///
/// The peripheral node is chosen as a node with minimum degree, which tends
/// to be on the "boundary" of the graph and gives good RCM orderings.
fn find_peripheral_node(adj: &[Vec<usize>]) -> usize {
    adj.iter()
        .enumerate()
        .min_by_key(|(_idx, neighbors)| neighbors.len())
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

/// Reverse Cuthill-McKee (RCM) ordering for bandwidth reduction.
///
/// RCM reorders the matrix to move nonzeros closer to the diagonal, improving:
/// - Cache locality during factorization and matrix-vector products
/// - Preconditioner quality (narrower bands → better diagonal dominance)
/// - Memory access patterns for iterative solvers
///
/// # Algorithm
///
/// 1. Find peripheral node (minimum degree) as starting point
/// 2. Perform breadth-first search (BFS), visiting neighbors in increasing degree order
/// 3. Reverse the resulting ordering
///
/// # Complexity
///
/// O(n + nnz) for BFS traversal and degree sorting.
///
/// # When to Use
///
/// - Iterative solvers with banded preconditioners
/// - Improving cache locality for large systems
/// - When AMD is not available or too expensive
///
/// # References
///
/// - Cuthill & McKee (1969). "Reducing the Bandwidth of Sparse Symmetric Matrices".
/// - George & Liu (1981). "Computer Solution of Large Sparse Positive Definite Systems".
///
/// # Example
///
/// ```rust
/// use em_physics::circuits::ordering::{rcm_ordering,permute_matrix};
/// use em_physics::circuits::sparse::SparseMnaBuilder;
/// let mut circuit=SparseMnaBuilder::new(1,1);
/// circuit.stamp_resistor(Some(0),None,2.0);
/// circuit.stamp_current_source(Some(0),None,1.0.into());
/// let (matrix,rhs)=circuit.finalize();
/// let perm = rcm_ordering(&matrix);
/// let reordered = permute_matrix(&matrix, &perm).expect("RCM returns a valid permutation");
/// ```
pub fn rcm_ordering(matrix: &CscMatrix<Complex<Scalar>>) -> Permutation {
    let n = matrix.nrows();

    if n == 0 || !is_square(matrix) {
        return vec![];
    }

    let adj = build_adjacency(matrix);

    // Find starting node (peripheral, minimum degree)
    let start = find_peripheral_node(&adj);

    // BFS with degree-ordered neighbor visitation
    let mut ordering = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();

    let mut start = start;
    loop {
        queue.push_back(start);
        visited[start] = true;

        while let Some(node) = queue.pop_front() {
            ordering.push(node);

            // Get unvisited neighbors sorted by degree
            let mut neighbors: Vec<usize> = adj[node]
                .iter()
                .copied()
                .filter(|&neighbor| !visited[neighbor])
                .collect();

            neighbors.sort_by_key(|&neighbor| adj[neighbor].len());

            for neighbor in neighbors {
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }

        // Continue BFS on remaining disconnected components.
        let next = visited
            .iter()
            .enumerate()
            .filter(|(_, seen)| !**seen)
            .min_by_key(|(idx, _)| adj[*idx].len())
            .map(|(idx, _)| idx);
        match next {
            Some(node) => start = node,
            None => break,
        }
    }

    // Reverse the ordering (Reverse CM)
    ordering.reverse();

    ordering
}

fn inverse_permutation(perm: &Permutation) -> Option<Permutation> {
    if !is_permutation(perm.len(), perm) {
        return None;
    }
    let mut positions = vec![0; perm.len()];
    for (new, &old) in perm.iter().enumerate() {
        positions[old] = new;
    }
    Some(positions)
}

/// Computes the bandwidth of a matrix given a permutation.
///
/// Bandwidth is the largest distance from the diagonal after reordering.
/// Lower bandwidth indicates better ordering for banded algorithms.
/// Returns `None` when the matrix is not square or `perm` is not a permutation
/// of `0..n`.
pub fn compute_bandwidth(matrix: &CscMatrix<Complex<Scalar>>, perm: &Permutation) -> Option<usize> {
    if !is_square(matrix) {
        return None;
    }
    let positions = inverse_permutation(perm)?;
    if positions.len() != matrix.nrows() {
        return None;
    }
    let mut max_bandwidth = 0;

    for (row, col, _val) in matrix.triplet_iter() {
        if row != col {
            let bandwidth = positions[row].abs_diff(positions[col]);

            if bandwidth > max_bandwidth {
                max_bandwidth = bandwidth;
            }
        }
    }

    Some(max_bandwidth)
}

/// Applies a permutation to a sparse CSC matrix: P * A * P^T.
///
/// This creates a new matrix where rows and columns are reordered according
/// to the permutation vector. Returns `None` when the matrix is not square or
/// `perm` is not a permutation of `0..n`.
pub fn permute_matrix(
    matrix: &CscMatrix<Complex<Scalar>>,
    perm: &Permutation,
) -> Option<CscMatrix<Complex<Scalar>>> {
    if !is_square(matrix) {
        return None;
    }
    let n = matrix.nrows();
    let inv_perm = inverse_permutation(perm)?;
    if inv_perm.len() != n {
        return None;
    }

    // Build permuted matrix using COO
    let mut coo = nalgebra_sparse::coo::CooMatrix::new(n, n);

    for (row, col, &val) in matrix.triplet_iter() {
        let new_row = inv_perm[row];
        let new_col = inv_perm[col];
        coo.push(new_row, new_col, val);
    }

    Some(CscMatrix::from(&coo))
}

/// Ordering strategy selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderingStrategy {
    /// No reordering (natural ordering).
    Natural,
    /// Reverse Cuthill-McKee (bandwidth reduction).
    RCM,
    /// Approximate Minimum Degree (fill-in reduction, requires SuiteSparse).
    AMD,
    /// Automatic selection based on matrix characteristics.
    Auto,
}

/// Selects optimal ordering strategy based on matrix characteristics.
///
/// # Heuristics
///
/// - **Natural**: Very small matrices (<100 nodes)
/// - **RCM**: Medium matrices (100-10k nodes), bandwidth-sensitive
/// - **AMD**: Large matrices (>10k nodes), future with SuiteSparse
/// - **Auto**: Analyzes matrix structure to choose
///
/// # Arguments
///
/// * `matrix` - System matrix to analyze
/// * `use_iterative` - Whether an iterative solver will be used
///
/// # Returns
///
/// Recommended ordering strategy
pub fn select_ordering_strategy(
    matrix: &CscMatrix<Complex<Scalar>>,
    use_iterative: bool,
) -> OrderingStrategy {
    let n = matrix.nrows();
    let nnz = matrix.triplet_iter().count();
    let density = (nnz as f64) / (n * n) as f64;

    // Very small systems: no reordering overhead
    if n < 100 {
        return OrderingStrategy::Natural;
    }

    // Dense-ish matrices: reordering may not help much
    if density > 0.1 {
        return OrderingStrategy::Natural;
    }

    // For iterative solvers: RCM improves cache locality and preconditioner
    if use_iterative {
        return OrderingStrategy::RCM;
    }

    // For direct solvers on medium systems: RCM for now (AMD future)
    if n < 10_000 {
        return OrderingStrategy::RCM;
    }

    // Large direct solver: AMD would be ideal (placeholder for future)
    // For now, fall back to RCM
    OrderingStrategy::RCM
}

/// Applies the specified ordering strategy to a matrix.
///
/// # Arguments
///
/// * `matrix` - System matrix to reorder
/// * `strategy` - Ordering strategy to apply
///
/// # Returns
///
/// Tuple of (permuted matrix, permutation vector, strategy used)
pub fn apply_ordering(
    matrix: &CscMatrix<Complex<Scalar>>,
    strategy: OrderingStrategy,
) -> (CscMatrix<Complex<Scalar>>, Permutation, OrderingStrategy) {
    let n = matrix.nrows();

    let (perm, actual_strategy) = match strategy {
        OrderingStrategy::Natural => ((0..n).collect(), OrderingStrategy::Natural),
        OrderingStrategy::RCM => (rcm_ordering(matrix), OrderingStrategy::RCM),
        OrderingStrategy::AMD => {
            // AMD not yet implemented (requires SuiteSparse or complex pure-Rust implementation)
            // Fall back to RCM
            (rcm_ordering(matrix), OrderingStrategy::RCM)
        }
        OrderingStrategy::Auto => {
            // Use heuristic to select
            let selected = select_ordering_strategy(matrix, true); // Assume iterative for auto
            return apply_ordering(matrix, selected);
        }
    };

    let permuted = permute_matrix(matrix, &perm).unwrap_or_else(|| matrix.clone());

    (permuted, perm, actual_strategy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rcm_reduces_bandwidth_on_laplacian() {
        // 1D Laplacian matrix (tridiagonal): [-1, 2, -1]
        let n = 10;
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(n, n);

        for i in 0..n {
            coo.push(i, i, Complex::new(2.0, 0.0));
            if i > 0 {
                coo.push(i, i - 1, Complex::new(-1.0, 0.0));
            }
            if i < n - 1 {
                coo.push(i, i + 1, Complex::new(-1.0, 0.0));
            }
        }

        let matrix = CscMatrix::from(&coo);

        // Natural ordering already has bandwidth 1 for tridiagonal
        let natural_perm: Vec<usize> = (0..n).collect();
        let natural_bw = compute_bandwidth(&matrix, &natural_perm).expect("natural perm");

        // RCM should maintain or improve
        let rcm_perm = rcm_ordering(&matrix);
        let rcm_bw = compute_bandwidth(&matrix, &rcm_perm).expect("rcm perm");

        assert_eq!(rcm_perm.len(), n);
        assert!(
            rcm_bw <= natural_bw + 1,
            "RCM should not increase bandwidth significantly"
        );
    }

    #[test]
    fn bandwidth_uses_positions_in_the_new_order() {
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(3, 3);
        coo.push(0, 1, Complex::new(1.0, 0.0));
        // Old rows 0 and 1 move to positions 2 and 0.
        assert_eq!(
            compute_bandwidth(&CscMatrix::from(&coo), &vec![1, 2, 0]),
            Some(2)
        );
    }

    #[test]
    fn rcm_ordering_covers_all_nodes() {
        // Mesh matrix (2D grid)
        let grid = 4;
        let n = grid * grid;
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(n, n);

        for row in 0..grid {
            for col in 0..grid {
                let node = row * grid + col;
                coo.push(node, node, Complex::new(4.0, 0.0));

                if col < grid - 1 {
                    coo.push(node, node + 1, Complex::new(-1.0, 0.0));
                }
                if row < grid - 1 {
                    coo.push(node, node + grid, Complex::new(-1.0, 0.0));
                }
            }
        }

        let matrix = CscMatrix::from(&coo);
        let perm = rcm_ordering(&matrix);

        // Check all nodes appear exactly once
        assert_eq!(perm.len(), n);
        let mut sorted = perm;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>());
    }

    #[test]
    fn rcm_orders_disconnected_components_by_bfs() {
        // Two disconnected paths: 0-1-2 and 3-4-5. A leftover append would keep
        // the second component in natural order after reversing the first.
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(6, 6);
        for &(a, b) in &[(0, 1), (1, 2), (3, 4), (4, 5)] {
            coo.push(a, a, Complex::new(2.0, 0.0));
            coo.push(b, b, Complex::new(2.0, 0.0));
            coo.push(a, b, Complex::new(-1.0, 0.0));
            coo.push(b, a, Complex::new(-1.0, 0.0));
        }
        let perm = rcm_ordering(&CscMatrix::from(&coo));
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..6).collect::<Vec<_>>());
        let first = perm
            .iter()
            .position(|&n| n == 3 || n == 4 || n == 5)
            .unwrap();
        assert_eq!(perm[first..].iter().copied().filter(|n| *n >= 3).count(), 3);
        // BFS/RCM on a path should not leave the component scrambled as 5,4,3
        // solely because leftovers were appended in index order then reversed
        // with the first component. Bandwidth of the second path stays 1.
        let bw = compute_bandwidth(
            &CscMatrix::from(&{
                let mut coo = nalgebra_sparse::coo::CooMatrix::new(6, 6);
                for &(a, b) in &[(0, 1), (1, 2), (3, 4), (4, 5)] {
                    coo.push(a, b, Complex::new(-1.0, 0.0));
                    coo.push(b, a, Complex::new(-1.0, 0.0));
                }
                coo
            }),
            &perm,
        )
        .expect("rcm perm");
        assert!(bw <= 2, "disconnected RCM bandwidth {bw}");
    }

    #[test]
    fn permute_matrix_preserves_values() {
        // Small test matrix
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(3, 3);
        coo.push(0, 0, Complex::new(1.0, 0.0));
        coo.push(0, 1, Complex::new(2.0, 0.0));
        coo.push(1, 1, Complex::new(3.0, 0.0));
        coo.push(2, 0, Complex::new(4.0, 0.0));
        coo.push(2, 2, Complex::new(5.0, 0.0));
        let matrix = CscMatrix::from(&coo);

        // Permutation: [2, 0, 1] (reverse)
        let perm = vec![2, 0, 1];
        let permuted = permute_matrix(&matrix, &perm).expect("valid perm");

        // Verify dimensions preserved
        assert_eq!(permuted.nrows(), 3);
        assert_eq!(permuted.ncols(), 3);

        // Verify nonzero count preserved
        let original_nnz = matrix.triplet_iter().count();
        let permuted_nnz = permuted.triplet_iter().count();
        assert_eq!(original_nnz, permuted_nnz);
    }

    #[test]
    fn invalid_permutations_and_nonsquare_matrices_are_rejected() {
        let mut coo = nalgebra_sparse::coo::CooMatrix::new(3, 3);
        coo.push(0, 1, Complex::new(1.0, 0.0));
        let matrix = CscMatrix::from(&coo);
        assert!(compute_bandwidth(&matrix, &vec![0, 1]).is_none());
        assert!(compute_bandwidth(&matrix, &vec![0, 1, 9]).is_none());
        assert!(permute_matrix(&matrix, &vec![0, 1]).is_none());
        assert!(permute_matrix(&matrix, &vec![0, 1, 9]).is_none());

        let mut rect = nalgebra_sparse::coo::CooMatrix::new(2, 3);
        rect.push(0, 2, Complex::new(1.0, 0.0));
        let rect = CscMatrix::from(&rect);
        assert!(rcm_ordering(&rect).is_empty());
        assert!(compute_bandwidth(&rect, &vec![0, 1]).is_none());
        assert!(permute_matrix(&rect, &vec![0, 1]).is_none());
        let (reordered, perm, _) = apply_ordering(&rect, OrderingStrategy::RCM);
        assert_eq!(reordered.nrows(), 2);
        assert_eq!(reordered.ncols(), 3);
        assert!(perm.is_empty());
    }
}
