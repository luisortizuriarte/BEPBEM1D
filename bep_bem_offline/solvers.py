import numpy as np

def thomas_solver(a_lower, a_main, a_upper, b):
    """
    Solves the tridiagonal system of equations A * x = b, matching the exact numerical 
    implementation of WRF's 'tridia' subroutine.
    
    Parameters:
        a_lower (ndarray): Lower diagonal elements (coefficients of x[i-1] in equation i), 
                           shape (N,). Index 0 is unused.
        a_main (ndarray): Main diagonal elements (coefficients of x[i] in equation i), 
                          shape (N,).
        a_upper (ndarray): Upper diagonal elements (coefficients of x[i+1] in equation i), 
                           shape (N,). Last index is unused.
        b (ndarray): Right hand side vector, shape (N,).
        
    Returns:
        x (ndarray): Solution vector, shape (N,).
    """
    N = len(a_main)
    if N == 0:
        return np.array([], dtype=float)
    # Copy inputs to avoid modifying original state arrays
    a0 = np.array(a_main, dtype=float)
    am1 = np.array(a_lower, dtype=float)
    ap1 = np.array(a_upper, dtype=float)
    b_vec = np.array(b, dtype=float)
    
    # Backward sweep (N-2 down to 0)
    for i in range(N - 2, -1, -1):
        if abs(a0[i+1]) < 1.0e-30:
            raise ValueError(f"thomas_solver: Singular matrix (zero pivot at index {i+1}).")
        b_vec[i] = b_vec[i] - ap1[i] * b_vec[i+1] / a0[i+1]
        a0[i] = a0[i] - ap1[i] * am1[i+1] / a0[i+1]
        
    # Forward sweep (1 up to N-1)
    for i in range(1, N):
        if abs(a0[i-1]) < 1.0e-30:
            raise ValueError(f"thomas_solver: Singular matrix (zero pivot at index {i-1}).")
        b_vec[i] = b_vec[i] - am1[i] * b_vec[i-1] / a0[i-1]
        
    if np.any(np.abs(a0) < 1.0e-30):
        raise ValueError("thomas_solver: Singular matrix (zero diagonal pivot).")
        
    # Solve directly
    x = b_vec / a0
    return x

def solve_linear_system(A, B):
    """
    Solves a dense linear system A * X = B.
    By default, it uses the highly optimized numpy solver (which calls LAPACK), 
    but yields mathematically equivalent results to Gauss-Jordan elimination.
    
    Parameters:
        A (ndarray): Coefficent matrix of shape (N, N).
        B (ndarray): RHS vector of shape (N,).
        
    Returns:
        X (ndarray): Solution vector of shape (N,).
    """
    return np.linalg.solve(A, B)

def gauss_jordan_solver(A, B):
    """
    Solves A * X = B using Gauss-Jordan elimination with partial pivoting.
    Provided for strict architectural parity with WRF's 'gaussj' / 'gaussjbem' subroutines.
    
    Parameters:
        A (ndarray): Coefficient matrix of shape (N, N).
        B (ndarray): RHS vector of shape (N,).
        
    Returns:
        X (ndarray): Solution vector of shape (N,).
    """
    a_mat = np.array(A, dtype=float)
    b_vec = np.array(B, dtype=float)
    N = len(b_vec)
    
    ipiv = np.zeros(N, dtype=int)
    indxr = np.zeros(N, dtype=int)
    indxc = np.zeros(N, dtype=int)
    
    for i in range(N):
        big = 0.0
        irow, icol = -1, -1
        # Find pivot element
        for j in range(N):
            if ipiv[j] != 1:
                for k in range(N):
                    if ipiv[k] == 0:
                        if abs(a_mat[j, k]) >= big:
                            big = abs(a_mat[j, k])
                            irow = j
                            icol = k
        if icol == -1:
            raise ValueError("gauss_jordan_solver: Singular matrix encountered.")
        ipiv[icol] += 1
        
        # Swap rows if pivot is not in the current row
        if irow != icol:
            a_mat[[irow, icol]] = a_mat[[icol, irow]]
            b_vec[[irow, icol]] = b_vec[[icol, irow]]
            
        indxr[i] = irow
        indxc[i] = icol
        
        # Divide pivot row by pivot element
        piv = a_mat[icol, icol]
        if piv == 0.0:
            raise ValueError("gauss_jordan_solver: Singular matrix encountered (zero pivot).")
        pivinv = 1.0 / piv
        a_mat[icol, icol] = 1.0
        a_mat[icol, :] *= pivinv
        b_vec[icol] *= pivinv
        
        # Reduce other rows
        for ll in range(N):
            if ll != icol:
                dum = a_mat[ll, icol]
                a_mat[ll, icol] = 0.0
                a_mat[ll, :] -= a_mat[icol, :] * dum
                b_vec[ll] -= b_vec[icol] * dum
                
    # Unscramble columns (in-place pivoting swapping)
    for l in range(N - 1, -1, -1):
        if indxr[l] != indxc[l]:
            a_mat[:, [indxr[l], indxc[l]]] = a_mat[:, [indxc[l], indxr[l]]]
            
    return b_vec