import numpy as np

def fprl_ints(vx, vy):
    """
    Computes view factor between two equal and parallel rectangles.
    Based on J.A. Clarke: 'Energy Simulation in Building Design'.
    """
    # Safeguard against division by zero
    if vx <= 0.0 or vy <= 0.0:
        return 0.0
    term = (2.0 / (np.pi * vx * vy)) * (
        np.log(np.sqrt((1.0 + vx*vx) * (1.0 + vy*vy) / (1.0 + vx*vx + vy*vy)))
        + (vy * np.sqrt(1.0 + vx*vx) * np.arctan(vy / np.sqrt(1.0 + vx*vx)))
        + (vx * np.sqrt(1.0 + vy*vy) * np.arctan(vx / np.sqrt(1.0 + vy*vy)))
        - vy * np.arctan(vy) - vx * np.arctan(vx)
    )
    return term

def fnrm_ints(wx, wy, wz):
    """
    Computes view factor between two equal and orthogonal rectangles.
    Based on J.A. Clarke: 'Energy Simulation in Building Design'.
    """
    if wy <= 0.0:
        return 0.0
    term = (1.0 / (np.pi * wy)) * (
        wy * np.arctan(1.0 / wy) + wx * np.arctan(1.0 / wx)
        - (np.sqrt(wz) * np.arctan(1.0 / np.sqrt(wz)))
        + 0.25 * (
            np.log((1.0 + wx*wx) * (1.0 + wy*wy) / (1.0 + wz))
            + wy*wy * np.log(wy*wy * (1.0 + wz) / (wz * (1.0 + wy*wy)))
            + wx*wx * np.log(wx*wx * (1.0 + wz) / (wz * (1.0 + wx*wx)))
        )
    )
    return term

def solve_interior_shortwave(albwin, albwal, pwin, rswal_ext, surwal, bw, bl, zw):
    """
    Computes shortwave radiation distributed within the indoor room.
    Matches the 'int_rsrad' subroutine in module_sf_bem.F.
    """
    # 1. Solar radiation transmitted through windows
    rstr = 0.0
    for iw in range(4):
        transmit = 1.0 - albwin
        # Window area = wall_area * pwin
        rstr += (surwal[iw] * pwin) * (transmit * rswal_ext[iw])
        
    surtotwal = sum(surwal)
    rstr /= surtotwal
    
    # 2. Build the linear system (algebra_short)
    a_mat = np.zeros((6, 6))
    b_vec = np.full(6, -rstr)
    
    albm = pwin * albwin + (1.0 - pwin) * albwal
    
    # Row 0
    aw = bw  # building width (West/East)
    bw_len = bl  # building length (North/South)
    
    f_prl = fprl_ints(aw/bw_len, zw/bw_len)
    a_mat[0, 0] = -1.0
    a_mat[0, 1] = albm * f_prl
    
    f_nrm1 = fnrm_ints(aw/zw, bw_len/zw, (aw**2 + bw_len**2)/(zw**2))
    a_mat[0, 2] = albm * (bw_len/aw) * f_nrm1
    a_mat[0, 3] = a_mat[0, 2]
    
    f_nrm2 = fnrm_ints(zw/aw, bw_len/aw, (bw_len**2 + zw**2)/(aw**2))
    a_mat[0, 4] = albwal * (bw_len/zw) * f_nrm2
    a_mat[0, 5] = a_mat[0, 4]
    
    # Row 1
    a_mat[1, 0] = a_mat[0, 1]
    a_mat[1, 1] = -1.0
    a_mat[1, 2] = a_mat[0, 2]
    a_mat[1, 3] = a_mat[0, 3]
    a_mat[1, 4] = a_mat[0, 4]
    a_mat[1, 5] = a_mat[0, 5]
    
    # Row 2
    f_nrm3 = fnrm_ints(bw_len/zw, aw/zw, (bw_len**2 + aw**2)/(zw**2))
    a_mat[2, 0] = albm * (aw/bw_len) * f_nrm3
    a_mat[2, 1] = a_mat[2, 0]
    a_mat[2, 2] = -1.0
    
    f_prl2 = fprl_ints(zw/aw, bw_len/aw)
    a_mat[2, 3] = albm * f_prl2
    
    f_nrm4 = fnrm_ints(zw/bw_len, aw/bw_len, (aw**2 + zw**2)/(bw_len**2))
    a_mat[2, 4] = albwal * (aw/zw) * f_nrm4
    a_mat[2, 5] = a_mat[2, 4]
    
    # Row 3
    a_mat[3, 0] = a_mat[2, 0]
    a_mat[3, 1] = a_mat[2, 1]
    a_mat[3, 2] = a_mat[2, 3]
    a_mat[3, 3] = -1.0
    a_mat[3, 4] = a_mat[2, 4]
    a_mat[3, 5] = a_mat[2, 5]
    
    # Row 4
    f_nrm5 = fnrm_ints(bw_len/aw, zw/aw, (bw_len**2 + zw**2)/(aw**2))
    a_mat[4, 0] = albm * (zw/bw_len) * f_nrm5
    a_mat[4, 1] = a_mat[4, 0]
    
    f_nrm6 = fnrm_ints(aw/bw_len, zw/bw_len, (aw**2 + zw**2)/(bw_len**2))
    a_mat[4, 2] = albm * (zw/aw) * f_nrm6
    a_mat[4, 3] = a_mat[4, 2]
    a_mat[4, 4] = -1.0
    
    f_prl3 = fprl_ints(aw/zw, bw_len/zw)
    a_mat[4, 5] = albwal * f_prl3
    
    # Row 5
    a_mat[5, 0] = a_mat[4, 0]
    a_mat[5, 1] = a_mat[4, 1]
    a_mat[5, 2] = a_mat[4, 2]
    a_mat[5, 3] = a_mat[4, 3]
    a_mat[5, 4] = a_mat[4, 5]
    a_mat[5, 5] = -1.0
    
    # Solve (using np.linalg.solve which yields identical results to gaussjbem)
    rsint = np.linalg.solve(a_mat, b_vec)
    return rsint

def solve_interior_longwave(emwal, emwin, sigma, twal_int, twin, pwin, bw, bl, zw):
    """
    Computes net longwave radiation distributed within the indoor room.
    Matches the 'int_rlrad' and 'algebra_long' subroutines in module_sf_bem.F.
    """
    aw = bw
    bw_len = bl
    
    emwal_av = (1.0 - pwin) * emwal
    emwin_av = pwin * emwin
    em_av = emwal_av + emwin_av
    
    # Calculate b_wall (thermal emission from walls)
    b_wall = np.zeros(6)
    
    f_prl1 = fprl_ints(aw/zw, bw_len/zw)
    f_nrm1x = fnrm_ints(aw/bw_len, zw/bw_len, (aw**2 + zw**2)/(bw_len**2))
    f_nrm1y = fnrm_ints(bw_len/aw, zw/aw, (bw_len**2 + zw**2)/(aw**2))
    
    b_wall[0] = (emwal * sigma * (twal_int[4]**4) * f_prl1) + \
                (sigma * (emwal_av * (twal_int[2]**4) + emwal_av * (twal_int[3]**4)) * (zw/aw) * f_nrm1x) + \
                (sigma * (emwal_av * (twal_int[0]**4) + emwal_av * (twal_int[1]**4)) * (zw/bw_len) * f_nrm1y)
                
    b_wall[1] = (emwal * sigma * (twal_int[5]**4) * f_prl1) + \
                (sigma * (emwal_av * (twal_int[2]**4) + emwal_av * (twal_int[3]**4)) * (zw/aw) * f_nrm1x) + \
                (sigma * (emwal_av * (twal_int[0]**4) + emwal_av * (twal_int[1]**4)) * (zw/bw_len) * f_nrm1y)
                
    f_prl2 = fprl_ints(zw/aw, bw_len/aw)
    f_nrm2x = fnrm_ints(bw_len/zw, aw/zw, (bw_len**2 + aw**2)/(zw**2))
    f_nrm2y = fnrm_ints(zw/bw_len, aw/bw_len, (aw**2 + zw**2)/(bw_len**2))
    
    b_wall[2] = (emwal_av * sigma * (twal_int[3]**4) * f_prl2) + \
                (sigma * (emwal_av * (twal_int[1]**4) + emwal_av * (twal_int[0]**4)) * (aw/bw_len) * f_nrm2x) + \
                (sigma * (emwal * (twal_int[4]**4) + emwal * (twal_int[5]**4)) * (aw/zw) * f_nrm2y)
                
    b_wall[3] = (emwal_av * sigma * (twal_int[2]**4) * f_prl2) + \
                (sigma * (emwal_av * (twal_int[1]**4) + emwal_av * (twal_int[0]**4)) * (aw/bw_len) * f_nrm2x) + \
                (sigma * (emwal * (twal_int[4]**4) + emwal * (twal_int[5]**4)) * (aw/zw) * f_nrm2y)
                
    f_prl3 = fprl_ints(aw/bw_len, zw/bw_len)
    f_nrm3x = fnrm_ints(aw/zw, bw_len/zw, (aw**2 + bw_len**2)/(zw**2))
    f_nrm3y = fnrm_ints(zw/aw, bw_len/aw, (bw_len**2 + zw**2)/(aw**2))
    
    b_wall[4] = (emwal_av * sigma * (twal_int[1]**4) * f_prl3) + \
                (sigma * (emwal_av * (twal_int[2]**4) + emwal_av * (twal_int[3]**4)) * (bw_len/aw) * f_nrm3x) + \
                (sigma * (emwal * (twal_int[4]**4) + emwal * (twal_int[5]**4)) * (bw_len/zw) * f_nrm3y)
                
    b_wall[5] = (emwal_av * sigma * (twal_int[0]**4) * f_prl3) + \
                (sigma * (emwal_av * (twal_int[2]**4) + emwal_av * (twal_int[3]**4)) * (bw_len/aw) * f_nrm3x) + \
                (sigma * (emwal * (twal_int[4]**4) + emwal * (twal_int[5]**4)) * (bw_len/zw) * f_nrm3y)

    # Calculate b_wind (thermal emission from windows)
    b_wind = np.zeros(6)
    
    b_wind[0] = (sigma * (emwin_av * (twin[2]**4) + emwin_av * (twin[3]**4)) * (zw/aw) * f_nrm1x) + \
                (sigma * (emwin_av * (twin[0]**4) + emwin_av * (twin[1]**4)) * (zw/bw_len) * f_nrm1y)
                
    b_wind[1] = (sigma * (emwin_av * (twin[2]**4) + emwin_av * (twin[3]**4)) * (zw/aw) * f_nrm1x) + \
                (sigma * (emwin_av * (twin[0]**4) + emwin_av * (twin[1]**4)) * (zw/bw_len) * f_nrm1y)
                
    b_wind[2] = emwin_av * sigma * (twin[3]**4) * f_prl2 + \
                (sigma * (emwin_av * (twin[1]**4) + emwin_av * (twin[0]**4)) * (aw/bw_len) * f_nrm2x)
                
    b_wind[3] = emwin_av * sigma * (twin[2]**4) * f_prl2 + \
                (sigma * (emwin_av * (twin[1]**4) + emwin_av * (twin[0]**4)) * (aw/bw_len) * f_nrm2x)
                
    b_wind[4] = emwin_av * sigma * (twin[1]**4) * f_prl3 + \
                (sigma * (emwin_av * (twin[2]**4) + emwin_av * (twin[3]**4)) * (bw_len/aw) * f_nrm3x)
                
    b_wind[5] = emwin_av * sigma * (twin[0]**4) * f_prl3 + \
                (sigma * (emwin_av * (twin[2]**4) + emwin_av * (twin[3]**4)) * (bw_len/aw) * f_nrm3x)

    # Combine b term
    b_vec = b_wall + b_wind
    
    # Build matrix a
    a_mat = np.zeros((6, 6))
    
    # Row 0
    f_nrm_row0 = fnrm_ints(bw_len/aw, zw/aw, (bw_len**2 + zw**2)/(aw**2))
    a_mat[0, 0] = (em_av - 1.0) * (zw/bw_len) * f_nrm_row0
    a_mat[0, 1] = a_mat[0, 0]
    
    f_nrm_row0_x = fnrm_ints(aw/bw_len, zw/bw_len, (aw**2 + zw**2)/(bw_len**2))
    a_mat[0, 2] = (em_av - 1.0) * (zw/aw) * f_nrm_row0_x
    a_mat[0, 3] = a_mat[0, 2]
    
    f_prl_row0 = fprl_ints(aw/zw, bw_len/zw)
    a_mat[0, 4] = (emwal - 1.0) * f_prl_row0
    a_mat[0, 5] = 1.0
    
    # Row 1
    a_mat[1, 0] = a_mat[0, 0]
    a_mat[1, 1] = a_mat[0, 1]
    a_mat[1, 2] = a_mat[0, 2]
    a_mat[1, 3] = a_mat[0, 3]
    a_mat[1, 4] = 1.0
    a_mat[1, 5] = a_mat[0, 4]
    
    # Row 2
    f_nrm_row2 = fnrm_ints(bw_len/zw, aw/zw, (bw_len**2 + aw**2)/(zw**2))
    a_mat[2, 0] = (em_av - 1.0) * (aw/bw_len) * f_nrm_row2
    a_mat[2, 1] = a_mat[2, 0]
    a_mat[2, 2] = 1.0
    
    f_prl_row2 = fprl_ints(zw/aw, bw_len/aw)
    a_mat[2, 3] = (em_av - 1.0) * f_prl_row2
    
    f_nrm_row2_y = fnrm_ints(zw/bw_len, aw/bw_len, (aw**2 + zw**2)/(bw_len**2))
    a_mat[2, 4] = (emwal - 1.0) * (aw/zw) * f_nrm_row2_y
    a_mat[2, 5] = a_mat[2, 4]
    
    # Row 3
    a_mat[3, 0] = a_mat[2, 0]
    a_mat[3, 1] = a_mat[2, 1]
    a_mat[3, 2] = a_mat[2, 3]
    a_mat[3, 3] = 1.0
    a_mat[3, 4] = a_mat[2, 4]
    a_mat[3, 5] = a_mat[2, 5]
    
    # Row 4
    a_mat[4, 0] = 1.0
    f_prl_row4 = fprl_ints(aw/bw_len, zw/bw_len)
    a_mat[4, 1] = (em_av - 1.0) * f_prl_row4
    
    f_nrm_row4 = fnrm_ints(aw/zw, bw_len/zw, (aw**2 + bw_len**2)/(zw**2))
    a_mat[4, 2] = (em_av - 1.0) * (bw_len/aw) * f_nrm_row4
    a_mat[4, 3] = a_mat[4, 2]
    
    f_nrm_row4_y = fnrm_ints(zw/aw, bw_len/aw, (bw_len**2 + zw**2)/(aw**2))
    a_mat[4, 4] = (emwal - 1.0) * (bw_len/zw) * f_nrm_row4_y
    a_mat[4, 5] = a_mat[4, 4]
    
    # Row 5
    a_mat[5, 0] = a_mat[4, 1]
    a_mat[5, 1] = 1.0
    a_mat[5, 2] = a_mat[4, 2]
    a_mat[5, 3] = a_mat[4, 3]
    a_mat[5, 4] = a_mat[4, 4]
    a_mat[5, 5] = a_mat[4, 4]
    
    # Solve
    rlint = np.linalg.solve(a_mat, b_vec)
    return rlint

def fprls(a, b, c):
    """
    Parallel rectangles view factor from BEP.
    a: length of parallel rectangles
    b: distance between parallel rectangles
    c: width of parallel rectangles
    """
    if c <= 0.0:
        return 0.0
    x = a / c
    y = b / c
    if x <= 0.0 or y <= 0.0:
        return 0.0
    term = (2.0 / (np.pi * x * y)) * (
        np.log(np.sqrt((1.0 + x*x) * (1.0 + y*y) / (1.0 + x*x + y*y)))
        + (y * np.sqrt(1.0 + x*x) * np.arctan(y / np.sqrt(1.0 + x*x)))
        + (x * np.sqrt(1.0 + y*y) * np.arctan(x / np.sqrt(1.0 + y*y)))
        - y * np.arctan(y) - x * np.arctan(x)
    )
    return term

def fnrms(a, b, c):
    """
    Orthogonal rectangles view factor from BEP.
    a: length of orthogonal rectangles
    b: distance between orthogonal rectangles
    c: width of orthogonal rectangles
    """
    if b <= 0.0:
        return 0.0
    x = a / b
    y = c / b
    if x <= 0.0 or y <= 0.0:
        return 0.0
    z = x**2 + y**2
    a1 = np.log((1.0 + x*x) * (1.0 + y*y) / (1.0 + z))
    a2 = y*y * np.log(y*y * (1.0 + z) / (z * (1.0 + y*y)))
    a3 = x*x * np.log(x*x * (1.0 + z) / (z * (1.0 + x*x)))
    a4 = y * np.arctan(1.0 / y)
    a5 = x * np.arctan(1.0 / x)
    a6 = np.sqrt(z) * np.arctan(1.0 / np.sqrt(z))
    fnrm = 0.25 * (a1 + a2 + a3) + a4 + a5 - a6
    return fnrm / (np.pi * y)