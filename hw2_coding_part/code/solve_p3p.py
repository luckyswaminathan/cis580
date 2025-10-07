import numpy as np

def P3P(Pc, Pw, K=np.eye(3)):
    """
    Solve Perspective-3-Point problem, given correspondence and intrinsic

    Input:
        Pc: 4x2 numpy array of pixel coordinate of the April tag corners in (x,y) format
        Pw: 4x3 numpy array of world coordinate of the April tag corners in (x,y,z) format
    Returns:
        R: 3x3 numpy array describing camera orientation in the world (R_wc)
        t: (3,) numpy array describing camera translation in the world (t_wc)

    """

    ##### STUDENT CODE START #####

    X_1 = Pw[0]
    X_2 = Pw[1]
    X_3 = Pw[2]

    # Get unit direction vectors from camera to each point
    x1 = np.array([Pc[0][0], Pc[0][1], 1.0])
    x2 = np.array([Pc[1][0], Pc[1][1], 1.0])
    x3 = np.array([Pc[2][0], Pc[2][1], 1.0])
    
    a = (X_2[0] - X_3[0])**2 + (X_2[1] - X_3[1])**2 + (X_2[2] - X_3[2])**2
    b = (X_1[0] - X_2[0])**2 + (X_1[1] - X_2[1])**2 + (X_1[2] - X_2[2])**2
    c = (X_1[0] - X_3[0])**2 + (X_1[1] - X_3[1])**2 + (X_1[2] - X_3[2])**2
    
    a = np.sqrt(a)
    b = np.sqrt(b)
    c = np.sqrt(c)
    
    x1 = np.linalg.inv(K) @ x1
    x2 = np.linalg.inv(K) @ x2
    x3 = np.linalg.inv(K) @ x3
    
    x1 = x1 / np.linalg.norm(x1)
    x2 = x2 / np.linalg.norm(x2)
    x3 = x3 / np.linalg.norm(x3)

    cos_alpha = np.dot(x2, x3)
    cos_beta = np.dot(x1, x3)
    cos_gamma = np.dot(x1, x2)
    
    p = cos_beta
    q = cos_gamma  
    r = cos_alpha
    
    A = (a**2 - c**2) / b**2
    B = (a**2 + c**2) / b**2
    
    k4 = (1 - B)**2 - 4*c**2/b**2 * r**2
    k3 = 4*(q*c/b*(1 - B) + c**2/b**2 * r * p)
    k2 = 2*(1 - B - c**2/b**2 + B*c**2/b**2 + q**2 - 2*c**2/b**2*r**2)
    k1 = 4*(-q*c/b*(1 + B) + c**2/b**2 * r * p)
    k0 = (1 + B)**2 - 4*c**2/b**2 * r**2
    
    poly_coeffs = [k4, k3, k2, k1, k0]
    v_roots = np.roots(poly_coeffs)
    
    v_roots = v_roots[np.isreal(v_roots)]
    v_roots = np.real(v_roots)
    v_roots = v_roots[v_roots > 0]
    
    valid_solutions = []
    
    for v in v_roots:
        numerator = c**2/b**2 * (1 + v**2 - 2*v*p) - 1
        denominator = 2 * (q - c**2/b**2 * v)
        
        if abs(denominator) < 1e-10:
            continue
            
        u = numerator / denominator
        
        if u <= 0:
            continue
        
        s1_squared = b**2 / (1 + u**2 - 2*u*q)
        
        if s1_squared <= 0:
            continue
            
        s1 = np.sqrt(s1_squared)
        s2 = u * s1
        s3 = v * s1
        
        P1_cam = s1 * x1
        P2_cam = s2 * x2
        P3_cam = s3 * x3
        
        valid_solutions.append((P1_cam, P2_cam, P3_cam))
    
    best_error = float('inf')
    R = None
    t = None
    
    for P1_cam, P2_cam, P3_cam in valid_solutions:
        X_cam = np.vstack([P1_cam, P2_cam, P3_cam])
        Y_world = Pw[:3]
        
        R_temp, t_temp = Procrustes(X_cam, Y_world)
        
        error = 0
        for i in range(len(Pw)):
            P_world = Pw[i]
            P_cam_expected = R_temp @ P_world + t_temp
            
            if i < 3:
                P_cam_actual = X_cam[i]
                error += np.linalg.norm(P_cam_expected - P_cam_actual)
        
        if error < best_error:
            best_error = error
            R = R_temp
            t = t_temp
    
    

    

    # Invoke Procrustes function to find R, t
    # You may need to select the R and t that could transoform all 4 points correctly. 
    # R,t = Procrustes(Pc_3d, Pw[1:4])
    ##### STUDENT CODE END #####

    return R, t

def Procrustes(X, Y):
    """
    Solve Procrustes: Y = RX + t


    Input:
        X: Nx3 numpy array of N points in camera coordinate (returned by your P3P)
        Y: Nx3 numpy array of N points in world coordinate
    Returns:
        R: 3x3 numpy array describing camera orientation in the world (R_wc)
        t: (3,) numpy array describing camera translation in the world (t_wc)

    """
    
    X_centroid = np.mean(X, axis=0)
    Y_centroid = np.mean(Y, axis=0)
    
    X_centered = X - X_centroid
    Y_centered = Y - Y_centroid
    
    H = X_centered.T @ Y_centered

    U, S, Vt = np.linalg.svd(H)
    
    R = Vt.T @ U.T
    
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = Y_centroid - R @ X_centroid
    
    return R, t
