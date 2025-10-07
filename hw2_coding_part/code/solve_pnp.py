from est_homography import est_homography
import numpy as np

def PnP(Pc, Pw, K=np.eye(3)):
    """
    Solve Perspective-N-Point problem with collineation assumption, given correspondence and intrinsic

    Input:
        Pc: 4x2 numpy array of pixel coordinate of the April tag corners in (x,y) format
        Pw: 4x3 numpy array of world coordinate of the April tag corners in (x,y,z) format
    Returns:
        R: 3x3 numpy array describing camera orientation in the world (R_wc)
        t: (3, ) numpy array describing camera translation in the world (t_wc)

    """

    ##### STUDENT CODE START #####

    # Homography Approach
    # Following slides: Pose from Projective Transformation
    Pw = Pw[:, :2]
    H = est_homography(Pc, Pw)

    H_prime = np.linalg.inv(K) @ H 

    a = H_prime[:, 0]
    b = H_prime[:, 1]
    c = H_prime[:, 2]

    ab_matrix = np.column_stack([a, b])
    U, singular_values, VT = np.linalg.svd(ab_matrix, full_matrices=False)
    
    s1 = singular_values[0]
    s2 = singular_values[1]
    
    r1_r2 = U @ VT
    r1 = r1_r2[:, 0]
    r2 = r1_r2[:, 1]
    
    lambda_val = (s1 + s2) / 2
    
    t = c / lambda_val
    
    r3 = np.cross(r1, r2)
    
    R = np.column_stack([r1, r2, r3])
    
    if np.linalg.det(R) < 0:
        R = -R
        t = -t

    ##### STUDENT CODE END #####

    return R, t
