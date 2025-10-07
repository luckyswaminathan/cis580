import numpy as np

def est_pixel_world(pixels, R_wc, t_wc, K):
    """
    Estimate the world coordinates of a point given a set of pixel coordinates.
    The points are assumed to lie on the x-y plane in the world.
    Input:
        pixels: N x 2 coordiantes of pixels
        R_wc: (3, 3) Rotation of camera in world
        t_wc: (3, ) translation from world to camera
        K: 3 x 3 camara intrinsics
    Returns:
        Pw: N x 3 points, the world coordinates of pixels
    """

    ##### STUDENT CODE START #####
    
    ## K \in R 3x3 intrinsics

    Pw = []
    for pixel in pixels:
        homogenous_pixel = np.concatenate([pixel, [1]])
        
        ray_cam = np.linalg.inv(K) @ homogenous_pixel
        
        ray_world = R_wc @ ray_cam
        

        s = -t_wc[2] / ray_world[2]
        

        world_pixel = s * ray_world + t_wc
        
        Pw.append(world_pixel)
    Pw = np.array(Pw)

    ##### STUDENT CODE END #####
    
    return Pw
