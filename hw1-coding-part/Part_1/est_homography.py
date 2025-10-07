import numpy as np


def est_homography(X, Y):
    """
    Calculates the homography of two planes, from the plane defined by X
    to the plane defined by Y. In this assignment, X are the coordinates of the
    four corners of the soccer goal while Y are the four corners of the penn logo

    Input:
        X: 4x2 matrix of (x,y) coordinates of goal corners in video frame
        Y: 4x2 matrix of (x,y) coordinates of logo corners in penn logo
    Returns:
        H: 3x3 homogeneours transformation matrix s.t. Y ~ H*X

    """

    ##### STUDENT CODE START #####
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)


    A = []
    for (x, y), (u, v) in zip(X, Y):
        A.append([ x,  y, 1.0, 0.0, 0.0, 0.0, -u*x, -u*y, -u])
        A.append([0.0, 0.0, 0.0,  x,  y, 1.0, -v*x, -v*y, -v])
    A = np.asarray(A, dtype=np.float64)

    Ut, St, Vt = np.linalg.svd(A)
    h = Vt[-1, :]
    H = h.reshape(3, 3)

    if np.abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]

    
    ##
    ##### STUDENT CODE END #####

    return H


if __name__ == "__main__":
    # You could run this file to test out your est_homography implementation
    #   $ python est_homography.py
    # Here is an example to test your code, 
    # but you need to work out the solution H yourself.
    X = np.array([[0, 0],[0, 10], [5, 0], [5, 10]])
    Y = np.array([[3, 4], [4, 11],[8, 5], [9, 12]])
    H = est_homography(X, Y)
    print(H)