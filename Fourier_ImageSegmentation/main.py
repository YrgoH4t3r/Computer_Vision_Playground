from utils import *
from sklearn.cluster import KMeans


H = np.array([0.009, 0.027, 0.065, 0.122, 0.177, 0.200, 0.177, 0.122, 0.065, 0.027, 0.009])
G = np.array([0.013, 0.028, 0.048, 0.056, 0.039, 0.000, -0.039, -0.056, -0.048, -0.028, -0.013]) #given
m = np.arange(-5, 6)
n = np.linspace(-0.5, 0.5, 100)

def D1_mean(signal: np.array) -> np.array:
    tmp = np.array([np.sum(signal * np.exp(-1j * 2 * np.pi * fi * m))for fi in n])
    return np.abs(tmp)


def D2_magn(signal1:np.array, signal2:np.array):

    return np.abs(np.outer(D1_mean(signal1), D1_mean(signal2)))


def filter1(image:np.array)->np.array:
    kernel = normalize(image)
    return cv2.filter2D(kernel,-1,np.outer(H,G)) 

def filter2(image:np.array)->np.array:
    kernel = normalize(image)
    return cv2.filter2D(kernel,-1,np.outer(G,H)) 






# # ------staring 1d and 2d diagrams----###
# plt.figure(figsize=(12,4))
# plt.subplot(1,2,1)
# plt.plot(n, np.abs(D1_mean(H)))
# plt.title('|H(f)|')
# plt.xlabel('Frequency')
# plt.ylabel('Magnitude')

# plt.subplot(1,2,2)
# plt.plot(n, np.abs(D1_mean(G)))
# plt.title('|G(f)|')
# plt.xlabel('Frequency')
# plt.ylabel('Magnitude')
# plt.show()

# plt.figure(figsize=(12,4))
# plt.plot(n,D2_magn(G,H))
# plt.title('H(m)G(n)')
# plt.xlabel('Frequency')
# plt.ylabel('Magnitude')
# plt.show()

#----3d---#

# D2 = D2_magn(H, G)

# X, Y = np.meshgrid(n, n)
# Z = D2

# fig = plt.figure(figsize=(8,6))
# ax = fig.add_subplot(111, projection='3d')
# ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')
# ax.set_xlabel('Frequency m')
# ax.set_ylabel('Frequency n')
# ax.set_zlabel('|H(fm) G(fn)|')
# plt.title('2D Frequency Response')
# plt.show()


# # # --theta and A 
# plt.figure(figsize=(15,5))
# plt.subplot(1,3,2)
# plt.imshow(A, cmap='gray')
# plt.title('A')

# plt.subplot(1,3,3)
# plt.imshow(theta, cmap='gray')
# plt.title('theta')

# plt.subplot(1,3,1)
# plt.imshow(image, cmap='gray')
# plt.title('Original Image')

# plt.show()

# #--final kmeans image ----###

# images = ImageLoader("./",colour=False)
# path,image=next(images)

# y1 = filter1(image)
# y2 = filter2(image)

# A = cv2.normalize(np.square(y1) + np.square(y2), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
# theta = (np.arctan2(np.abs(y2), np.abs(y1)) / (np.pi/2) * 255).clip(0, 255).astype(np.uint8)


# y1 = filter1(image)
# y2 = filter2(image)

# theta_rad = np.arctan2(np.abs(y2), np.abs(y1))
# A = cv2.normalize(np.square(y1) + np.square(y2), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# M = np.mean(A)
# maskS = A > M
# thetaS = theta_rad[maskS].reshape(-1,1)

# centres = np.array([0, 0.15*np.pi, 0.35*np.pi, 0.5*np.pi]).reshape(-1,1) 
# kmeans = KMeans(n_clusters=4, init=centres, n_init=1)
# kmeans.fit(thetaS)
# ThetaK = np.sort(kmeans.cluster_centers_.flatten())

# L = np.zeros_like(A, dtype=np.uint8)
# thetaS = theta_rad[maskS]

# cond1 = thetaS <= 0.5*(ThetaK[0] + ThetaK[1])
# cond2 = thetaS >= 0.5*(ThetaK[2] + ThetaK[3])
# cond3 = (thetaS > 0.5*(ThetaK[0] + ThetaK[1])) & (thetaS <= 0.5*(ThetaK[1] + ThetaK[2]))
# cond4 = (thetaS > 0.5*(ThetaK[1] + ThetaK[2])) & (thetaS < 0.5*(ThetaK[2] + ThetaK[3]))

# slice = L[maskS]
# slice[cond1] = 1
# slice[cond2] = 2
# slice[cond3] = 3
# slice[cond4] = 4
# L[maskS] = slice

# cmap = {
# 0: [0,0,0],
# 1: [255,255,0],
# 2: [255,0,0],
# 3: [0,255,0],
# 4: [0,0,255]
# }

# L_colour = np.zeros((L.shape[0], L.shape[1], 3), dtype=np.uint8)
# for k, colour in cmap.items():
#     L_colour[L==k] = colour

# plt.figure(figsize=(6,6))
# plt.imshow(L_colour)
# plt.axis('off')
# plt.title('5-class segmentation')
# plt.show()
