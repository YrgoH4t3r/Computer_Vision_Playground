##author Georgios Gouvianakis 
##2nd assignment HY371 05/11/2025 
from utils import *
import numpy as np
import matplotlib.pyplot as plt

dataE = np.loadtxt("p_e.txt")
dataG = np.loadtxt("p_G.txt")
dataR = np.loadtxt("p_R.txt")

def imhist(X: np.ndarray) -> np.ndarray:
    histogram = np.zeros(256, dtype=float)
    for i in X.flatten():
        histogram[int(i)] += 1
    return histogram


def cumsum(hist: np.ndarray) -> np.ndarray:
    cumulative = np.zeros_like(hist, dtype=float)#give it same size as given array 
    cumulative[0] = hist[0]
    for i in range(1, len(hist)):
        cumulative[i] = cumulative[i-1] + hist[i]
    cumulative /= cumulative[-1]
    return np.clip(cumulative, 0, 1)



def histogram_match(p, p_target) -> np.ndarray:
    q = cumsum(p)
    qtar = cumsum(p_target)
    match = np.zeros(256, dtype=int)
    for i in range(256):
        match[i] = np.argmin(np.abs(qtar - q[i]))
    return match


def histogram_equalize(X: np.ndarray, p_target: np.ndarray) -> np.ndarray:
    
    hist = imhist(X)
    p = hist / np.sum(hist)
    T = histogram_match(p, p_target)
    Y = T[X]
    return np.clip(Y, 0, 255).astype(np.uint8)



def P0(p: np.ndarray) -> float:
    return p[0] / dataE[0]


def P1(L: int, P0: float) -> float:
    return P0 * dataE[L] + (1 - P0) * dataG[L]


def P2(L: int, P0: float) -> float:
    return P0 * dataE[L] + (1 - P0) * dataR[L]



images = ImageLoader(directory_path="MRI_Cardia", color=False)

for path, image in images:
    image = np.clip(image.astype(np.uint8), 0, 255)
    hist = imhist(image)
    p = hist / np.sum(hist)

    p0_value = P0(p)

    p1 = np.array([P1(L, p0_value) for L in range(256)], dtype=float)
    p2 = np.array([P2(L, p0_value) for L in range(256)], dtype=float)
    p1 = p1 / np.sum(p1)
    p2 = p2 / np.sum(p2)

    eq_p1 = histogram_equalize(image, p1)
    eq_p2 = histogram_equalize(image, p2)

    plt.figure(figsize=(8, 4))
    plt.plot(p, label='p̂(l) (image)')
    plt.plot(p1, label='p1(l)')
    plt.plot(p2, label='p2(l)')
    plt.title("PDFs")
    plt.xlabel("intensity (l)")
    plt.ylabel("probability")
    plt.legend()
    plt.grid(True)
    plt.show()

    T1 = histogram_match(p, p1)
    T2 = histogram_match(p, p2)
    

    
    Y1 = histogram_equalize(image, p1)  
    Y2 = histogram_equalize(image, p2)      

    eq_cv = cv2.equalizeHist(image)


    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    axes[0].imshow(image, cmap='gray'); axes[0].set_title('Original'); axes[0].axis('off')
    
    axes[1].imshow(Y1, cmap='gray'); axes[1].set_title('T1'); axes[1].axis('off')
    axes[2].imshow(Y2, cmap='gray'); axes[2].set_title('T2'); axes[2].axis('off')
    axes[3].imshow(eq_cv, cmap='gray'); axes[3].set_title('cv'); axes[3].axis('off')
    plt.tight_layout()
    plt.show()

    
    pY1 = imhist(Y1) / np.sum(imhist(Y1))
    pY2 = imhist(Y2) / np.sum(imhist(Y2))
    py = imhist(eq_cv)/np.sum(imhist(eq_cv))

    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    axs[0, 0].plot(p, color='b'); axs[0, 0].set_title("p̂(l) of X")
    axs[0, 1].plot(py, color='r'); axs[0, 1].set_title("p̂(l) of Y")
    axs[1, 0].plot(pY1, color='g'); axs[1, 0].set_title("p̂(l) of Y₁")
    axs[1, 1].plot(pY2, color='m'); axs[1, 1].set_title("p̂(l) of Y₂")
    for ax in axs.flat:
        ax.set_xlabel("l")
        ax.set_ylabel("probability")
        ax.grid(True)
    plt.tight_layout()
    plt.show()
