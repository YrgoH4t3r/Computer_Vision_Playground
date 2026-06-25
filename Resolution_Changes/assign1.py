from utils import *
from matplotlib import pyplot as plt
import numpy as np
import cv2
def downsize(image: np.ndarray) -> np.ndarray:
    A = 1 / 8
    x, y = image.shape
    nx = int(A * x)
    ny = int(A * y)
    image = cv2.resize(image, (ny, nx), interpolation=cv2.INTER_NEAREST)
    return image


def method1(image: np.ndarray):
    orig = image.copy()
    down = downsize(image)
    x, y = down.shape
    final = cv2.resize(down, (8 * x, 8 * y), interpolation=cv2.INTER_NEAREST)

    E = np.sqrt(np.mean((orig - final) ** 2)) / np.sqrt(np.mean(orig ** 2))
    Gh = np.sqrt(np.mean((orig[:, 1:] - orig[:, :-1]) ** 2)) / np.sqrt(np.mean(orig ** 2))
    Gv = np.sqrt(np.mean((orig[1:, :] - orig[:-1, :]) ** 2)) / np.sqrt(np.mean(orig ** 2))
    G = max(Gh, Gv)
    return E, G


def method2(image: np.ndarray):
    orig = image.copy()
    ox, oy = orig.shape
    smooth = antialias(image)
    down = downsize(smooth)
    final = cv2.resize(down, (oy, ox), interpolation=cv2.INTER_NEAREST)

    E = np.sqrt(np.mean((orig - final) ** 2)) / np.sqrt(np.mean(orig ** 2))
    Gh = np.sqrt(np.mean((orig[:, 1:] - orig[:, :-1]) ** 2)) / np.sqrt(np.mean(orig ** 2))
    Gv = np.sqrt(np.mean((orig[1:, :] - orig[:-1, :]) ** 2)) / np.sqrt(np.mean(orig ** 2))
    G = max(Gh, Gv)
    return E, G


def method3(image: np.ndarray):
    orig = image.copy()
    ox, oy = orig.shape
    smooth = antialias(orig)
    down = downsize(smooth)
    final = cv2.resize(down, (oy, ox), interpolation=cv2.INTER_CUBIC)

    E = np.sqrt(np.mean((orig - final) ** 2)) / np.sqrt(np.mean(orig ** 2))
    Gh = np.sqrt(np.mean((orig[:, 1:] - orig[:, :-1]) ** 2)) / np.sqrt(np.mean(orig ** 2))
    Gv = np.sqrt(np.mean((orig[1:, :] - orig[:-1, :]) ** 2)) / np.sqrt(np.mean(orig ** 2))
    G = max(Gh, Gv)
    return E, G

images = ImageLoader(directory_path="Brodatz", color=False);

g1 = [];
e1 = [];
g2 = [];
e2 = [];
g3 = [];
e3 = [];

for path, image in images:
    if image is not None:
        image=normalize(image);
        E1, G1 = method1(image);
        E2, G2 = method2(image);
        E3, G3 = method3(image);
        
        e1.append(E1);
        g1.append(G1);
        e2.append(E2);
        g2.append(G2);
        e3.append(E3);
        g3.append(G3);

g1 = np.array(g1);
e1 = np.array(e1);
g2 = np.array(g2);
e2 = np.array(e2);
g3 = np.array(g3);
e3 = np.array(e3);

def find_e(G, E):
    sol = np.polyfit(G, E, 1);
    a_1 = sol[0];
    a_0 = sol[1];
    return a_1, a_0;

a1_1, a0_1 = find_e(g1, e1);
a1_2, a0_2 = find_e(g2, e2);
a1_3, a0_3 = find_e(g3, e3);

plt.figure(figsize=(12, 8))
plt.style.use('ggplot')

plt.scatter(g1, e1, color='royalblue', alpha=0.6, s=50, label='Method 1 (N-N)')
G_line1 = np.linspace(g1.min(), g1.max(), 100)
E_line1 = a1_1 * G_line1 + a0_1
plt.plot(G_line1, E_line1, color='blue', linewidth=2.5, label=f'E1 = {a1_1:.4f}G + {a0_1:.4f}')


plt.scatter(g2, e2, color='crimson', alpha=0.6, s=50, label='Method 2 (N+AA - Nearest)')
G_line2 = np.linspace(g2.min(), g2.max(), 100)
E_line2 = a1_2 * G_line2 + a0_2
plt.plot(G_line2, E_line2, color='red', linewidth=2.5, label=f'E2 = {a1_2:.4f}G + {a0_2:.4f}')


plt.scatter(g3, e3, color='seagreen', alpha=0.6, s=50, label='Method 3 (N+AA - Cubic)')
G_line3 = np.linspace(g3.min(), g3.max(), 100)
E_line3 = a1_3 * G_line3 + a0_3
plt.plot(G_line3, E_line3, color='green', linewidth=2.5, label=f'E3 = {a1_3:.4f}G + {a0_3:.4f}')

plt.xlabel('G', fontsize=14, labelpad=10)
plt.ylabel('E', fontsize=14, labelpad=10)
plt.title('Experimental Results: E = α1G + α0', fontsize=16, fontweight='bold', pad=15)

plt.grid(True, alpha=0.3, linestyle='dashdot')
plt.legend(fontsize=12, loc='upper left', frameon=True, shadow=True)
plt.tight_layout()

plt.show()


print("=== AVERAGE VALUES ===")
print(f"Method 1 - Average E: {np.mean(e1):.6f}, Average G: {np.mean(g1):.6f}")
print(f"Method 2 - Average E: {np.mean(e2):.6f}, Average G: {np.mean(g2):.6f}")
print(f"Method 3 - Average E: {np.mean(e3):.6f}, Average G: {np.mean(g3):.6f}")

print("\n=== LINEAR REGRESSION COEFFICIENTS ===")
print(f"Method 1: E = {a1_1:.6f}G + {a0_1:.6f}")
print(f"Method 2: E = {a1_2:.6f}G + {a0_2:.6f}")
print(f"Method 3: E = {a1_3:.6f}G + {a0_3:.6f}")