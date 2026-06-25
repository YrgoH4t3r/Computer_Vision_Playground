from utils import *
import math

# a = np.array([
#     [1, 0, -1],
#     [2, 0, -2],
#     [1, 0, -1]
# ])

# b = np.array([
#     [1,2,1],
#     [0,0,0],
#     [-1,-2,-1]
# ])


sList = [3, 5, 7]

sigmas = [1, np.sqrt(2), 2, 2*np.sqrt(2)]       

def my_conv(image, kernel):
    kernelFlip = np.flip(np.flip(kernel, axis=0), axis=1);
    H, W = kernelFlip.shape;
    spot = im2col(image, (H, W));
    
    kernelF = kernelFlip.reshape(-1, 1);
    resultF = np.dot(kernelF.T, spot);

    out_H = image.shape[0] - H + 1;
    out_W = image.shape[1] - W + 1;
    
    result = resultF.reshape(out_H, out_W);
    
    return result;

def my_separable_conv(img, HK, VK, pad_type):
    if pad_type == "zero":
        mode = "constant";
    elif pad_type == "replicate":
        mode = "edge";
    else:
        raise ValueError("padding has to be zero or replicate");

    padH = len(VK) // 2;
    padW = len(HK) // 2;

    img_padded = np.pad(img, ((padH, padH), (padW, padW)), mode=mode);

    newHK = HK.reshape(1, -1);
    flag = my_conv(img_padded, newHK);

    newVK = VK.reshape(-1, 1);
    out = my_conv(flag, newVK);

    return out;

def blurr_cv(image):
    results = [];
    for s in sList:
        ksize = 2 * math.ceil(2*s) + 1;
        results.append(cv2.GaussianBlur(image, (ksize, ksize), s));
    return results;

def blurr_my(image):
    results = [];
    for s in sList:
        ksize = 2 * math.ceil(2*s) + 1;
        k = cv2.getGaussianKernel(ksize, s);
        hor = k.flatten();
        ver = k.flatten();
        results.append(my_separable_conv(image, hor, ver, "replicate"));
    return results;

def cvblurr22(image):
    mean = cv2.blur(image, (5, 5));
    diff_sq = (image.astype(np.float64) - mean)**2;
    std_dev = np.sqrt(cv2.blur(diff_sq, (5, 5)));
    return std_dev;


def seprablefilter22(image):
    img_float = image.astype(np.float64);
    mean = my_separable_conv(img_float, np.full(5, 1/5), np.full(5, 1/5), "replicate");
    diff_sq = (img_float - mean)**2;
    std_dev = np.sqrt(my_separable_conv(diff_sq, np.full(5, 1/5), np.full(5, 1/5), "replicate"));
    return std_dev;

def laplasian_cv23(image, sigma):
    sigma2 = sigma;
    sigma1 = 1.28 * sigma2;
    ksize1 = 2 * int(np.ceil(2 * sigma1)) + 1;
    ksize2 = 2 * int(np.ceil(2 * sigma2)) + 1;
    g1 = cv2.GaussianBlur(image.astype(np.float64), (ksize1, ksize1), sigma1);
    g2 = cv2.GaussianBlur(image.astype(np.float64), (ksize2, ksize2), sigma2);
    log = g1 - g2;
    return log;

def my_laplasian23(image, sigma):
    sigma2 = sigma;
    sigma1 = 1.28 * sigma2;
    ksize1 = 2 * int(np.ceil(2*sigma1)) + 1;
    ksize2 = 2 * int(np.ceil(2*sigma2)) + 1;
    gk1 = cv2.getGaussianKernel(ksize1, sigma1);
    gk2 = cv2.getGaussianKernel(ksize2, sigma2);
    g1 = my_separable_conv(image.astype(np.float64), gk1.ravel(), gk1.ravel(), "replicate");
    g2 = my_separable_conv(image.astype(np.float64), gk2.ravel(), gk2.ravel(), "replicate");
    log = g1 - g2
    return log

# images = ImageLoader("images",color=False)

# for path, image in images:
   

# #--- 2.1 2.2
    
#     bin_original = imbinarize(image)

#     blur_cv21 = blurr_cv(image)
#     blur_my21 = blurr_my(image)

#     bin_cv21 = [imbinarize(b) for b in blur_cv21]
#     bin_my21 = [imbinarize(b) for b in blur_my21]

#     std_cv22 = cvblurr22(image)
#     std_my22 = seprablefilter22(image)

#     bin_cv22 = imbinarize(std_cv22)
#     bin_my22 = imbinarize(std_my22)



#     plt.figure(figsize=(12, 6))
#     plt.subplot(1,3,1)
#     plt.imshow(imbinarize(image), cmap='gray')
#     plt.title('original binary')

#     plt.subplot(1,3,2)
#     plt.imshow(bin_cv22, cmap='gray')
#     plt.title('CV blur Implementation')

#     plt.subplot(1,3,3)
#     plt.imshow(bin_my22, cmap='gray')
#     plt.title('Separable Filter Implementation')

#     plt.show()  

#-- 2.3

    # for sigma in sigmas:
    #     log_cv = laplasian_cv23(image, sigma)
    #     log_sep = my_laplasian23(image, sigma)
        
    #     bin_cv = imbinarize(log_cv)
    #     bin_sep = imbinarize(log_sep)
        
    #     plt.figure(figsize=(10,4))
        
    #     plt.subplot(1,4,1)
    #     plt.title(f"Laplacian σ={sigma:.2f}")
    #     plt.imshow(log_cv, cmap='gray')
    #     plt.axis('off')
        
    #     plt.subplot(1,4,2)
    #     plt.title(f"Binary cv2 σ={sigma:.2f}")
    #     plt.imshow(bin_cv, cmap='gray')
    #     plt.axis('off')
        
    #     plt.subplot(1,4,3)
    #     plt.title(f"laplasian σ={sigma:.2f}")
    #     plt.imshow(log_sep, cmap='gray')
    #     plt.axis('off')
        
    #     plt.subplot(1,4,4)
    #     plt.title(f"σ={sigma:.2f}")
    #     plt.imshow(bin_sep, cmap='gray')
    #     plt.axis('off')
        
    #     plt.show()

    ####------------------############------------ 2.3

    # for sigma in sigmas:
    #     log_cv = laplasian_cv23(image, sigma)
    #     log_sep = my_laplasian23(image, sigma)
        
    #     bin_cv = imbinarize(log_cv)
    #     bin_sep = imbinarize(log_sep)
        
    #     plt.figure(figsize=(10,4))
        
    #     plt.subplot(1,4,1)
    #     plt.title(f"LoG cv2 σ={sigma:.2f}")
    #     plt.imshow(log_cv, cmap='gray')
    #     plt.axis('off')
        
    #     plt.subplot(1,4,2)
    #     plt.title(f"Binarized cv2 σ={sigma:.2f}")
    #     plt.imshow(bin_cv, cmap='gray')
    #     plt.axis('off')
        
    #     plt.subplot(1,4,3)
    #     plt.title(f"LoG sep σ={sigma:.2f}")
    #     plt.imshow(log_sep, cmap='gray')
    #     plt.axis('off')
        
    #     plt.subplot(1,4,4)
    #     plt.title(f"Binarized sep σ={sigma:.2f}")
    #     plt.imshow(bin_sep, cmap='gray')
    #     plt.axis('off')
        
    #     plt.show()

    

    ####------------------############------------ 1)


    # plt.figure(figsize=(8, 10))

    # plt.subplot(4, 2, 1)
    # plt.imshow(image, cmap='gray')
    # plt.title("Original")
    # plt.axis('off')

    # plt.subplot(4, 2, 2)
    # plt.imshow(bin_original, cmap='gray')
    # plt.title("Binary Original")
    # plt.axis('off')

    

    # for i, s in enumerate(sList):
        
    #     plt.subplot(4, 2, 3 + i*2)
    #     plt.imshow(bin_cv[i], cmap='gray')
    #     plt.title(f"CVblur σ={s}")
    #     plt.axis('off')

        
    #     plt.subplot(4, 2, 4 + i*2)
    #     plt.imshow(bin_my[i], cmap='gray')
    #     plt.title(f"MyBlur σ={s}")
    #     plt.axis('off')

    # plt.tight_layout()
    # plt.show()