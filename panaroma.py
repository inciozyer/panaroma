import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import tkinter as tk
from tkinter import filedialog
from math import log10, sqrt

# =============================================================================
# YARDIMCI SINIF VE FONKSİYONLAR
# =============================================================================

def show_images(titles, images, figsize=(15, 5)):
    """Görüntüleri yan yana çizdirmek için yardımcı fonksiyon."""
    plt.figure(figsize=figsize)
    for i in range(len(images)):
        plt.subplot(1, len(images), i+1)
        if len(images[i].shape) == 3:
            plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
        else:
            plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    plt.show()

def calculate_psnr_mse(original, compressed):
    """Görüntü kalitesi metrikleri: MSE ve PSNR hesaplar."""
    mse = np.mean((original - compressed) ** 2)
    if mse == 0:
        return 0, 100
    max_pixel = 255.0
    psnr = 20 * log10(max_pixel / sqrt(mse))
    return mse, psnr

# =============================================================================
# 2. ÖDEVİN KAPSAMI - ADIM ADIM UYGULAMA
# =============================================================================

# --- 2.1. Ön İşleme ve Sayısallaştırma ---
def bolum_2_1_on_isleme(image_paths):
    print("\n=== 2.1. Ön İşleme ve Sayısallaştırma ===")
    processed_images = []
    target_height = 800  # Ortak boyutlandırma için hedef yükseklik

    for idx, path in enumerate(image_paths):
        img = cv2.imread(path)
        if img is None: continue
        
        # [cite: 9] Temel özelliklerin incelenmesi (boyut, veri tipi, dinamik aralık)
        h, w, c = img.shape
        dtype = img.dtype
        min_val, max_val, _, _ = cv2.minMaxLoc(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        
        print(f"Görüntü {idx+1}: Boyut={w}x{h}, Tip={dtype}, Dinamik Aralık=[{min_val}-{max_val}]")
        
        # [cite: 10] Yeniden örnekleme yöntemleri kullanılarak ortak boyuta getirilmesi
        scale_ratio = target_height / h
        new_dim = (int(w * scale_ratio), target_height)
        resized_img = cv2.resize(img, new_dim, interpolation=cv2.INTER_AREA)
        processed_images.append(resized_img)
        
    print(f"-> {len(processed_images)} görüntü ortak yüksekliğe ({target_height}px) getirildi.")
    return processed_images

# --- 2.2. Histogram Tabanlı İşlemler ---
def bolum_2_2_histogram(img):
    print("\n=== 2.2. Histogram Tabanlı İşlemler ===")
    
    # [cite: 12] Gri seviye dönüşümü
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # [cite: 13] Parlaklık ve kontrast düzenlemeleri (Linear: alpha*x + beta)
    alpha = 1.2 # Kontrast
    beta = 30   # Parlaklık
    adjusted = cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)
    
    # [cite: 15] Histogram eşitleme
    equalized = cv2.equalizeHist(gray)
    
    # [cite: 14] Farklı gamma değerlerinin etkilerinin incelenmesi
    gamma_05 = np.array(255 * (gray / 255) ** 0.5, dtype='uint8')
    gamma_20 = np.array(255 * (gray / 255) ** 2.0, dtype='uint8')

    # Görselleştirme ve Histogram Analizleri [cite: 12]
    titles = ['Orijinal Gri', 'Parlaklık/Kontrast', 'Hist. Eşitleme', 'Gamma 0.5', 'Gamma 2.0']
    images = [gray, adjusted, equalized, gamma_05, gamma_20]
    
    plt.figure(figsize=(15, 8))
    for i in range(5):
        plt.subplot(2, 5, i+1), plt.imshow(images[i], cmap='gray'), plt.title(titles[i]), plt.axis('off')
        plt.subplot(2, 5, i+6), plt.hist(images[i].ravel(), 256, [0, 256]), plt.title("Histogram")
    plt.tight_layout()
    plt.show()

# --- 2.3. Gürültü Modellemesi ve Gürültü Azaltma ---
def gürültü_ekle_gauss(img):
    """Görüntüye Gauss gürültüsü ekler."""
    row, col, ch = img.shape
    mean = 0
    var = 0.01
    sigma = var ** 0.5
    gauss = np.random.normal(mean, sigma, (row, col, ch))
    gauss = gauss.reshape(row, col, ch)
    noisy = img.astype('float32') / 255.0 + gauss
    noisy = np.clip(noisy, 0, 1)
    return (noisy * 255).astype(np.uint8)

def gürültü_ekle_tuz_biber(img, prob=0.02):
    """Görüntüye Tuz-Biber gürültüsü ekler."""
    output = np.copy(img)
    # Tuz (Beyaz)
    num_salt = np.ceil(prob * img.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in img.shape]
    output[tuple(coords)] = 255
    # Biber (Siyah)
    num_pepper = np.ceil(prob * img.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in img.shape]
    output[tuple(coords)] = 0
    return output

def bolum_2_3_gurultu(images):
    print("\n" + "="*50)
    print("=== 2.3. GÜRÜLTÜ MODELLEMESİ VE FİLTRE KARŞILAŞTIRMASI ===")
    print("="*50)
    
    # [cite: 18] En az iki görüntü üzerinde işlem yapılması isteniyor
    targets = images[:2] 
    
    for img_idx, original_img in enumerate(targets):
        print(f"\n--- GÖRÜNTÜ {img_idx + 1} ANALİZİ ---")
        
        # Orijinal görüntüyü RGB'ye çevir (Matplotlib için)
        if len(original_img.shape) == 2:
            original_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
        
        # 1. Gürültüleri Oluştur [cite: 18]
        noisy_gauss = gürültü_ekle_gauss(original_img)
        noisy_sp = gürültü_ekle_tuz_biber(original_img, prob=0.05)
        
        # Gürültü listesi
        noise_types = [
            ("Gauss Gürültüsü", noisy_gauss),
            ("Tuz-Biber Gürültüsü", noisy_sp)
        ]
        
        # Filtre Tanımları [cite: 19]
        # (Adı, Fonksiyonu)
        filters = [
            ("Ortalama (Mean)", lambda x: cv2.blur(x, (5, 5))),
            ("Gaussian Blur",   lambda x: cv2.GaussianBlur(x, (5, 5), 0)),
            ("Median Blur",     lambda x: cv2.medianBlur(x, 5))
        ]
        
        # --- Görselleştirme Hazırlığı ---
        # 2 Satır (Gürültü tipleri), 4 Sütun (Gürültülü Hal + 3 Filtre Sonucu)
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle(f"Görüntü {img_idx + 1}: Gürültü ve Filtre Performans Karşılaştırması", fontsize=16)
        
        print(f"{'Gürültü Tipi':<20} | {'Filtre Tipi':<15} | {'MSE':<10} | {'PSNR (dB)':<10}")
        print("-" * 65)

        for i, (noise_name, noisy_img) in enumerate(noise_types):
            # İlk sütuna gürültülü resmi koy
            axes[i, 0].imshow(cv2.cvtColor(noisy_img, cv2.COLOR_BGR2RGB))
            axes[i, 0].set_title(f"{noise_name}", fontsize=12, color='red')
            axes[i, 0].axis('off')
            
            # Filtreleri uygula ve metrikleri hesapla
            for j, (filter_name, filter_func) in enumerate(filters):
                # Filtreyi uygula
                restored_img = filter_func(noisy_img)
                
                # Metrikleri Hesapla [cite: 20]
                mse, psnr = calculate_psnr_mse(original_img, restored_img)
                
                # Konsola yazdır
                print(f"{noise_name:<20} | {filter_name:<15} | {mse:<10.2f} | {psnr:<10.2f}")
                
                # Grafiğe çizdir (Sütunlar 1, 2, 3)
                axes[i, j+1].imshow(cv2.cvtColor(restored_img, cv2.COLOR_BGR2RGB))
                axes[i, j+1].set_title(f"{filter_name}\nPSNR: {psnr:.2f} dB", fontsize=10)
                axes[i, j+1].axis('off')

        plt.tight_layout()
        plt.show()
        print("-" * 65)
        print("YORUM: Genellikle Gauss gürültüsünde 'Gaussian Blur', Tuz-Biber gürültüsünde 'Median Blur' en yüksek PSNR değerini vermelidir.")

# --- 2.4. Uzamsal Filtreleme ve Keskinleştirme ---
def bolum_2_4_uzamsal(img):
    print("\n=== 2.4. Uzamsal Filtreleme ===")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # [cite: 22] Laplacian tabanlı keskinleştirme
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharp_lap = cv2.convertScaleAbs(gray - laplacian) # Orijinal - Laplacian = Keskinleştirme
    
    # [cite: 22] Unsharp Masking
    gaussian = cv2.GaussianBlur(gray, (9,9), 10.0)
    unsharp_mask = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0)
    
    # [cite: 22] High-boost Filtreleme (A * Orijinal - LowPass)
    A = 2.0 # [cite: 23] Parametre değişimi örneği (Boost factor)
    high_boost = cv2.addWeighted(gray, A, gaussian, -(A-1), 0)
    
    show_images(
        ["Orijinal", "Laplacian Sharp", "Unsharp Mask", f"High-Boost (A={A})"],
        [gray, sharp_lap, unsharp_mask, high_boost]
    )

# --- 2.5. Kenar Tespiti ---
def bolum_2_5_kenar(img):
    print("\n=== 2.5. Kenar Tespiti ===")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_blur = cv2.GaussianBlur(gray, (3,3), 0) # Gürültü dayanıklılığı için
    
    # [cite: 25] Sobel Yöntemi
    sobelx = cv2.Sobel(img_blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_blur, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(sobelx, sobely)
    
    # [cite: 25] Prewitt Yöntemi (Kernel elle tanımlanır)
    kernelx = np.array([[1,1,1],[0,0,0],[-1,-1,-1]])
    kernely = np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
    prewittx = cv2.filter2D(img_blur, -1, kernelx)
    prewitty = cv2.filter2D(img_blur, -1, kernely)
    prewitt_mag = np.hypot(prewittx, prewitty) # Magnitude
    
    # [cite: 25] Canny Yöntemi
    canny = cv2.Canny(img_blur, 100, 200)
    
    # [cite: 26] Karşılaştırma notu: Canny gürültüye daha dayanıklıdır ve ince kenarları bulur.
    show_images(
        ["Orijinal", "Sobel Magnitude", "Prewitt Magnitude", "Canny"],
        [gray, np.abs(sobel_mag), np.abs(prewitt_mag), canny]
    )

# --- 2.6. Renk Uzayı Dönüşümleri ---
def bolum_2_6_renk(img):
    print("\n=== 2.6. Renk Uzayı Dönüşümleri ===")
    
    # [cite: 28] RGB -> HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    #  V kanalı üzerinde parlaklık artırma
    v_new = cv2.add(v, 50) # Parlaklığı 50 birim artır
    hsv_new = cv2.merge((h, s, v_new))
    img_from_hsv = cv2.cvtColor(hsv_new, cv2.COLOR_HSV2BGR)
    
    # [cite: 28] RGB -> YCbCr
    ycbcr = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cb, cr = cv2.split(ycbcr)
    
    #  Y kanalı üzerinde parlaklık azaltma
    y_new = cv2.subtract(y, 50)
    ycbcr_new = cv2.merge((y_new, cb, cr))
    img_from_ycbcr = cv2.cvtColor(ycbcr_new, cv2.COLOR_YCrCb2BGR)
    
    # [cite: 30] Renk doğruluğu görselleştirmesi
    show_images(
        ["Orijinal RGB", "HSV Modifiyeli (Daha Parlak)", "YCbCr Modifiyeli (Daha Karanlık)"],
        [img, img_from_hsv, img_from_ycbcr]
    )

# --- 2.7. ve 2.8. Özellik Çıkarımı, Eşleştirme ve Panorama ---
def bolum_2_7_ve_2_8_panorama(images):
    print("\n=== 2.7 & 2.8 Özellik Çıkarımı ve Panorama ===")
    
    if len(images) < 2: return
    img1 = images[0]
    img2 = images[1]
    
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    # [cite: 32] Köşe Tespiti (Harris)
    dst = cv2.cornerHarris(gray1, 2, 3, 0.04)
    img_harris = img1.copy()
    img_harris[dst > 0.01 * dst.max()] = [0, 0, 255]
    
    # [cite: 33] Anahtar nokta ve öznitelik çıkarımı (SIFT)
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    
    # [cite: 36] Descriptor tabanlı eşleştirme
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    
    # Lowe's ratio test (İyi eşleşmeleri filtrele)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
            
    print(f"-> Bulunan özellik sayısı: {len(kp1)}, İyi eşleşme sayısı: {len(good)}")

    # [cite: 37] Yanlış eşleşmelerin RANSAC ile elenmesi ve Homografi [cite: 38]
    if len(good) > 10:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        matchesMask = mask.ravel().tolist()
        
        draw_params = dict(matchColor=(0, 255, 0), singlePointColor=None, matchesMask=matchesMask, flags=2)
        img_matches = cv2.drawMatches(img1, kp1, img2, kp2, good, None, **draw_params)
        
        show_images(["Harris Köşeler", "SIFT + RANSAC Eşleşmeleri"], [img_harris, img_matches], figsize=(15,8))
    else:
        print("Yetersiz eşleşme, homografi hesaplanamadı.")
        M = None

    #  Panorama oluşturma (Stitcher API kullanarak çoklu birleştirme)
    print("-> Gelişmiş Panorama Oluşturuluyor...")
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, panorama = stitcher.stitch(images)
    
    if status == cv2.Stitcher_OK:
        # Siyah kenarları kırpma (Opsiyonel estetik düzeltme)
        gray_pan = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray_pan, 1, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
            panorama = panorama[y:y+h, x:x+w]
            
        plt.figure(figsize=(18, 6))
        plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
        plt.title("Nihai Panorama Sonucu ")
        plt.axis('off')
        plt.show()
        
        # Sonucu kaydet
        cv2.imwrite("final_panorama.jpg", panorama)
        print("-> Panorama 'final_panorama.jpg' olarak kaydedildi.")
    else:
        print(f"Panorama hatası oluştu. Hata kodu: {status}")

# =============================================================================
# ANA AKIŞ
# =============================================================================
if __name__ == "__main__":
    print("Lütfen analiz için en az 4 adet ardışık/panoramik fotoğraf seçin...")
    
    # Dosya seçimi arayüzü
    root = tk.Tk()
    root.withdraw()
    file_paths = list(filedialog.askopenfilenames(
        title="Görüntü İşleme Ödevi İçin Resimleri Seç",
        filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.bmp")]
    ))
    
    if len(file_paths) >= 4:
        # Görüntüleri sırala (adlarına göre)
        file_paths.sort()
        
        # 2.1 Ön İşleme
        imgs = bolum_2_1_on_isleme(file_paths)
        
        # Diğer aşamalar
        bolum_2_2_histogram(imgs[0])       # Bir görüntüde histogram analizi
        bolum_2_3_gurultu(imgs)            # İki görüntüde gürültü analizi
        bolum_2_4_uzamsal(imgs[1])         # Bir görüntüde uzamsal filtreler
        bolum_2_5_kenar(imgs[1])           # Bir görüntüde kenar tespiti
        bolum_2_6_renk(imgs[2])            # Renk uzayı dönüşümleri
        bolum_2_7_ve_2_8_panorama(imgs)    # Tüm görüntülerle panorama
        
        print("\n=== TÜM İŞLEMLER TAMAMLANDI ===")
    else:
        print("HATA: Ödev tanımı gereği [cite: 6] en az 4 görüntü seçmelisiniz.")