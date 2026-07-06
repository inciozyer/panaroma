🚀 Proje Hakkında
Uygulama, temel görüntü sayısallaştırma işlemlerinden başlayarak, gürültü azaltma, uzamsal filtreleme, renk uzayı dönüşümleri ve özellik eşleştirme (SIFT, RANSAC, Homografi) algoritmalarını adım adım gerçekleştirmektedir.

🛠️ Temel Yetenekler
Ön İşleme: Görüntülerin ortak bir boyuta getirilmesi ve sayısallaştırılması.
Histogram Analizi: Kontrast/parlaklık düzenlemeleri, histogram eşitleme ve Gamma düzeltme.
Gürültü & Filtreleme: Gauss ve Tuz-Biber gürültüsü modellemesi ile Ortalama, Gaussian ve Median filtreleme performans analizi.
Uzamsal İşlemler: Laplacian, Unsharp Masking ve High-Boost filtreleme ile keskinleştirme.
Kenar Tespiti: Sobel, Prewitt ve Canny yöntemleri ile kenar analizi.
Renk Uzayları: RGB, HSV ve YCbCr dönüşümleri üzerinden görüntü modifikasyonu.
Özellik Çıkarımı ve Panorama: Harris köşe tespiti, SIFT öznitelik çıkarımı, RANSAC ile homografi hesaplama ve nihai panorama birleştirme.

⚙️ Teknik Gereksinimler
Proje Anaconda ortamı için optimize edilmiştir. Gerekli kütüphaneleri yüklemek için:
Bash
conda env create -f environment.yml
🚀 Nasıl Çalıştırılır?
Uygulamayı çalıştırın: python ana_script_adi.py

Açılan arayüzde analiz edilmesini istediğiniz en az 4 adet ardışık fotoğraf seçin.
Uygulama otomatik olarak:
Görüntüleri sıralar ve ölçeklendirir.
Gürültü ve filtreleme analizlerini görselleştirir.
Sonuçları PSNR ve MSE metrikleri ile değerlendirir.
Nihai panoramayı oluşturarak final_panorama.jpg olarak kaydeder.
Bu proje, görüntü işleme akademik müfredatı kapsamında geliştirilmiştir.
