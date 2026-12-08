# Factory Pulse Vision

MetroPT-3 sensör verileriyle bir hava kompresörü için erken uyarı prototipi.
Projede motor akımına dayalı alarm kuralı, Isolation Forest deneyleri ve
geçmiş sensör kaydını oynatan bir demo bulunuyor.

## Çalıştırma

1. Python ortamına `pandas`, `matplotlib`, `ipykernel` ve `scikit-learn` kur.
2. [MetroPT-3 veri setini](https://archive.ics.uci.edu/dataset/791/metropt%2B3%2B)
   indir ve ZIP'ten çıkan CSV'yi `data/raw/` klasörüne koy.
3. VS Code'da `notebooks/01_metropt_veri_inceleme.ipynb` dosyasını aç ve
   hücreleri sırayla çalıştır.

İlk demoda motor akımı kuralı, incelenen bir hava kaçağının raporlanan
başlangıcından 6 dakika 20 saniye önce uyarı üretti. Bu sonuç geçmiş
kayıt üzerinde yapılan bir keşif denemesine aittir.

## Motor akımı alarmı

Notebook, yüksek akım dönemlerini ve toparlanma sonrası bildirimleri
`alarm_rules.py` modülünden hesaplar. Modül, kronolojik ve benzersiz zaman
damgalarıyla indekslenmiş, eksik değerleri temizlenmiş bir akım serisi bekler.
