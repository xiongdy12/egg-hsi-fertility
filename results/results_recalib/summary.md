# Rekalibrasi ambang pada uji temporal

uji: 509 telur, 10 tanggal: 19Dec, 22Jan, 23Jan, 24Jan, 27Jan, 28Jan, 29Jan, 30Jan, 31Jan, 03Feb

## A. Satu batch kalibrasi (22Jan, n=49), evaluasi pada 412 telur sesudahnya
PLS-DA                 tanpa=0.634 -> kalibrasi=0.654 [0.611,0.697] (delta=-2.63; McNemar p=0.514) | AUC=0.750 | batas atas=0.705
YOLO11s                tanpa=0.637 -> kalibrasi=0.731 [0.689,0.774] (delta=-2.60; McNemar p=6.57e-05) | AUC=0.801 | batas atas=0.740
Non-spatial control    tanpa=0.620 -> kalibrasi=0.680 [0.638,0.725] (delta=-3.23; McNemar p=0.0317) | AUC=0.741 | batas atas=0.687
Anchored YOLO11s       tanpa=0.637 -> kalibrasi=0.713 [0.670,0.754] (delta=-3.36; McNemar p=0.012) | AUC=0.791 | batas atas=0.726
Fusion PLS+YOLO        tanpa=0.639 -> kalibrasi=0.686 [0.642,0.729] (delta=-2.39; McNemar p=0.124) | AUC=0.786 | batas atas=0.734

## B. m telur berlabel per batch (m/2 per kelas), evaluasi pada sisa batch; rata-rata [2.5, 97.5 persentil]
PLS-DA                 m=0: 0.652 | m=4: 0.745 [0.710,0.770] | m=8: 0.752 [0.727,0.777] | m=16: 0.751 [0.722,0.780]
YOLO11s                m=0: 0.670 | m=4: 0.761 [0.727,0.788] | m=8: 0.771 [0.742,0.794] | m=16: 0.775 [0.746,0.803]
Non-spatial control    m=0: 0.646 | m=4: 0.738 [0.702,0.768] | m=8: 0.749 [0.724,0.774] | m=16: 0.755 [0.725,0.788]
Anchored YOLO11s       m=0: 0.656 | m=4: 0.791 [0.760,0.817] | m=8: 0.801 [0.775,0.823] | m=16: 0.807 [0.781,0.831]
Fusion PLS+YOLO        m=0: 0.666 | m=4: 0.766 [0.734,0.793] | m=8: 0.774 [0.751,0.799] | m=16: 0.778 [0.751,0.808]

## C. Bergulir: tanggal ke-i dikalibrasi dengan semua tanggal uji sebelumnya (evaluasi tanggal ke-2 dst.)
PLS-DA                 tanpa=0.638 -> bergulir=0.667 [0.627,0.709] (McNemar p=0.206)
YOLO11s                tanpa=0.646 -> bergulir=0.708 [0.671,0.746] (McNemar p=0.000154)
Non-spatial control    tanpa=0.614 -> bergulir=0.648 [0.608,0.689] (McNemar p=0.097)
Anchored YOLO11s       tanpa=0.636 -> bergulir=0.689 [0.650,0.728] (McNemar p=0.00728)
Fusion PLS+YOLO        tanpa=0.644 -> bergulir=0.693 [0.654,0.731] (McNemar p=0.014)