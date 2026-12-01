# Pembanding transformer (LODO, seed 0)

YOLO11s (all16)                      bal_acc=0.844 [0.822,0.863] AUC=0.922 MCC=0.687 | McNemar vs YOLO11s p=1 (0/0)
Swin-T (all16, pretrained)           bal_acc=0.477 [0.459,0.494] AUC=0.469 MCC=-0.075 | McNemar vs YOLO11s p=1.62e-79 (88/537)
SSFTT-style transformer (75 bins)    bal_acc=0.801 [0.778,0.822] AUC=0.869 MCC=0.604 | McNemar vs YOLO11s p=0.000344 (80/133)
HybridSN 3D-2D (75 bins)             bal_acc=0.824 [0.802,0.844] AUC=0.897 MCC=0.648 | McNemar vs YOLO11s p=0.109 (91/115)
