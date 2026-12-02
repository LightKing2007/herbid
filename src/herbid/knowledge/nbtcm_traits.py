"""L3 Pharmacopoeia Knowledge Base additions: complete NB-TCM-CHM 20 fruit/seed visual trait rules."""

from __future__ import annotations

from typing import Dict, List, Tuple

# Complete pharmacopoeia visual trait profiles for all 20 NB-TCM-CHM fruit/seed classes
# Format: (trait_key, expected_values, discriminative_weight, is_visual, conflict_is_fatal)
NBTCM20_META: List[Tuple[str, str, str, str]] = [
    # (herb_id, name_zh, latin_name, risk_level)
    ("NB01", "草豆蔻", "Alpiniae Katsumadai Semen", "NORMAL"),
    ("NB02", "砂仁", "Amomi Fructus", "NORMAL"),
    ("NB03", "白蔻", "Amomi Fructus Rotundus", "NORMAL"),
    ("NB04", "苦杏仁", "Armeniacae Semen Amarum", "HIGH"),
    ("NB05", "木瓜", "Chaenomelis Fructus", "NORMAL"),
    ("NB06", "山茱萸", "Corni Fructus", "NORMAL"),
    ("NB07", "山楂", "Crataegi Fructus", "NORMAL"),
    ("NB08", "小茴香", "Foeniculi Fructus", "NORMAL"),
    ("NB09", "连翘", "Forsythiae Fructus", "NORMAL"),
    ("NB10", "栀子", "Gardeniae Fructus", "NORMAL"),
    ("NB11", "地肤子", "Kochiae Fructus", "NORMAL"),
    ("NB12", "枸杞子", "Lycii Fructus", "NORMAL"),
    ("NB13", "乌梅", "Mume Fructus", "NORMAL"),
    ("NB14", "桃仁", "Persicae Semen", "NORMAL"),
    ("NB15", "补骨脂", "Psoraleae Fructus", "NORMAL"),
    ("NB16", "金樱子", "Rosae Laevigatae Frucyus", "NORMAL"),
    ("NB17", "覆盆子", "Rubi Fructus", "NORMAL"),
    ("NB18", "五味子", "Schisandrae Chinensis Fructus", "NORMAL"),
    ("NB19", "川楝子", "Toosendan Fructus", "HIGH"),
    ("NB20", "瓜蒌皮", "Trichosanthis Pericarpoium", "NORMAL"),
]

NBTCM20_VISUAL_TRAITS: Dict[str, List[Tuple[str, List[str], float, int, int]]] = {
    "Alpiniae Katsumadai Semen": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状", "不规则块状"], 1.2, 1, 0),
        ("surface_color", ["灰棕色", "暗褐色", "灰黄色"], 1.0, 1, 0),
        ("surface_texture", ["粗糙裂纹", "网状皱纹"], 1.1, 1, 0),
    ],
    "Amomi Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状"], 1.2, 1, 0),
        ("surface_color", ["灰棕色", "暗褐色", "红棕色"], 1.0, 1, 0),
        ("surface_texture", ["疣状突起", "粗糙裂纹"], 1.5, 1, 0),
        ("special_structures", ["硬刺", "果柄"], 1.4, 1, 0),
    ],
    "Amomi Fructus Rotundus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状"], 1.2, 1, 0),
        ("surface_color", ["黄白色", "灰黄色", "乳白色"], 1.5, 1, 0),
        ("surface_texture", ["纵向细纹", "光滑"], 1.2, 1, 0),
        ("special_structures", ["纵沟/棱线"], 1.3, 1, 0),
    ],
    "Armeniacae Semen Amarum": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状"], 1.2, 1, 0),
        ("surface_color", ["灰黄色", "灰棕色", "红棕色"], 1.0, 1, 0),
        ("surface_texture", ["纵向细纹", "光滑"], 1.1, 1, 0),
        ("special_structures", ["种脐"], 1.2, 1, 0),
    ],
    "Chaenomelis Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["斜切片", "不规则块状", "圆形切片"], 1.4, 1, 0),
        ("cut_type", ["厚片", "斜片", "块"], 1.3, 1, 0),
        ("surface_color", ["红棕色", "暗褐色", "灰棕色"], 1.1, 1, 0),
        ("surface_texture", ["网状皱纹", "粗糙裂纹"], 1.1, 1, 0),
    ],
    "Corni Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["片叶状", "不规则块状", "颗粒/籽粒状"], 1.2, 1, 0),
        ("surface_color", ["紫黑色", "红棕色", "暗褐色"], 1.4, 1, 0),
        ("surface_texture", ["网状皱纹", "光滑"], 1.2, 1, 0),
    ],
    "Crataegi Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["圆形切片", "斜切片"], 1.6, 1, 1),
        ("cut_type", ["薄片", "厚片"], 1.4, 1, 0),
        ("surface_color", ["红棕色", "黄白色", "灰黄色"], 1.2, 1, 0),
    ],
    "Foeniculi Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["细长条状", "颗粒/籽粒状"], 1.4, 1, 0),
        ("surface_color", ["黄绿色", "灰绿色", "灰黄色"], 1.5, 1, 0),
        ("surface_texture", ["纵向细纹"], 1.5, 1, 0),
        ("special_structures", ["纵沟/棱线", "果柄"], 1.4, 1, 0),
    ],
    "Forsythiae Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["不规则块状", "颗粒/籽粒状"], 1.2, 1, 0),
        ("surface_color", ["灰棕色", "灰黄色", "暗褐色"], 1.1, 1, 0),
        ("surface_texture", ["光滑", "纵向细纹"], 1.1, 1, 0),
        ("special_structures", ["果柄", "纵沟/棱线"], 1.2, 1, 0),
    ],
    "Gardeniae Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状", "不规则块状"], 1.2, 1, 0),
        ("surface_color", ["红棕色", "金黄色", "暗褐色"], 1.4, 1, 0),
        ("special_structures", ["纵沟/棱线", "花萼/花托"], 1.6, 1, 0),
    ],
    "Kochiae Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状"], 1.4, 1, 0),
        ("surface_color", ["灰绿色", "黄绿色", "灰黄色"], 1.5, 1, 0),
        ("surface_texture", ["绒毛/毛茸", "光滑"], 1.2, 1, 0),
    ],
    "Lycii Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状"], 1.4, 1, 0),
        ("surface_color", ["红棕色", "金黄色"], 1.6, 1, 0),
        ("surface_texture", ["网状皱纹"], 1.3, 1, 0),
    ],
    "Mume Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状", "不规则块状"], 1.2, 1, 0),
        ("surface_color", ["紫黑色", "暗褐色"], 1.7, 1, 1),
        ("surface_texture", ["网状皱纹", "粗糙裂纹"], 1.4, 1, 0),
    ],
    "Persicae Semen": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状"], 1.2, 1, 0),
        ("surface_color", ["红棕色", "灰棕色", "灰黄色"], 1.0, 1, 0),
        ("surface_texture", ["纵向细纹", "粗糙裂纹"], 1.1, 1, 0),
        ("special_structures", ["种脐"], 1.2, 1, 0),
    ],
    "Psoraleae Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状"], 1.4, 1, 0),
        ("surface_color", ["紫黑色", "暗褐色"], 1.6, 1, 0),
        ("surface_texture", ["网状皱纹", "光滑"], 1.2, 1, 0),
    ],
    "Rosae Laevigatae Frucyus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状", "不规则块状"], 1.2, 1, 0),
        ("surface_color", ["红棕色", "暗褐色"], 1.3, 1, 0),
        ("surface_texture", ["光滑", "疣状突起"], 1.3, 1, 0),
        ("special_structures", ["花萼/花托", "硬刺"], 1.5, 1, 0),
    ],
    "Rubi Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状"], 1.3, 1, 0),
        ("surface_color", ["灰绿色", "黄绿色", "灰黄色"], 1.5, 1, 0),
        ("surface_texture", ["绒毛/毛茸", "疣状突起"], 1.6, 1, 0),
    ],
    "Schisandrae Chinensis Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状"], 1.4, 1, 0),
        ("surface_color", ["紫黑色", "暗褐色", "红棕色"], 1.5, 1, 0),
        ("surface_texture", ["网状皱纹", "光滑"], 1.4, 1, 0),
    ],
    "Toosendan Fructus": [
        ("part_category", ["果实种子类"], 1.0, 1, 0),
        ("shape", ["颗粒/籽粒状", "不规则块状"], 1.3, 1, 0),
        ("surface_color", ["金黄色", "灰黄色", "灰棕色"], 1.4, 1, 0),
        ("surface_texture", ["光滑", "网状皱纹"], 1.2, 1, 0),
    ],
    "Trichosanthis Pericarpoium": [
        ("part_category", ["果实种子类", "皮类"], 1.2, 1, 0),
        ("shape", ["丝状", "不规则块状", "卷筒状"], 1.5, 1, 0),
        ("cut_type", ["丝", "块"], 1.5, 1, 0),
        ("surface_color", ["金黄色", "红棕色", "灰棕色"], 1.2, 1, 0),
        ("surface_texture", ["网状皱纹", "光滑"], 1.1, 1, 0),
    ],
}
