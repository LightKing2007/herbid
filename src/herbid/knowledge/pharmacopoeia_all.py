"""Comprehensive Chinese Pharmacopoeia (《中国药典》一部) L3 Knowledge Base Expansion.

Covers all remaining 258 CHM-315 herbs + 21 Zenodo-56 unique herbs (totaling ~400 herbs
when combined with Core-40, NB-TCM-20, and CHM-100), across all 10 official pharmacopoeia
medicinal part categories:
  根及根茎类 | 果实种子类 | 全草类 | 花类 | 叶类 | 皮类 | 茎木类 | 菌藻树脂及其他 | 动物类 | 矿物类

Risk levels follow 《医疗用毒性药品管理办法》(国务院令第23号) and 《中国药典》一部:
  - TOXIC: 大毒 / 医疗用毒性中药及其炮制品（强制人工复核硬阻断）
  - HIGH:  有毒 / 小毒或临床极高风险易混品种
  - NORMAL: 常规饮片

All trait keys and values strictly conform to `configs/traits_vocab.json`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

# Compact spec per herb:
# name_zh: (part_category, risk_level, processing_method, traits_dict)
# traits_dict keys: shape, cut_type, surface_color, surface_texture, special_structures,
#                   cross_section_color, cross_section_pattern (all optional except shape & surface_color)
PHARMACOPOEIA_EXTENDED_HERBS: Dict[str, Tuple[str, str, str, Dict[str, Any]]] = {
    # ==================== 1. 根及根茎类 ====================
    "人参": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["圆形切片", "斜切片", "细长条状"], "cut_type": ["薄片", "厚片", "原药材/整品"],
        "surface_color": ["黄白色", "灰黄色", "乳白色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "special_structures": ["芦头", "节环"], "cross_section_color": ["黄白色", "白色"],
        "cross_section_pattern": ["菊花心", "油室/油点"],
    }),
    "人参切片": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["黄白色", "白色"], "cross_section_pattern": ["菊花心", "油室/油点"],
    }),
    "西洋参": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰黄色", "黄白色"], "surface_texture": ["横向皮孔", "纵向细纹"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["油室/油点", "菊花心"],
    }),
    "太子参": ("根及根茎类", "NORMAL", "生品/整品", {
        "shape": ["细长条状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["黄白色", "白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "明党参": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["圆形切片", "斜切片", "细长条状"], "cut_type": ["厚片", "段"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "北沙参": ("根及根茎类", "NORMAL", "段/切制", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["纵向细纹", "光滑"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["金井玉栏", "木质放射纹"],
    }),
    "北沙参块": ("根及根茎类", "NORMAL", "段/块", {
        "shape": ["段状", "不规则块状"], "cut_type": ["段", "块"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["纵向细纹", "光滑"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["金井玉栏"],
    }),
    "黄芪": ("根及根茎类", "NORMAL", "生品/斜片", {
        "shape": ["斜切片", "圆形切片"], "cut_type": ["厚片", "斜片", "薄片"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["菊花心", "金井玉栏"],
    }),
    "炙黄芪": ("根及根茎类", "NORMAL", "蜜炙", {
        "shape": ["斜切片", "圆形切片"], "cut_type": ["厚片", "斜片"],
        "surface_color": ["金黄色", "灰黄色", "红棕色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["浅黄色", "棕黄色"], "cross_section_pattern": ["菊花心", "金井玉栏"],
    }),
    "甘草": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片", "斜片"],
        "surface_color": ["红棕色", "灰棕色", "灰黄色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["菊花心", "木质放射纹"],
    }),
    "炙甘草": ("根及根茎类", "NORMAL", "蜜炙", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "斜片"],
        "surface_color": ["红棕色", "暗褐色", "金黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["棕黄色", "浅黄色"], "cross_section_pattern": ["菊花心"],
    }),
    "当归": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["薄片", "厚片", "斜片"],
        "surface_color": ["灰棕色", "黄白色", "灰黄色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["油室/油点", "木质放射纹"],
    }),
    "当归尾": ("根及根茎类", "NORMAL", "切段/片", {
        "shape": ["细长条状", "段状", "斜切片"], "cut_type": ["段", "斜片"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "special_structures": ["大量细长根须"],
    }),
    "川芎": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["不规则块状", "斜切片", "圆形切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "灰黄色", "黄白色"], "surface_texture": ["粗糙裂纹", "疣状突起"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["油室/油点"],
    }),
    "酒川芎": ("根及根茎类", "NORMAL", "酒炙", {
        "shape": ["不规则块状", "斜切片", "圆形切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "暗褐色", "金黄色"], "surface_texture": ["粗糙裂纹", "疣状突起"],
        "cross_section_color": ["棕黄色", "浅黄色"], "cross_section_pattern": ["油室/油点"],
    }),
    "白芍": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["黄白色", "白色"], "cross_section_pattern": ["木质放射纹", "角质半透明"],
    }),
    "酒白芍": ("根及根茎类", "NORMAL", "酒炙", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰黄色", "黄白色", "金黄色"], "surface_texture": ["光滑"],
        "cross_section_color": ["浅黄色", "黄白色"], "cross_section_pattern": ["木质放射纹", "角质半透明"],
    }),
    "赤芍": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["暗褐色", "红棕色", "灰棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["灰白色", "黄白色", "棕黄色"], "cross_section_pattern": ["木质放射纹", "粉性均质"],
    }),
    "丹参": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["圆形切片", "斜切片", "段状"], "cut_type": ["厚片", "斜片", "段"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["红棕色", "黄白色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "酒丹参": ("根及根茎类", "NORMAL", "酒炙", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "斜片"],
        "surface_color": ["红棕色", "暗褐色", "紫黑色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["红棕色", "暗褐色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "三七": ("根及根茎类", "NORMAL", "生品/整品或片", {
        "shape": ["不规则块状", "圆形切片"], "cut_type": ["原药材/整品", "厚片", "薄片"],
        "surface_color": ["灰棕色", "灰黄色", "灰绿色"], "surface_texture": ["光滑", "疣状突起", "纵向细纹"],
        "cross_section_color": ["灰白色", "黄白色"], "cross_section_pattern": ["角质半透明", "木质放射纹"],
    }),
    "大黄": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["不规则块状", "圆形切片", "斜切片"], "cut_type": ["厚片", "块"],
        "surface_color": ["金黄色", "灰黄色", "红棕色"], "surface_texture": ["网状皱纹", "光滑"],
        "cross_section_color": ["棕黄色", "金黄色"], "cross_section_pattern": ["星点"],
    }),
    "酒大黄": ("根及根茎类", "NORMAL", "酒炙", {
        "shape": ["不规则块状", "圆形切片", "斜切片"], "cut_type": ["厚片", "块"],
        "surface_color": ["红棕色", "暗褐色", "金黄色"], "surface_texture": ["粗糙裂纹", "网状皱纹"],
        "cross_section_color": ["棕黄色", "红棕色"], "cross_section_pattern": ["星点"],
    }),
    "何首乌": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["不规则块状", "斜切片", "圆形切片"], "cut_type": ["厚片", "块"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
        "cross_section_color": ["棕黄色", "黄白色"], "cross_section_pattern": ["云锦纹"],
    }),
    "制何首乌": ("根及根茎类", "NORMAL", "黑豆汁制", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["厚片", "块"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹", "光滑"],
        "cross_section_color": ["暗褐色", "棕黄色"], "cross_section_pattern": ["云锦纹", "角质半透明"],
    }),
    "生地黄": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["不规则块状", "圆形切片", "斜切片"], "cut_type": ["厚片", "块"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
        "cross_section_color": ["暗褐色"], "cross_section_pattern": ["角质半透明"],
    }),
    "玄参": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片", "斜片"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["暗褐色"], "cross_section_pattern": ["角质半透明"],
    }),
    "白术": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["不规则块状", "斜切片", "圆形切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["网状皱纹", "疣状突起"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["油室/油点", "木质放射纹"],
    }),
    "麸炒白术": ("根及根茎类", "NORMAL", "麸炒", {
        "shape": ["不规则块状", "斜切片", "圆形切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "金黄色", "灰棕色"], "surface_texture": ["网状皱纹", "光滑"],
        "cross_section_color": ["浅黄色", "棕黄色"], "cross_section_pattern": ["油室/油点"],
    }),
    "苍术": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "暗褐色", "黄白色"], "surface_texture": ["粗糙裂纹", "疣状突起"],
        "special_structures": ["粉霜", "油点/油室"], "cross_section_color": ["黄白色", "灰白色"],
        "cross_section_pattern": ["朱砂点", "油室/油点"],
    }),
    "麸炒苍术": ("根及根茎类", "NORMAL", "麸炒", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "金黄色", "灰黄色"], "surface_texture": ["粗糙裂纹"],
        "special_structures": ["油点/油室"], "cross_section_color": ["浅黄色", "棕黄色"],
        "cross_section_pattern": ["朱砂点", "油室/油点"],
    }),
    "山药": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "天麻": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["斜切片", "圆形切片", "不规则块状"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["鳞片/节环", "光滑"],
        "special_structures": ["节环"], "cross_section_color": ["黄白色", "浅黄色"],
        "cross_section_pattern": ["角质半透明"],
    }),
    "天麻块": ("根及根茎类", "NORMAL", "块/厚片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["块", "厚片"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["鳞片/节环", "光滑"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "桔梗": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片", "斜片"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["纵向细纹", "光滑"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["金井玉栏", "木质放射纹"],
    }),
    "半夏": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "姜半夏": ("根及根茎类", "TOXIC", "姜矾制", {
        "shape": ["圆形切片", "不规则块状", "颗粒/籽粒状"], "cut_type": ["薄片", "厚片", "原药材/整品"],
        "surface_color": ["灰棕色", "灰黄色", "暗褐色"], "surface_texture": ["光滑"],
        "cross_section_color": ["棕黄色", "灰白色"], "cross_section_pattern": ["角质半透明"],
    }),
    "制天南星": ("根及根茎类", "TOXIC", "姜矾制", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "灰黄色", "灰棕色"], "surface_texture": ["光滑"],
        "cross_section_color": ["浅黄色", "黄白色"], "cross_section_pattern": ["角质半透明"],
    }),
    "附子": ("根及根茎类", "TOXIC", "炮制品", {
        "shape": ["斜切片", "圆形切片", "不规则块状"], "cut_type": ["薄片", "厚片", "直片"],
        "surface_color": ["暗褐色", "灰棕色", "黄白色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["暗褐色", "棕黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "黑顺片": ("根及根茎类", "TOXIC", "盐胆水煮切片", {
        "shape": ["斜切片", "不规则块状"], "cut_type": ["直片", "薄片"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["光滑"],
        "cross_section_color": ["暗褐色", "棕黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "制川乌": ("根及根茎类", "TOXIC", "炮制品", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["暗褐色", "灰棕色", "紫黑色"], "surface_texture": ["粗糙裂纹", "光滑"],
        "cross_section_color": ["暗褐色", "灰白色"], "cross_section_pattern": ["角质半透明"],
    }),
    "制草乌": ("根及根茎类", "TOXIC", "炮制品", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "光滑"],
        "cross_section_color": ["暗褐色", "灰白色"], "cross_section_pattern": ["角质半透明"],
    }),
    "川贝母": ("根及根茎类", "NORMAL", "生品/整品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "浙贝母": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["斜切片", "不规则块状", "圆形切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "麦冬": ("根及根茎类", "NORMAL", "生品/整品", {
        "shape": ["细长条状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["纵向细纹", "光滑"],
        "cross_section_color": ["黄白色"], "cross_section_pattern": ["角质半透明"],
    }),
    "天冬": ("根及根茎类", "NORMAL", "切片/整品", {
        "shape": ["细长条状", "斜切片", "段状"], "cut_type": ["薄片", "段", "原药材/整品"],
        "surface_color": ["黄白色", "灰黄色", "金黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["浅黄色", "黄白色"], "cross_section_pattern": ["角质半透明"],
    }),
    "玉竹": ("根及根茎类", "NORMAL", "切片/段", {
        "shape": ["斜切片", "段状", "细长条状"], "cut_type": ["厚片", "段"],
        "surface_color": ["黄白色", "灰黄色", "金黄色"], "surface_texture": ["鳞片/节环", "光滑"],
        "special_structures": ["节环"], "cross_section_color": ["浅黄色", "黄白色"],
        "cross_section_pattern": ["角质半透明"],
    }),
    "干姜": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["不规则块状", "斜切片", "圆形切片"], "cut_type": ["厚片", "薄片", "块"],
        "surface_color": ["灰黄色", "黄白色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["黄白色", "灰白色"], "cross_section_pattern": ["粉性均质", "油室/油点"],
    }),
    "炮姜": ("根及根茎类", "NORMAL", "砂烫炮制", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["块", "厚片"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["棕黄色", "暗褐色"], "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "高良姜": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["鳞片/节环", "纵向细纹"],
        "special_structures": ["节环"], "cross_section_color": ["红棕色", "棕黄色"],
    }),
    "姜黄": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["金黄色", "红棕色", "灰黄色"], "surface_texture": ["鳞片/节环", "粗糙裂纹"],
        "cross_section_color": ["金黄色", "棕黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "片姜黄": ("根及根茎类", "NORMAL", "纵切片", {
        "shape": ["斜切片", "不规则块状"], "cut_type": ["直片", "厚片"],
        "surface_color": ["灰黄色", "金黄色", "黄白色"], "surface_texture": ["鳞片/节环", "纵向细纹"],
        "cross_section_color": ["浅黄色", "黄白色"],
    }),
    "郁金": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "灰黄色", "金黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["棕黄色", "灰白色", "金黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "牛膝": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "cross_section_color": ["浅黄色", "棕黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "川牛膝": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "cross_section_color": ["浅黄色", "灰白色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "木香": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
        "cross_section_color": ["棕黄色", "浅黄色"], "cross_section_pattern": ["油室/油点", "菊花心"],
    }),
    "独活": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
        "cross_section_color": ["灰白色", "浅黄色"], "cross_section_pattern": ["油室/油点"],
    }),
    "前胡": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["暗褐色", "灰棕色", "黄白色"], "surface_texture": ["鳞片/节环", "粗糙裂纹"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "秦艽": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "灰棕色", "红棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["棕黄色", "浅黄色"],
    }),
    "防己": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "黄白色"], "surface_texture": ["光滑", "横向皮孔"],
        "cross_section_color": ["灰白色", "黄白色"], "cross_section_pattern": ["车轮纹", "粉性均质"],
    }),
    "威灵仙": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["大量细长根须"], "cross_section_color": ["灰白色", "黄白色"],
    }),
    "徐长卿": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["大量细长根须"], "cross_section_color": ["白色", "黄白色"],
    }),
    "白前": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["鳞片/节环", "纵向细纹"],
        "special_structures": ["大量细长根须", "节环"], "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "白薇": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["大量细长根须"], "cross_section_color": ["黄白色"],
    }),
    "百部": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["斜切片", "圆形切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["黄白色", "灰黄色", "灰棕色"], "surface_texture": ["纵向细纹", "光滑"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "白及": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑", "鳞片/节环"],
        "cross_section_color": ["黄白色", "白色"], "cross_section_pattern": ["角质半透明"],
    }),
    "白茅根": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["纵向细纹", "鳞片/节环"],
        "special_structures": ["节环"], "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "石菖蒲": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "红棕色", "黄白色"], "surface_texture": ["鳞片/节环", "粗糙裂纹"],
        "special_structures": ["节环"], "cross_section_color": ["灰白色", "黄白色"],
    }),
    "远志": ("根及根茎类", "NORMAL", "生品/切段", {
        "shape": ["卷筒状", "段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["横向皮孔", "网状皱纹"],
        "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "制远志": ("根及根茎类", "NORMAL", "甘草水制", {
        "shape": ["卷筒状", "段状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["横向皮孔", "网状皱纹"],
        "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "巴戟天": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["段状", "不规则块状"], "cut_type": ["段"],
        "surface_color": ["灰黄色", "灰棕色", "紫黑色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
        "cross_section_color": ["灰白色", "棕黄色"],
    }),
    "盐巴戟天": ("根及根茎类", "NORMAL", "盐炙", {
        "shape": ["段状", "不规则块状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
    }),
    "续断": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "灰绿色", "灰黄色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["灰白色", "浅黄色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "虎杖": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "暗褐色", "金黄色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["棕黄色", "金黄色"], "cross_section_pattern": ["木质放射纹", "中空/髓部疏松"],
    }),
    "紫草": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["不规则块状", "斜切片", "圆形切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["紫黑色", "红棕色", "暗褐色"], "surface_texture": ["粗糙裂纹", "鳞片/节环"],
        "cross_section_color": ["红棕色", "暗褐色"],
    }),
    "茜草": ("根及根茎类", "NORMAL", "切段/片", {
        "shape": ["段状", "细长条状", "圆形切片"], "cut_type": ["段", "厚片"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["红棕色", "棕黄色"],
    }),
    "仙茅": ("根及根茎类", "HIGH", "切段", {
        "shape": ["段状", "圆形切片"], "cut_type": ["段", "厚片"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
        "cross_section_color": ["棕黄色", "灰白色"],
    }),
    "酒仙茅": ("根及根茎类", "HIGH", "酒炙", {
        "shape": ["段状", "圆形切片"], "cut_type": ["段", "厚片"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["暗褐色", "棕黄色"],
    }),
    "两面针": ("根及根茎类", "HIGH", "切片", {
        "shape": ["圆形切片", "斜切片", "段状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "灰黄色", "金黄色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["浅黄色", "黄白色"],
    }),
    "千年健": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["红棕色", "棕黄色"],
    }),
    "山慈菇": ("根及根茎类", "HIGH", "切片", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "黄白色", "灰黄色"], "surface_texture": ["光滑", "鳞片/节环"],
        "cross_section_color": ["黄白色", "灰白色"], "cross_section_pattern": ["角质半透明"],
    }),
    "天葵子": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
        "cross_section_color": ["黄白色", "灰白色"],
    }),
    "烫狗脊": ("根及根茎类", "NORMAL", "砂烫去毛", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["光滑", "绒毛/毛茸"],
        "cross_section_color": ["棕黄色", "红棕色"],
    }),
    "烫骨碎补": ("根及根茎类", "NORMAL", "砂烫去毛", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "绒毛/毛茸"],
        "cross_section_color": ["棕黄色", "红棕色"],
    }),
    "盐泽泻": ("根及根茎类", "NORMAL", "盐炙", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "黄白色", "金黄色"], "surface_texture": ["光滑", "粗糙裂纹"],
        "cross_section_color": ["浅黄色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "盐知母": ("根及根茎类", "NORMAL", "盐炙", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["金黄色", "灰黄色", "灰棕色"], "surface_texture": ["绒毛/毛茸", "光滑"],
        "cross_section_color": ["浅黄色", "棕黄色"],
    }),
    "酒黄芩": ("根及根茎类", "NORMAL", "酒炙", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "斜片"],
        "surface_color": ["金黄色", "暗褐色", "灰黄色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["金黄色", "棕黄色"],
    }),
    "醋柴胡": ("根及根茎类", "NORMAL", "醋炙", {
        "shape": ["段状", "斜切片", "细长条状"], "cut_type": ["段", "斜片"],
        "surface_color": ["暗褐色", "灰棕色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
    }),
    "醋三棱": ("根及根茎类", "NORMAL", "醋炙", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "灰棕色", "黄白色"], "surface_texture": ["光滑", "粗糙裂纹"],
        "cross_section_color": ["浅黄色", "黄白色"],
    }),
    "醋延胡索": ("根及根茎类", "NORMAL", "醋炙", {
        "shape": ["不规则块状", "颗粒/籽粒状", "圆形切片"], "cut_type": ["碎块/颗粒", "厚片", "原药材/整品"],
        "surface_color": ["金黄色", "灰黄色", "棕黄色" if False else "灰棕色"], "surface_texture": ["网状皱纹", "光滑"],
        "cross_section_color": ["金黄色", "棕黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "醋香附": ("根及根茎类", "NORMAL", "醋炙", {
        "shape": ["圆形切片", "不规则块状", "颗粒/籽粒状"], "cut_type": ["薄片", "碎块/颗粒", "厚片"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["鳞片/节环", "粗糙裂纹"],
        "cross_section_color": ["棕黄色", "灰白色"],
    }),
    "麸炒乌药": ("根及根茎类", "NORMAL", "麸炒", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["浅黄色", "黄白色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "酒苁蓉": ("根及根茎类", "NORMAL", "酒炖", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["鳞片/节环", "光滑"],
        "cross_section_color": ["暗褐色", "棕黄色"],
    }),
    "锁阳": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["红棕色", "棕黄色"],
    }),
    "穿山龙": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["黄白色", "灰黄色", "灰棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["黄白色", "浅黄色"],
    }),
    "绵萆薢": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "灰黄色", "灰棕色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["黄白色", "灰白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "薤白": ("根及根茎类", "NORMAL", "生品/整品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "薏苡根": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["大量细长根须"],
    }),
    "麻黄根": ("根及根茎类", "NORMAL", "切段/片", {
        "shape": ["段状", "圆形切片", "斜切片"], "cut_type": ["段", "厚片"],
        "surface_color": ["红棕色", "灰棕色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "蜜紫菀": ("根及根茎类", "NORMAL", "蜜炙", {
        "shape": ["细长条状", "段状", "不规则块状"], "cut_type": ["段"],
        "surface_color": ["紫黑色", "红棕色", "暗褐色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["大量细长根须"],
    }),
    "毛冬青": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "灰黄色", "黄白色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["黄白色", "灰白色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "雷公藤": ("根及根茎类", "TOXIC", "切片/段", {
        "shape": ["圆形切片", "斜切片", "段状"], "cut_type": ["厚片", "段"],
        "surface_color": ["灰棕色", "红棕色", "灰黄色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["棕黄色", "黄白色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "离根香": ("根及根茎类", "NORMAL", "切段/片", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["纵向细纹"],
    }),

    # ==================== 2. 果实种子类 ====================
    "乌梅": ("果实种子类", "NORMAL", "熏制整品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
    }),
    "五味子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色", "红棕色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "醋五味子": ("果实种子类", "NORMAL", "醋蒸", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "八角茴香": ("果实种子类", "NORMAL", "生品", {
        "shape": ["不规则块状", "花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["光滑", "粗糙裂纹"],
        "special_structures": ["果柄"],
    }),
    "小茴香": ("果实种子类", "NORMAL", "生品", {
        "shape": ["细长条状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄绿色", "灰绿色", "灰黄色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线", "果柄"],
    }),
    "山楂": ("果实种子类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["红棕色", "黄白色", "灰黄色"], "surface_texture": ["光滑", "网状皱纹"],
    }),
    "焦山楂": ("果实种子类", "NORMAL", "炒焦", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["暗褐色", "紫黑色", "红棕色"], "surface_texture": ["粗糙裂纹"],
    }),
    "焦栀子": ("果实种子类", "NORMAL", "炒焦", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒", "原药材/整品"],
        "surface_color": ["暗褐色", "紫黑色", "红棕色"], "surface_texture": ["粗糙裂纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "木瓜": ("果实种子类", "NORMAL", "切片", {
        "shape": ["斜切片", "不规则块状", "圆形切片"], "cut_type": ["厚片", "斜片", "块"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
    }),
    "山萸肉": ("果实种子类", "NORMAL", "去核净制", {
        "shape": ["片叶状", "不规则块状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "红棕色", "暗褐色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "大枣": ("果实种子类", "NORMAL", "生品/切片", {
        "shape": ["颗粒/籽粒状", "圆形切片"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["红棕色", "暗褐色", "紫黑色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "罗汉果": ("果实种子类", "NORMAL", "烘烤整品/碎块", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "块"],
        "surface_color": ["暗褐色", "灰棕色", "黄绿色"], "surface_texture": ["光滑", "绒毛/毛茸"],
    }),
    "佛手": ("果实种子类", "NORMAL", "切片", {
        "shape": ["不规则块状", "斜切片", "片叶状"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "灰黄色", "黄绿色"], "surface_texture": ["网状皱纹", "光滑"],
        "special_structures": ["油点/油室"],
    }),
    "香橼": ("果实种子类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "灰黄色", "黄绿色"], "surface_texture": ["网状皱纹", "光滑"],
        "special_structures": ["油点/油室"],
    }),
    "陈皮": ("果实种子类", "NORMAL", "切丝/片", {
        "shape": ["丝状", "片叶状", "不规则块状"], "cut_type": ["丝", "块"],
        "surface_color": ["红棕色", "金黄色", "灰棕色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["油点/油室"],
    }),
    "制陈皮": ("果实种子类", "NORMAL", "炮制切丝", {
        "shape": ["丝状", "不规则块状"], "cut_type": ["丝"],
        "surface_color": ["红棕色", "暗褐色", "金黄色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["油点/油室"],
    }),
    "化橘红": ("果实种子类", "NORMAL", "切片", {
        "shape": ["片叶状", "不规则块状", "斜切片"], "cut_type": ["薄片", "块"],
        "surface_color": ["灰绿色", "黄绿色", "灰黄色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["绒毛/毛茸", "油点/油室"],
    }),
    "醋青皮": ("果实种子类", "NORMAL", "醋炙", {
        "shape": ["斜切片", "丝状", "不规则块状"], "cut_type": ["薄片", "丝", "块"],
        "surface_color": ["灰绿色", "暗褐色", "紫黑色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["油点/油室"],
    }),
    "枳实": ("果实种子类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰绿色", "暗褐色", "黄白色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["油点/油室"],
    }),
    "麸炒枳实": ("果实种子类", "NORMAL", "麸炒", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "灰黄色", "暗褐色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["油点/油室"],
    }),
    "麸炒枳壳": ("果实种子类", "NORMAL", "麸炒", {
        "shape": ["斜切片", "丝状", "不规则块状"], "cut_type": ["薄片", "丝"],
        "surface_color": ["灰黄色", "黄白色", "灰绿色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["油点/油室"],
    }),
    "砂仁": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "红棕色"], "surface_texture": ["疣状突起", "粗糙裂纹"],
        "special_structures": ["硬刺", "果柄"],
    }),
    "豆蔻": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰黄色", "乳白色"], "surface_texture": ["纵向细纹", "光滑"],
        "special_structures": ["纵沟/棱线"],
    }),
    "白蔻": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰黄色", "乳白色"], "surface_texture": ["纵向细纹", "光滑"],
        "special_structures": ["纵沟/棱线"],
    }),
    "槟榔": ("果实种子类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片"],
        "surface_color": ["红棕色", "黄白色", "灰棕色"], "surface_texture": ["网状皱纹", "光滑"],
        "cross_section_color": ["红棕色", "黄白色"], "cross_section_pattern": ["云锦纹"],
    }),
    "瓜蒌": ("果实种子类", "NORMAL", "切丝/块", {
        "shape": ["丝状", "不规则块状"], "cut_type": ["丝", "块"],
        "surface_color": ["金黄色", "红棕色", "灰棕色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "瓜蒌皮": ("果实种子类", "NORMAL", "切丝/块", {
        "shape": ["丝状", "不规则块状", "卷筒状"], "cut_type": ["丝", "块"],
        "surface_color": ["金黄色", "红棕色", "灰棕色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "地肤子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "黄绿色", "灰黄色"], "surface_texture": ["绒毛/毛茸", "光滑"],
    }),
    "补骨脂": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "盐补骨脂": ("果实种子类", "NORMAL", "盐炙", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "金樱子": ("果实种子类", "NORMAL", "去毛核", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "块"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["光滑", "疣状突起"],
        "special_structures": ["花萼/花托", "硬刺"],
    }),
    "覆盆子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "黄绿色", "灰黄色"], "surface_texture": ["绒毛/毛茸", "疣状突起"],
    }),
    "酸枣仁": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "紫黑色", "灰棕色"], "surface_texture": ["光滑"],
        "special_structures": ["种脐"],
    }),
    "炒酸枣仁": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "暗褐色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "柏子仁": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰黄色", "金黄色"], "surface_texture": ["光滑"],
    }),
    "燀桃仁": ("果实种子类", "NORMAL", "燀去皮", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "special_structures": ["种脐"],
    }),
    "燀苦杏仁": ("果实种子类", "HIGH", "燀去皮", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "special_structures": ["种脐"],
    }),
    "巴豆": ("果实种子类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "灰棕色", "暗褐色"], "surface_texture": ["光滑", "纵向细纹"],
        "special_structures": ["纵沟/棱线", "种脐"],
    }),
    "制吴茱萸": ("果实种子类", "HIGH", "甘草水制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "灰绿色", "灰棕色"], "surface_texture": ["疣状突起", "粗糙裂纹"],
        "special_structures": ["果柄", "油点/油室"],
    }),
    "冬瓜子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状", "片叶状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "急性子": ("果实种子类", "HIGH", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "红棕色"], "surface_texture": ["粗糙裂纹", "疣状突起"],
    }),
    "桑椹": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色", "红棕色"], "surface_texture": ["疣状突起", "网状皱纹"],
    }),
    "花椒": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "暗褐色", "紫黑色"], "surface_texture": ["疣状突起"],
        "special_structures": ["油点/油室"],
    }),
    "莲子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "灰棕色", "黄白色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "白莲子": ("果实种子类", "NORMAL", "去皮净制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
    }),
    "薏苡仁": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "special_structures": ["纵沟/棱线"],
    }),
    "赤小豆": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["光滑"],
        "special_structures": ["种脐"],
    }),
    "菟丝子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "灰黄色", "暗褐色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "盐菟丝子": ("果实种子类", "NORMAL", "盐炙", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "盐沙苑子": ("果实种子类", "NORMAL", "盐炙", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "灰绿色"], "surface_texture": ["光滑"],
    }),
    "盐车前子": ("果实种子类", "NORMAL", "盐炙", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["光滑"],
    }),
    "酒女贞子": ("果实种子类", "NORMAL", "酒炖", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "蛇床子": ("果实种子类", "HIGH", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "路路通": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["疣状突起", "粗糙裂纹"],
        "special_structures": ["硬刺"],
    }),
    "炒川楝子": ("果实种子类", "HIGH", "清炒", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒", "原药材/整品"],
        "surface_color": ["金黄色", "红棕色", "暗褐色"], "surface_texture": ["光滑", "网状皱纹"],
    }),
    "炒火麻仁": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "灰棕色", "灰黄色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "炒牛蒡子": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "炒王不留行": ("果实种子类", "NORMAL", "清炒爆花", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "乳白色", "黄白色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "炒白扁豆": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑"],
        "special_structures": ["种脐"],
    }),
    "炒紫苏子": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["网状皱纹"],
    }),
    "炒苍耳子": ("果实种子类", "HIGH", "清炒去刺", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["疣状突起", "粗糙裂纹"],
        "special_structures": ["硬刺"],
    }),
    "炒蒺藜": ("果实种子类", "HIGH", "清炒去刺", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "黄绿色", "灰棕色"], "surface_texture": ["疣状突起", "粗糙裂纹"],
        "special_structures": ["硬刺"],
    }),
    "炒谷芽": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["金黄色", "灰黄色", "灰棕色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "炒麦芽": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "金黄色", "灰棕色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "焦麦芽": ("果实种子类", "NORMAL", "炒焦", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "红棕色", "紫黑色"], "surface_texture": ["纵向细纹"],
    }),

    # ==================== 3. 全草类 ====================
    "广藿香": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰棕色", "暗褐色"], "surface_texture": ["绒毛/毛茸", "网状皱纹"],
        "special_structures": ["节环", "纵沟/棱线"],
    }),
    "佩兰": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "黄绿色", "红棕色"], "surface_texture": ["光滑", "纵向细纹"],
        "special_structures": ["节环"],
    }),
    "益母草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "黄绿色"], "surface_texture": ["绒毛/毛茸", "纵向细纹"],
        "special_structures": ["纵沟/棱线", "节环"],
    }),
    "泽兰": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "黄绿色", "红棕色"], "surface_texture": ["纵向细纹", "光滑"],
        "special_structures": ["纵沟/棱线", "节环"],
    }),
    "青蒿": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["黄绿色", "灰绿色", "灰棕色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "金钱草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "红棕色", "灰棕色"], "surface_texture": ["光滑", "网状皱纹"],
    }),
    "半枝莲": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "紫黑色", "暗褐色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "半边莲": ("全草类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "黄绿色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "白花蛇舌草": ("全草类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰棕色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "special_structures": ["大量细长根须"],
    }),
    "石斛": ("全草类", "NORMAL", "切段/枫斗", {
        "shape": ["段状", "卷筒状", "细长条状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["金黄色", "黄绿色", "灰黄色"], "surface_texture": ["纵向细纹", "鳞片/节环"],
        "special_structures": ["节环", "纵沟/棱线"],
    }),
    "仙鹤草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "红棕色", "暗褐色"], "surface_texture": ["绒毛/毛茸", "网状皱纹"],
        "special_structures": ["绒毛/毛茸"],
    }),
    "伸筋草": ("全草类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["黄绿色", "灰黄色", "灰绿色"], "surface_texture": ["鳞片/节环", "绒毛/毛茸"],
    }),
    "凤仙透骨草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰黄色", "黄绿色", "红棕色"], "surface_texture": ["纵向细纹", "光滑"],
        "special_structures": ["节环"],
    }),
    "北刘寄奴": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "灰绿色", "暗褐色"], "surface_texture": ["纵向细纹", "绒毛/毛茸"],
    }),
    "垂盆草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状", "片叶状"], "cut_type": ["段"],
        "surface_color": ["灰黄色", "灰绿色", "灰棕色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "墨旱莲": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["紫黑色", "暗褐色", "灰绿色"], "surface_texture": ["绒毛/毛茸", "纵向细纹"],
        "special_structures": ["花萼/花托"],
    }),
    "瞿麦": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["黄绿色", "灰黄色", "灰绿色"], "surface_texture": ["光滑", "鳞片/节环"],
        "special_structures": ["节环", "花萼/花托"],
    }),
    "积雪草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰黄色", "灰棕色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "绞股蓝": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "黄绿色", "暗褐色"], "surface_texture": ["网状皱纹", "纵向细纹"],
    }),
    "老鹳草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰棕色", "红棕色"], "surface_texture": ["绒毛/毛茸", "纵向细纹"],
        "special_structures": ["节环"],
    }),
    "肿节风": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰棕色", "暗褐色"], "surface_texture": ["光滑", "鳞片/节环"],
        "special_structures": ["节环"],
    }),
    "菊苣": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰黄色", "灰棕色"], "surface_texture": ["纵向细纹", "绒毛/毛茸"],
    }),
    "萹蓄": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰棕色", "黄绿色"], "surface_texture": ["纵向细纹", "鳞片/节环"],
        "special_structures": ["节环"],
    }),
    "豨莶草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰棕色", "黄绿色"], "surface_texture": ["绒毛/毛茸", "网状皱纹"],
    }),
    "败酱草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["黄绿色", "灰绿色", "灰棕色"], "surface_texture": ["纵向细纹"],
    }),
    "马鞭草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰棕色", "黄绿色"], "surface_texture": ["纵向细纹", "绒毛/毛茸"],
        "special_structures": ["纵沟/棱线"],
    }),
    "鸡骨草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "灰绿色", "灰黄色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["大量细长根须"],
    }),
    "鹿衔草": ("全草类", "NORMAL", "切段", {
        "shape": ["片叶状", "段状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["暗褐色", "紫黑色", "灰绿色"], "surface_texture": ["光滑", "网状皱纹"],
    }),
    "蜜麻黄": ("全草类", "HIGH", "蜜炙", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "黄绿色", "金黄色"], "surface_texture": ["纵向细纹", "鳞片/节环"],
        "special_structures": ["节环", "纵沟/棱线"],
    }),

    # ==================== 4. 花类 ====================
    "丁香": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状", "细长条状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["粗糙裂纹", "光滑"],
        "special_structures": ["花萼/花托"],
    }),
    "红花": ("花类", "NORMAL", "生品", {
        "shape": ["丝状", "花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "金黄色"], "surface_texture": ["光滑"],
    }),
    "玫瑰花": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "红棕色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["花萼/花托"],
    }),
    "旋覆花": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["金黄色", "灰黄色", "灰绿色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["绒毛/毛茸", "花萼/花托"],
    }),
    "蜜款冬花": ("花类", "NORMAL", "蜜炙", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "紫黑色", "暗褐色"], "surface_texture": ["绒毛/毛茸", "光滑"],
        "special_structures": ["花萼/花托"],
    }),
    "扁豆花": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状", "片叶状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["光滑", "网状皱纹"],
    }),
    "薰衣草": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "灰绿色", "灰棕色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["花萼/花托"],
    }),
    "谷精珠": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["花萼/花托"],
    }),
    "玉米须": ("花类", "NORMAL", "生品", {
        "shape": ["丝状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "红棕色", "金黄色"], "surface_texture": ["光滑"],
    }),

    # ==================== 5. 叶类 ====================
    "侧柏叶": ("叶类", "NORMAL", "生品", {
        "shape": ["片叶状", "细长条状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["黄绿色", "灰绿色", "红棕色"], "surface_texture": ["鳞片/节环"],
    }),
    "艾叶": ("叶类", "HIGH", "生品/切丝", {
        "shape": ["片叶状", "不规则块状"], "cut_type": ["原药材/整品", "丝"],
        "surface_color": ["灰绿色", "黄白色", "灰黄色"], "surface_texture": ["绒毛/毛茸", "网状皱纹"],
        "special_structures": ["绒毛/毛茸"],
    }),
    "枇杷叶": ("叶类", "NORMAL", "刷毛切丝", {
        "shape": ["丝状", "片叶状"], "cut_type": ["丝", "块"],
        "surface_color": ["灰棕色", "灰绿色", "红棕色"], "surface_texture": ["光滑", "绒毛/毛茸"],
        "special_structures": ["绒毛/毛茸"],
    }),
    "番泻叶": ("叶类", "NORMAL", "生品", {
        "shape": ["片叶状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄绿色", "灰绿色"], "surface_texture": ["光滑", "网状皱纹"],
    }),
    "石韦": ("叶类", "NORMAL", "切丝/片", {
        "shape": ["片叶状", "丝状"], "cut_type": ["丝", "原药材/整品"],
        "surface_color": ["红棕色", "灰绿色", "灰黄色"], "surface_texture": ["光滑", "绒毛/毛茸"],
    }),
    "炙淫羊藿": ("叶类", "NORMAL", "羊脂油炙", {
        "shape": ["丝状", "片叶状"], "cut_type": ["丝"],
        "surface_color": ["黄绿色", "灰绿色", "金黄色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["硬刺"],
    }),

    # ==================== 6. 皮类 ====================
    "肉桂": ("皮类", "NORMAL", "生品/块", {
        "shape": ["卷筒状", "不规则块状", "段状"], "cut_type": ["块", "厚片", "段"],
        "surface_color": ["红棕色", "灰棕色", "暗褐色"], "surface_texture": ["横向皮孔", "粗糙裂纹"],
        "cross_section_color": ["红棕色", "棕黄色"],
    }),
    "姜厚朴": ("皮类", "NORMAL", "姜炙", {
        "shape": ["卷筒状", "丝状", "不规则块状"], "cut_type": ["丝", "厚片", "块"],
        "surface_color": ["灰棕色", "暗褐色", "红棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
    }),
    "盐黄柏": ("皮类", "NORMAL", "盐炙", {
        "shape": ["丝状", "不规则块状"], "cut_type": ["丝", "块"],
        "surface_color": ["金黄色", "暗褐色", "灰黄色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
    }),
    "牡丹皮": ("皮类", "NORMAL", "切片/段", {
        "shape": ["卷筒状", "段状", "斜切片"], "cut_type": ["段", "厚片"],
        "surface_color": ["灰棕色", "红棕色", "黄白色"], "surface_texture": ["横向皮孔", "光滑"],
        "special_structures": ["粉霜"],
    }),
    "杜仲": ("皮类", "NORMAL", "生品/块丝", {
        "shape": ["不规则块状", "丝状"], "cut_type": ["块", "丝"],
        "surface_color": ["灰棕色", "暗褐色", "紫黑色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
    }),
    "盐杜仲": ("皮类", "NORMAL", "盐炙", {
        "shape": ["不规则块状", "丝状"], "cut_type": ["块", "丝"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹"],
    }),
    "地骨皮": ("皮类", "NORMAL", "切段", {
        "shape": ["卷筒状", "段状"], "cut_type": ["段"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["粗糙裂纹", "鳞片/节环"],
    }),
    "桑白皮": ("皮类", "NORMAL", "切丝", {
        "shape": ["丝状", "卷筒状"], "cut_type": ["丝"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["纵向细纹", "光滑"],
    }),
    "合欢皮": ("皮类", "NORMAL", "切丝/段", {
        "shape": ["卷筒状", "丝状", "不规则块状"], "cut_type": ["丝", "块"],
        "surface_color": ["灰棕色", "灰绿色", "灰黄色"], "surface_texture": ["横向皮孔", "粗糙裂纹"],
    }),
    "香加皮": ("皮类", "HIGH", "切段/片", {
        "shape": ["卷筒状", "段状"], "cut_type": ["段", "厚片"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["横向皮孔", "粗糙裂纹"],
    }),
    "海桐皮": ("皮类", "NORMAL", "切丝/块", {
        "shape": ["卷筒状", "不规则块状", "丝状"], "cut_type": ["块", "丝"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["疣状突起", "粗糙裂纹"],
        "special_structures": ["硬刺"],
    }),
    "石榴皮": ("皮类", "NORMAL", "切块", {
        "shape": ["不规则块状"], "cut_type": ["块"],
        "surface_color": ["红棕色", "暗褐色", "金黄色"], "surface_texture": ["粗糙裂纹", "网状皱纹"],
    }),
    "大腹皮": ("皮类", "NORMAL", "生品", {
        "shape": ["丝状", "不规则块状"], "cut_type": ["丝", "原药材/整品"],
        "surface_color": ["灰黄色", "灰棕色", "黄白色"], "surface_texture": ["纵向细纹", "绒毛/毛茸"],
    }),

    # ==================== 7. 茎木类 ====================
    "鸡血藤": ("茎木类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片", "斜片"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
        "cross_section_color": ["红棕色", "棕黄色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "川木通": ("茎木类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "灰黄色", "金黄色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["车轮纹", "木质放射纹"],
    }),
    "钩藤": ("茎木类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["红棕色", "灰棕色", "黄绿色"], "surface_texture": ["光滑", "纵向细纹"],
        "special_structures": ["硬刺", "节环"],
    }),
    "桑枝": ("茎木类", "NORMAL", "切片", {
        "shape": ["斜切片", "圆形切片"], "cut_type": ["厚片", "斜片", "薄片"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["横向皮孔", "纵向细纹"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "桑寄生": ("茎木类", "NORMAL", "切段", {
        "shape": ["段状", "斜切片"], "cut_type": ["段", "厚片"],
        "surface_color": ["红棕色", "灰棕色", "暗褐色"], "surface_texture": ["横向皮孔", "粗糙裂纹"],
        "cross_section_color": ["棕黄色", "黄白色"],
    }),
    "槲寄生": ("茎木类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["黄绿色", "金黄色", "灰黄色"], "surface_texture": ["纵向细纹", "光滑"],
        "special_structures": ["节环"],
    }),
    "沉香": ("茎木类", "NORMAL", "切块/片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
    }),
    "檀香": ("茎木类", "NORMAL", "刨片/块", {
        "shape": ["不规则块状", "丝状", "斜切片"], "cut_type": ["薄片", "块", "碎块/颗粒"],
        "surface_color": ["灰黄色", "黄白色", "金黄色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "降香": ("茎木类", "NORMAL", "切块/片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["块", "薄片", "碎块/颗粒"],
        "surface_color": ["红棕色", "紫黑色", "暗褐色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "苏木": ("茎木类", "NORMAL", "刨片/块", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["块", "薄片", "厚片"],
        "surface_color": ["红棕色", "金黄色", "暗褐色"], "surface_texture": ["纵向细纹", "光滑"],
    }),
    "油松节": ("茎木类", "NORMAL", "切片/块", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["块", "厚片"],
        "surface_color": ["红棕色", "金黄色", "灰棕色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "皂角刺": ("茎木类", "NORMAL", "切片", {
        "shape": ["斜切片", "细长条状"], "cut_type": ["厚片", "斜片", "原药材/整品"],
        "surface_color": ["红棕色", "暗褐色", "黄白色"], "surface_texture": ["光滑"],
        "special_structures": ["硬刺"],
    }),
    "通草": ("茎木类", "NORMAL", "切片/段", {
        "shape": ["圆形切片", "段状"], "cut_type": ["薄片", "段"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "竹茹": ("茎木类", "NORMAL", "生品", {
        "shape": ["丝状"], "cut_type": ["丝"],
        "surface_color": ["黄绿色", "黄白色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "首乌藤": ("茎木类", "NORMAL", "切段", {
        "shape": ["段状", "斜切片"], "cut_type": ["段", "厚片"],
        "surface_color": ["红棕色", "紫黑色", "灰棕色"], "surface_texture": ["纵向细纹", "横向皮孔"],
    }),
    "青风藤": ("茎木类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "灰绿色", "灰黄色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "cross_section_color": ["灰白色", "浅黄色"], "cross_section_pattern": ["车轮纹", "木质放射纹"],
    }),
    "海风藤": ("茎木类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["纵向细纹", "鳞片/节环"],
        "special_structures": ["节环"], "cross_section_pattern": ["木质放射纹"],
    }),
    "络石藤": ("茎木类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["红棕色", "灰棕色", "灰绿色"], "surface_texture": ["横向皮孔", "纵向细纹"],
    }),
    "石南藤": ("茎木类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "灰绿色", "红棕色"], "surface_texture": ["纵向细纹", "鳞片/节环"],
        "special_structures": ["节环"],
    }),
    "鸡矢藤": ("茎木类", "NORMAL", "切段", {
        "shape": ["段状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "灰绿色", "灰黄色"], "surface_texture": ["纵向细纹"],
    }),
    "鬼箭羽": ("茎木类", "NORMAL", "切段/片", {
        "shape": ["段状", "不规则块状", "斜切片"], "cut_type": ["段", "厚片"],
        "surface_color": ["灰棕色", "灰绿色", "灰黄色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),

    # ==================== 8. 菌藻树脂及其他 ====================
    "茯苓": ("菌藻树脂及其他", "NORMAL", "切块/片", {
        "shape": ["不规则块状", "圆形切片"], "cut_type": ["块", "厚片", "薄片"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "猪苓": ("菌藻树脂及其他", "NORMAL", "切片", {
        "shape": ["不规则块状", "圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["紫黑色", "暗褐色", "黄白色"], "surface_texture": ["网状皱纹", "光滑"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "灵芝": ("菌藻树脂及其他", "NORMAL", "切片", {
        "shape": ["不规则块状", "斜切片", "片叶状"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["红棕色", "暗褐色", "黄白色"], "surface_texture": ["光滑", "鳞片/节环"],
        "cross_section_color": ["黄白色", "棕黄色"],
    }),
    "虫草": ("菌藻树脂及其他", "NORMAL", "生品", {
        "shape": ["细长条状"], "cut_type": ["原药材/整品"],
        "surface_color": ["金黄色", "灰黄色", "暗褐色"], "surface_texture": ["鳞片/节环"],
        "special_structures": ["节环"],
    }),
    "海藻": ("菌藻树脂及其他", "NORMAL", "切段", {
        "shape": ["丝状", "不规则块状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
        "special_structures": ["粉霜"],
    }),
    "醋乳香": ("菌藻树脂及其他", "NORMAL", "醋炙", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒", "原药材/整品"],
        "surface_color": ["金黄色", "黄白色", "红棕色"], "surface_texture": ["光滑"],
    }),
    "醋没药": ("菌藻树脂及其他", "NORMAL", "醋炙", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒", "原药材/整品"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "桃胶": ("菌藻树脂及其他", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒", "原药材/整品"],
        "surface_color": ["金黄色", "红棕色", "暗褐色"], "surface_texture": ["光滑"],
    }),
    "天竺黄": ("菌藻树脂及其他", "NORMAL", "生品", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "炒六神曲": ("菌藻树脂及其他", "NORMAL", "清炒", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["粗糙裂纹"],
    }),
    "焦六神曲": ("菌藻树脂及其他", "NORMAL", "炒焦", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["暗褐色", "灰棕色", "紫黑色"], "surface_texture": ["粗糙裂纹"],
    }),
    "红曲": ("菌藻树脂及其他", "NORMAL", "发酵品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "紫黑色"], "surface_texture": ["粗糙裂纹", "光滑"],
    }),
    "丝瓜络": ("菌藻树脂及其他", "NORMAL", "切段", {
        "shape": ["段状", "不规则块状"], "cut_type": ["段", "块"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["网状皱纹"],
    }),

    # ==================== 9. 动物类 ====================
    "全蝎": ("动物类", "HIGH", "盐制整品", {
        "shape": ["细长条状", "不规则块状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "灰棕色", "灰绿色"], "surface_texture": ["鳞片/节环", "光滑"],
        "special_structures": ["节环"],
    }),
    "蜈蚣": ("动物类", "HIGH", "干燥整品", {
        "shape": ["细长条状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "红棕色", "紫黑色"], "surface_texture": ["鳞片/节环", "光滑"],
        "special_structures": ["节环"],
    }),
    "地龙": ("动物类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状", "不规则块状"], "cut_type": ["段"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["鳞片/节环", "网状皱纹"],
        "special_structures": ["节环"],
    }),
    "土鳖虫": ("动物类", "HIGH", "干燥整品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["鳞片/节环", "光滑"],
        "special_structures": ["节环"],
    }),
    "蝉蜕": ("动物类", "NORMAL", "生品", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "灰黄色", "暗褐色"], "surface_texture": ["光滑", "鳞片/节环"],
    }),
    "炒僵蚕": ("动物类", "NORMAL", "麸炒", {
        "shape": ["细长条状", "段状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["鳞片/节环"],
        "special_structures": ["粉霜", "节环"],
    }),
    "烫水蛭": ("动物类", "HIGH", "滑石粉烫", {
        "shape": ["不规则块状", "段状", "细长条状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["鳞片/节环", "粗糙裂纹"],
        "special_structures": ["节环"],
    }),
    "蕲蛇": ("动物类", "HIGH", "切段", {
        "shape": ["段状", "不规则块状"], "cut_type": ["段", "块"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["鳞片/节环"],
    }),
    "酒乌梢蛇": ("动物类", "NORMAL", "酒炙", {
        "shape": ["段状", "不规则块状"], "cut_type": ["段"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["鳞片/节环"],
    }),
    "海螵蛸": ("动物类", "NORMAL", "切块", {
        "shape": ["不规则块状"], "cut_type": ["块"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "桑螵蛸": ("动物类", "NORMAL", "蒸制", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["鳞片/节环", "粗糙裂纹"],
    }),
    "炒鸡内金": ("动物类", "NORMAL", "清炒", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["金黄色", "灰黄色", "红棕色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "醋鳖甲": ("动物类", "NORMAL", "砂烫醋淬", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["灰棕色", "暗褐色", "黄白色"], "surface_texture": ["光滑", "网状皱纹"],
    }),
    "醋龟甲": ("动物类", "NORMAL", "砂烫醋淬", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["灰黄色", "红棕色", "暗褐色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "牡蛎": ("动物类", "NORMAL", "生品/煅制碎块", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色", "灰黄色"], "surface_texture": ["鳞片/节环", "光滑"],
    }),
    "鹿角霜": ("动物类", "NORMAL", "去胶碎块", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色", "灰黄色"], "surface_texture": ["粗糙裂纹"],
    }),
    "蚕沙": ("动物类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色", "灰绿色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),

    # ==================== 10. 矿物类 ====================
    "磁石": ("矿物类", "NORMAL", "生品/煅淬碎块", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["碎块/颗粒", "块"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "光滑"],
    }),
    "煅自然铜": ("矿物类", "NORMAL", "煅醋淬", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["碎块/颗粒", "块"],
        "surface_color": ["暗褐色", "红棕色", "紫黑色"], "surface_texture": ["粗糙裂纹", "光滑"],
    }),
    "浮海石": ("矿物类", "NORMAL", "生品/碎块", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["黄白色", "灰黄色", "灰棕色"], "surface_texture": ["粗糙裂纹", "网状皱纹"],
    }),
}

# Classic hospital pharmacy confusable pairs across the expanded pharmacopoeia KB
PHARMACOPOEIA_CONFUSABLE_PAIRS: List[Tuple[str, str, List[str], str]] = [
    ("人参", "西洋参", ["surface_texture", "cross_section_pattern", "special_structures"], "NORMAL"),
    ("人参", "党参", ["special_structures", "cross_section_pattern"], "NORMAL"),
    ("黄芪", "甘草", ["surface_color", "cross_section_pattern"], "NORMAL"),
    ("炙黄芪", "炙甘草", ["surface_color", "cross_section_pattern"], "NORMAL"),
    ("白芍", "赤芍", ["surface_color", "cross_section_color", "cross_section_pattern"], "NORMAL"),
    ("白术", "苍术", ["cross_section_pattern", "special_structures"], "NORMAL"),
    ("麸炒白术", "麸炒苍术", ["cross_section_pattern", "special_structures"], "NORMAL"),
    ("川贝母", "浙贝母", ["shape", "cut_type"], "NORMAL"),
    ("浙贝母", "土贝母", ["surface_color", "shape"], "NORMAL"),
    ("细辛", "徐长卿", ["special_structures", "surface_color"], "HIGH"),
    ("细辛", "白前", ["special_structures", "cross_section_pattern"], "HIGH"),
    ("白前", "白薇", ["surface_color", "cross_section_pattern"], "NORMAL"),
    ("五加皮", "香加皮", ["surface_texture", "surface_color"], "HIGH"),
    ("大血藤", "鸡血藤", ["cross_section_pattern", "cross_section_color"], "NORMAL"),
    ("丹参", "紫草", ["surface_color", "cross_section_color"], "NORMAL"),
    ("牡丹皮", "地骨皮", ["surface_color", "surface_texture", "special_structures"], "NORMAL"),
    ("地骨皮", "桑白皮", ["surface_color", "shape"], "NORMAL"),
    ("肉桂", "厚朴", ["surface_color", "surface_texture"], "NORMAL"),
    ("陈皮", "醋青皮", ["surface_color", "cut_type"], "NORMAL"),
    ("陈皮", "化橘红", ["surface_texture", "special_structures"], "NORMAL"),
    ("麸炒枳实", "麸炒枳壳", ["shape", "cut_type"], "NORMAL"),
    ("广藿香", "佩兰", ["surface_texture", "surface_color"], "NORMAL"),
    ("益母草", "泽兰", ["surface_texture", "surface_color"], "NORMAL"),
    ("干姜", "炮姜", ["surface_color", "cross_section_color"], "NORMAL"),
    ("干姜", "高良姜", ["surface_color", "special_structures"], "NORMAL"),
    ("姜黄", "郁金", ["surface_color", "cross_section_pattern"], "NORMAL"),
    ("姜黄", "片姜黄", ["shape", "cut_type"], "NORMAL"),
    ("牛膝", "川牛膝", ["shape", "cut_type", "cross_section_pattern"], "NORMAL"),
    ("半夏", "姜半夏", ["surface_color", "cross_section_pattern"], "HIGH"),
    ("制川乌", "制草乌", ["surface_color", "cross_section_color"], "HIGH"),
    ("附子", "黑顺片", ["surface_color", "cut_type"], "HIGH"),
    ("茯苓", "猪苓", ["surface_color", "surface_texture"], "NORMAL"),
    ("桑寄生", "槲寄生", ["surface_color", "special_structures"], "NORMAL"),
    ("醋鳖甲", "醋龟甲", ["surface_color", "surface_texture"], "NORMAL"),
    ("燀桃仁", "燀苦杏仁", ["shape", "special_structures"], "HIGH"),
    ("炒谷芽", "炒麦芽", ["surface_color", "special_structures"], "NORMAL"),
    ("麦冬", "天冬", ["shape", "cut_type"], "NORMAL"),
    ("生地黄", "玄参", ["surface_texture", "shape"], "NORMAL"),
    ("独活", "羌活", ["surface_color", "surface_texture"], "NORMAL"),
    ("川木通", "青风藤", ["surface_color", "cross_section_pattern"], "NORMAL"),
    ("青风藤", "海风藤", ["special_structures", "cross_section_pattern"], "NORMAL"),
    ("醋乳香", "醋没药", ["surface_color"], "NORMAL"),
]


def expand_traits_to_rules(part_category: str, traits: Dict[str, Any]) -> List[Tuple[str, List[str], float, int, int]]:
    """Convert compact trait dict into KB `(trait_key, values, weight, is_visual, conflict_is_fatal)` tuples."""
    rules: List[Tuple[str, List[str], float, int, int]] = [
        ("part_category", [part_category], 1.1, 1, 0),
    ]
    weight_map = {
        "shape": 1.3,
        "cut_type": 1.1,
        "surface_color": 1.4,
        "surface_texture": 1.3,
        "special_structures": 1.5,
        "cross_section_color": 1.2,
        "cross_section_pattern": 1.6,
    }
    for key in (
        "shape",
        "cut_type",
        "surface_color",
        "surface_texture",
        "special_structures",
        "cross_section_color",
        "cross_section_pattern",
    ):
        vals = traits.get(key)
        if vals:
            rules.append((key, list(vals), weight_map[key], 1, 0))
    return rules
