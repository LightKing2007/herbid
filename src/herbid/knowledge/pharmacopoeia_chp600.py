"""Chinese Pharmacopoeia (《中国药典》一部) Full Clinical Expansion (~250+ additional herbs).

Combined with Core-40, CHM-100, NB-TCM-20, and Extended-279, this brings the HerbID L3
Knowledge Base to 600+ standardized single-herb decoction pieces across all 10 official
Chinese Pharmacopoeia medicinal part categories, plus 100% coverage of the 28 statutory
toxic Chinese medicinal herbs (《医疗用毒性药品管理办法》国务院令第23号).

All trait keys and values strictly conform to `configs/traits_vocab.json` (pure visual).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

# Format: name_zh: (part_category, risk_level, processing_method, traits_dict)
PHARMACOPOEIA_CHP600_ADDITIONS: Dict[str, Tuple[str, str, str, Dict[str, Any]]] = {
    # ==================== A. 法定 28 种医疗用毒性中药完整补齐 (TOXIC 硬阻断) ====================
    "生川乌": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["灰白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "生草乌": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["不规则块状", "细长条状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["灰白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "生附子": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["不规则块状", "圆形切片"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹", "疣状突起"],
        "cross_section_color": ["灰白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "白附片": ("根及根茎类", "TOXIC", "去皮煮切片", {
        "shape": ["斜切片", "圆形切片"], "cut_type": ["薄片", "直片"],
        "surface_color": ["黄白色", "乳白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "生白附子": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑", "鳞片/节环"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "制白附子": ("根及根茎类", "TOXIC", "姜矾制", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["光滑"],
        "cross_section_color": ["浅黄色", "灰白色"], "cross_section_pattern": ["角质半透明"],
    }),
    "生半夏": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "清半夏": ("根及根茎类", "TOXIC", "白矾制", {
        "shape": ["圆形切片", "斜切片", "颗粒/籽粒状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰白色" if False else "黄白色", "灰黄色"], "surface_texture": ["光滑"],
        "cross_section_color": ["灰白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "法半夏": ("根及根茎类", "HIGH", "甘草石灰制", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["灰黄色", "金黄色", "黄白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["浅黄色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "生天南星": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["不规则块状", "圆形切片"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["光滑", "疣状突起"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "胆南星": ("根及根茎类", "NORMAL", "胆汁发酵制", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "生马钱子": ("果实种子类", "TOXIC", "生品", {
        "shape": ["圆形切片", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "灰黄色", "灰棕色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["绒毛/毛茸"],
    }),
    "制马钱子": ("果实种子类", "TOXIC", "砂烫炮制", {
        "shape": ["圆形切片", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "灰棕色", "红棕色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "生巴豆": ("果实种子类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "灰棕色", "暗褐色"], "surface_texture": ["光滑"],
        "special_structures": ["纵沟/棱线", "种脐"],
    }),
    "巴豆霜": ("果实种子类", "TOXIC", "去油制霜", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["灰黄色", "黄白色"], "surface_texture": ["光滑"],
    }),
    "生甘遂": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["细长条状", "颗粒/籽粒状", "段状"], "cut_type": ["原药材/整品", "段"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "醋甘遂": ("根及根茎类", "TOXIC", "醋炙", {
        "shape": ["段状", "颗粒/籽粒状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["灰黄色", "金黄色", "灰棕色"], "surface_texture": ["光滑"],
    }),
    "生狼毒": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "暗褐色", "黄白色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["黄白色", "棕黄色"],
    }),
    "生藤黄": ("菌藻树脂及其他", "TOXIC", "生品", {
        "shape": ["不规则块状", "卷筒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["金黄色", "红棕色", "暗褐色"], "surface_texture": ["光滑"],
    }),
    "生千金子": ("果实种子类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["网状皱纹", "光滑"],
        "special_structures": ["种脐"],
    }),
    "千金子霜": ("果实种子类", "TOXIC", "去油制霜", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "生天仙子": ("果实种子类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["网状皱纹"],
    }),
    "闹羊花": ("花类", "TOXIC", "生品", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "金黄色", "灰棕色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["花萼/花托"],
    }),
    "洋金花": ("花类", "TOXIC", "生品", {
        "shape": ["花蕾/花朵状", "细长条状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["纵向细纹", "光滑"],
        "special_structures": ["花萼/花托"],
    }),
    "雪上一枝蒿": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["细长条状", "不规则块状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["灰白色", "黄白色"],
    }),
    "斑蝥": ("动物类", "TOXIC", "生品/米炒", {
        "shape": ["颗粒/籽粒状", "细长条状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "金黄色"], "surface_texture": ["光滑", "鳞片/节环"],
    }),
    "青娘虫": ("动物类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状", "细长条状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "黄绿色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "红娘虫": ("动物类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状", "细长条状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "蟾酥": ("动物类", "TOXIC", "干燥分泌物", {
        "shape": ["圆形切片", "不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["红棕色", "暗褐色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "雄黄": ("矿物类", "TOXIC", "水飞/生品", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["红棕色", "金黄色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "砒石": ("矿物类", "TOXIC", "生品", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "红棕色", "黄白色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "砒霜": ("矿物类", "TOXIC", "升华品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
    }),
    "水银": ("矿物类", "TOXIC", "液态金属", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["乳白色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "轻粉": ("矿物类", "TOXIC", "升华品", {
        "shape": ["片叶状", "颗粒/籽粒状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
    }),
    "红粉": ("矿物类", "TOXIC", "升华品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["红棕色", "金黄色"], "surface_texture": ["光滑"],
    }),
    "红升丹": ("矿物类", "TOXIC", "升炼品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["红棕色", "金黄色"], "surface_texture": ["光滑"],
    }),
    "白降丹": ("矿物类", "TOXIC", "降炼品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
    }),

    # ==================== B. 根及根茎类高频药典补齐 ====================
    "熟地黄": ("根及根茎类", "NORMAL", "酒炖蒸制", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["块", "厚片"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["光滑", "网状皱纹"],
        "cross_section_color": ["暗褐色"], "cross_section_pattern": ["角质半透明"],
    }),
    "红参": ("根及根茎类", "NORMAL", "蒸制切片", {
        "shape": ["圆形切片", "斜切片", "细长条状"], "cut_type": ["薄片", "厚片", "原药材/整品"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["红棕色", "棕黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "南沙参": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
        "cross_section_color": ["黄白色", "白色"], "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "黄精": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["厚片", "块"],
        "surface_color": ["灰黄色", "灰棕色", "暗褐色"], "surface_texture": ["鳞片/节环", "光滑"],
        "cross_section_color": ["浅黄色", "棕黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "酒黄精": ("根及根茎类", "NORMAL", "酒炖", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["厚片", "块"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["光滑", "网状皱纹"],
        "cross_section_color": ["暗褐色"], "cross_section_pattern": ["角质半透明"],
    }),
    "泽泻": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["光滑", "粗糙裂纹"],
        "cross_section_color": ["黄白色", "白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "狗脊": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["金黄色", "红棕色", "暗褐色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["绒毛/毛茸"], "cross_section_color": ["棕黄色", "浅黄色"],
    }),
    "骨碎补": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["绒毛/毛茸", "鳞片/节环"],
        "cross_section_color": ["红棕色", "棕黄色"],
    }),
    "三棱": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["光滑", "粗糙裂纹"],
        "cross_section_color": ["黄白色", "灰白色"],
    }),
    "莪术": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "灰绿色", "灰棕色"], "surface_texture": ["光滑", "鳞片/节环"],
        "cross_section_color": ["灰白色", "棕黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "醋莪术": ("根及根茎类", "NORMAL", "醋煮切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["暗褐色", "灰棕色", "灰绿色"], "surface_texture": ["光滑"],
        "cross_section_color": ["暗褐色", "棕黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "延胡索": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["灰黄色", "金黄色"], "surface_texture": ["网状皱纹"],
        "cross_section_color": ["金黄色"], "cross_section_pattern": ["角质半透明"],
    }),
    "香附": ("根及根茎类", "NORMAL", "生品/切片", {
        "shape": ["颗粒/籽粒状", "圆形切片"], "cut_type": ["原药材/整品", "薄片"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["鳞片/节环", "粗糙裂纹"],
        "cross_section_color": ["灰白色", "棕黄色"],
    }),
    "乌药": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["光滑", "纵向细纹"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "川木香": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["浅黄色", "棕黄色"], "cross_section_pattern": ["油室/油点", "菊花心"],
    }),
    "紫菀": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["红棕色", "紫黑色", "灰棕色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["大量细长根须"],
    }),
    "银柴胡": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "黄白色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["菊花心", "木质放射纹"],
    }),
    "胡黄连": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片", "段状"], "cut_type": ["薄片", "厚片", "段"],
        "surface_color": ["暗褐色", "灰棕色"], "surface_texture": ["鳞片/节环", "粗糙裂纹"],
        "special_structures": ["节环"], "cross_section_color": ["暗褐色", "灰白色"],
    }),
    "红景天": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹", "鳞片/节环"],
        "cross_section_color": ["红棕色", "棕黄色"],
    }),
    "刺五加": ("根及根茎类", "NORMAL", "切片/段", {
        "shape": ["圆形切片", "斜切片", "段状"], "cut_type": ["厚片", "段"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["黄白色", "灰白色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "肉苁蓉": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["鳞片/节环"],
        "cross_section_color": ["棕黄色", "暗褐色"],
    }),
    "平贝母": ("根及根茎类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "伊贝母": ("根及根茎类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "乳白色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "白蔹": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "黄白色", "灰棕色"], "surface_texture": ["粗糙裂纹", "光滑"],
        "cross_section_color": ["黄白色", "灰白色"], "cross_section_pattern": ["粉性均质", "木质放射纹"],
    }),
    "京大戟": ("根及根茎类", "HIGH", "醋炙/切片", {
        "shape": ["圆形切片", "斜切片", "段状"], "cut_type": ["厚片", "段"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["灰白色", "浅黄色"],
    }),
    "红大戟": ("根及根茎类", "HIGH", "切片", {
        "shape": ["斜切片", "段状"], "cut_type": ["厚片", "段"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["红棕色", "棕黄色"],
    }),
    "商陆": ("根及根茎类", "HIGH", "切片/醋炙", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["黄白色", "灰白色"], "cross_section_pattern": ["车轮纹"],
    }),
    "常山": ("根及根茎类", "HIGH", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰黄色", "黄白色"], "surface_texture": ["纵向细纹", "光滑"],
        "cross_section_color": ["浅黄色", "黄白色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "华山参": ("根及根茎类", "HIGH", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["纵向细纹", "横向皮孔"],
        "cross_section_color": ["黄白色", "浅黄色"],
    }),
    "两头尖": ("根及根茎类", "HIGH", "生品", {
        "shape": ["细长条状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["灰白色", "黄白色"],
    }),
    "甘松": ("根及根茎类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["暗褐色", "灰棕色"], "surface_texture": ["纵向细纹", "鳞片/节环"],
        "special_structures": ["大量细长根须"],
    }),
    "山奈": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "黄白色", "乳白色"], "surface_texture": ["光滑", "网状皱纹"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "草薢": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "灰黄色", "灰棕色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["黄白色", "灰白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "粉萆薢": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["不规则块状", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "麸炒山药": ("根及根茎类", "NORMAL", "麸炒", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["黄白色", "灰黄色", "金黄色"], "surface_texture": ["光滑"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["粉性均质"],
    }),
    "酒当归": ("根及根茎类", "NORMAL", "酒炙", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "金黄色", "暗褐色"], "surface_texture": ["纵向细纹"],
        "cross_section_color": ["棕黄色", "浅黄色"], "cross_section_pattern": ["油室/油点"],
    }),
    "大黄炭": ("根及根茎类", "NORMAL", "炒炭", {
        "shape": ["不规则块状", "圆形切片"], "cut_type": ["块", "厚片"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["暗褐色", "棕黄色"],
    }),
    "熟大黄": ("根及根茎类", "NORMAL", "酒炖", {
        "shape": ["不规则块状", "圆形切片"], "cut_type": ["块", "厚片"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["光滑", "粗糙裂纹"],
        "cross_section_color": ["暗褐色"],
    }),
    "姜黄连": ("根及根茎类", "NORMAL", "姜炙", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["金黄色", "灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["金黄色", "棕黄色"],
    }),
    "黄芩炭": ("根及根茎类", "NORMAL", "炒炭", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["暗褐色", "棕黄色"],
    }),
    "藕节": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "段状"], "cut_type": ["厚片", "段"],
        "surface_color": ["灰棕色", "暗褐色", "黄白色"], "surface_texture": ["鳞片/节环", "纵向细纹"],
        "special_structures": ["节环"], "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "藕节炭": ("根及根茎类", "NORMAL", "炒炭", {
        "shape": ["圆形切片", "段状"], "cut_type": ["厚片", "段"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "地榆": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["红棕色", "棕黄色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "地榆炭": ("根及根茎类", "NORMAL", "炒炭", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "续断炭": ("根及根茎类", "NORMAL", "炒炭", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "川乌": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["灰白色", "黄白色"],
    }),
    "草乌": ("根及根茎类", "TOXIC", "生品", {
        "shape": ["不规则块状", "细长条状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["暗褐色", "紫黑色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["灰白色", "黄白色"],
    }),
    "木香": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
        "cross_section_color": ["棕黄色", "浅黄色"], "cross_section_pattern": ["油室/油点", "菊花心"],
    }),
    "煨木香": ("根及根茎类", "NORMAL", "煨制", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["棕黄色", "暗褐色"], "cross_section_pattern": ["油室/油点"],
    }),

    # ==================== C. 果实种子类高频药典补齐 ====================
    "白扁豆": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
        "special_structures": ["种脐"],
    }),
    "芡实": ("果实种子类", "NORMAL", "生品/麸炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["红棕色", "乳白色", "黄白色"], "surface_texture": ["光滑"],
    }),
    "莲子心": ("果实种子类", "NORMAL", "生品", {
        "shape": ["细长条状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄绿色", "灰绿色", "金黄色"], "surface_texture": ["光滑"],
    }),
    "莱菔子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "灰棕色", "灰黄色"], "surface_texture": ["光滑", "网状皱纹"],
    }),
    "炒莱菔子": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["光滑"],
    }),
    "葶苈子": ("果实种子类", "NORMAL", "生品/清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "灰棕色", "金黄色"], "surface_texture": ["光滑"],
    }),
    "白芥子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "黄白色", "金黄色"], "surface_texture": ["光滑"],
    }),
    "炒白芥子": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["金黄色", "灰棕色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "紫苏子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "灰黄色", "暗褐色"], "surface_texture": ["网状皱纹"],
    }),
    "车前子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["光滑"],
    }),
    "沙苑子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "灰绿色", "暗褐色"], "surface_texture": ["光滑"],
    }),
    "女贞子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["网状皱纹", "光滑"],
        "special_structures": ["粉霜"],
    }),
    "黑芝麻": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["光滑"],
    }),
    "火麻仁": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "灰黄色", "灰棕色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "炒决明子": ("果实种子类", "NORMAL", "清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "灰棕色"], "surface_texture": ["光滑"],
    }),
    "牵牛子": ("果实种子类", "HIGH", "生品/清炒", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "黄白色", "灰黄色"], "surface_texture": ["光滑"],
        "special_structures": ["纵沟/棱线", "种脐"],
    }),
    "蓖麻子": ("果实种子类", "HIGH", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "灰白色" if False else "灰黄色"], "surface_texture": ["光滑"],
        "special_structures": ["种脐"],
    }),
    "木鳖子": ("果实种子类", "HIGH", "生品", {
        "shape": ["圆形切片", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "紫黑色"], "surface_texture": ["网状皱纹", "疣状突起"],
    }),
    "白果": ("果实种子类", "HIGH", "生品/炒制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["乳白色", "黄白色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "胖大海": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
    }),
    "使君子": ("果实种子类", "NORMAL", "生品/炒制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["光滑"],
        "special_structures": ["纵沟/棱线"],
    }),
    "焦槟榔": ("果实种子类", "NORMAL", "炒焦", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片"],
        "surface_color": ["暗褐色", "红棕色", "紫黑色"], "surface_texture": ["网状皱纹"],
    }),
    "草果": ("果实种子类", "NORMAL", "生品/煨制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "红棕色", "暗褐色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "肉豆蔻": ("果实种子类", "NORMAL", "生品/煨制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["网状皱纹", "纵向细纹"],
        "cross_section_pattern": ["云锦纹"],
    }),
    "益智仁": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "红棕色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "盐益智仁": ("果实种子类", "NORMAL", "盐炙", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹"],
    }),
    "荜茇": ("果实种子类", "NORMAL", "生品", {
        "shape": ["细长条状", "段状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["疣状突起", "鳞片/节环"],
    }),
    "胡椒": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色", "黄白色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "青皮": ("果实种子类", "NORMAL", "切片/丝", {
        "shape": ["斜切片", "丝状", "不规则块状"], "cut_type": ["薄片", "丝", "块"],
        "surface_color": ["灰绿色", "暗褐色", "紫黑色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["油点/油室"],
    }),
    "枳壳": ("果实种子类", "NORMAL", "切片", {
        "shape": ["斜切片", "丝状", "不规则块状"], "cut_type": ["薄片", "丝"],
        "surface_color": ["灰绿色", "黄白色", "灰黄色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["油点/油室"],
    }),
    "橘核": ("果实种子类", "NORMAL", "生品/盐炙", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["光滑"],
        "special_structures": ["纵沟/棱线"],
    }),
    "橘络": ("果实种子类", "NORMAL", "生品", {
        "shape": ["丝状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["网状皱纹"],
    }),
    "荔枝核": ("果实种子类", "NORMAL", "生品/盐炙", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["红棕色", "暗褐色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "楮实子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "金黄色", "灰棕色"], "surface_texture": ["光滑", "疣状突起"],
    }),
    "五倍子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["不规则块状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["灰棕色", "灰黄色", "灰绿色"], "surface_texture": ["绒毛/毛茸", "光滑"],
    }),
    "诃子": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["灰黄色", "灰棕色", "暗褐色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "乌梅炭": ("果实种子类", "NORMAL", "炒炭", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色"], "surface_texture": ["粗糙裂纹"],
    }),
    "山楂炭": ("果实种子类", "NORMAL", "炒炭", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "麦芽": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "黄白色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "谷芽": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "金黄色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "稻芽": ("果实种子类", "NORMAL", "生品/炒制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "金黄色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "冬瓜皮": ("果实种子类", "NORMAL", "切块/丝", {
        "shape": ["不规则块状", "片叶状", "丝状"], "cut_type": ["块", "丝"],
        "surface_color": ["黄白色", "灰绿色", "灰黄色"], "surface_texture": ["光滑"],
        "special_structures": ["粉霜"],
    }),
    "鹤虱": ("果实种子类", "HIGH", "生品", {
        "shape": ["细长条状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "南鹤虱": ("果实种子类", "HIGH", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["疣状突起"],
        "special_structures": ["硬刺", "纵沟/棱线"],
    }),
    "蒺藜": ("果实种子类", "HIGH", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "黄绿色", "灰棕色"], "surface_texture": ["疣状突起"],
        "special_structures": ["硬刺"],
    }),
    "沙棘": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["金黄色", "红棕色", "暗褐色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "龙眼肉": ("果实种子类", "NORMAL", "干燥果肉", {
        "shape": ["片叶状", "不规则块状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "红棕色", "紫黑色"], "surface_texture": ["网状皱纹", "光滑"],
    }),
    "柿蒂": ("果实种子类", "NORMAL", "生品", {
        "shape": ["片叶状", "花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["光滑", "绒毛/毛茸"],
        "special_structures": ["花萼/花托", "果柄"],
    }),
    "王不留行": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "红棕色"], "surface_texture": ["光滑"],
    }),
    "预知子": ("果实种子类", "NORMAL", "切片/整品", {
        "shape": ["圆形切片", "不规则块状"], "cut_type": ["厚片", "原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
    }),
    "瓜蒌子": ("果实种子类", "NORMAL", "生品/炒制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "红棕色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "核桃仁": ("果实种子类", "NORMAL", "生品", {
        "shape": ["不规则块状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["网状皱纹"],
    }),
    "榧子": ("果实种子类", "NORMAL", "生品/炒制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["纵向细纹", "光滑"],
    }),
    "胡芦巴": ("果实种子类", "NORMAL", "生品/盐炙", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "金黄色", "灰棕色"], "surface_texture": ["光滑"],
        "special_structures": ["纵沟/棱线"],
    }),
    "韭菜子": ("果实种子类", "NORMAL", "生品/盐炙", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色"], "surface_texture": ["网状皱纹"],
    }),
    "青果": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "黄绿色", "暗褐色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
    }),
    "马兜铃": ("果实种子类", "HIGH", "生品/蜜炙", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "黄绿色", "灰棕色"], "surface_texture": ["纵向细纹", "网状皱纹"],
        "special_structures": ["纵沟/棱线", "果柄"],
    }),
    "甜杏仁": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "红棕色", "灰棕色"], "surface_texture": ["纵向细纹", "光滑"],
        "special_structures": ["种脐"],
    }),

    # ==================== D. 全草类 / 花类 / 叶类 / 皮类 / 茎木类高频药典补齐 ====================
    "马齿苋": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状"], "cut_type": ["段"],
        "surface_color": ["暗褐色", "灰绿色", "红棕色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "地锦草": ("全草类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["红棕色", "灰绿色", "紫黑色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "小蓟": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰棕色"], "surface_texture": ["绒毛/毛茸", "纵向细纹"],
        "special_structures": ["硬刺", "绒毛/毛茸"],
    }),
    "小蓟炭": ("全草类", "NORMAL", "炒炭", {
        "shape": ["段状"], "cut_type": ["段"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "大蓟": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "暗褐色", "灰棕色"], "surface_texture": ["绒毛/毛茸", "纵向细纹"],
        "special_structures": ["硬刺", "绒毛/毛茸"],
    }),
    "大蓟炭": ("全草类", "NORMAL", "炒炭", {
        "shape": ["段状"], "cut_type": ["段"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "卷柏": ("全草类", "NORMAL", "生品/炒炭", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "灰棕色", "灰黄色"], "surface_texture": ["鳞片/节环"],
    }),
    "海金沙": ("菌藻树脂及其他", "NORMAL", "孢子粉", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["灰棕色", "金黄色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "灯心草": ("全草类", "NORMAL", "切段", {
        "shape": ["细长条状", "丝状", "段状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "广金钱草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "黄绿色", "灰黄色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["绒毛/毛茸"],
    }),
    "连钱草": ("全草类", "NORMAL", "切段", {
        "shape": ["段状", "片叶状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "红棕色", "灰棕色"], "surface_texture": ["网状皱纹", "绒毛/毛茸"],
    }),
    "锁阳": ("根及根茎类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["红棕色", "暗褐色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["红棕色", "棕黄色"],
    }),
    "西红花": ("花类", "NORMAL", "干燥柱头", {
        "shape": ["丝状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "凌霄花": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状", "片叶状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "金黄色", "灰棕色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["花萼/花托"],
    }),
    "月季花": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "紫黑色"], "surface_texture": ["光滑"],
        "special_structures": ["花萼/花托"],
    }),
    "厚朴花": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "合欢花": ("花类", "NORMAL", "生品", {
        "shape": ["丝状", "花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "灰棕色", "红棕色"], "surface_texture": ["光滑"],
    }),
    "葛花": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "紫黑色", "灰棕色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["花萼/花托"],
    }),
    "梅花": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰绿色", "红棕色"], "surface_texture": ["光滑"],
        "special_structures": ["花萼/花托"],
    }),
    "槐米": ("花类", "NORMAL", "生品/炒制", {
        "shape": ["花蕾/花朵状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄绿色", "灰黄色", "金黄色"], "surface_texture": ["光滑"],
        "special_structures": ["花萼/花托"],
    }),
    "槐花炭": ("花类", "NORMAL", "炒炭", {
        "shape": ["花蕾/花朵状", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "款冬花": ("花类", "NORMAL", "生品", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "红棕色", "灰黄色"], "surface_texture": ["绒毛/毛茸", "光滑"],
        "special_structures": ["花萼/花托"],
    }),
    "芫花": ("花类", "HIGH", "生品", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "灰绿色", "灰棕色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["绒毛/毛茸"],
    }),
    "醋芫花": ("花类", "HIGH", "醋炙", {
        "shape": ["花蕾/花朵状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "紫黑色"], "surface_texture": ["绒毛/毛茸"],
    }),
    "蒲黄": ("花类", "NORMAL", "花粉", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["金黄色"], "surface_texture": ["光滑"],
    }),
    "蒲黄炭": ("花类", "NORMAL", "炒炭", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["暗褐色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "松花粉": ("花类", "NORMAL", "花粉", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["灰黄色", "黄白色", "金黄色"], "surface_texture": ["光滑"],
    }),
    "银杏叶": ("叶类", "NORMAL", "生品/切丝", {
        "shape": ["片叶状", "丝状"], "cut_type": ["原药材/整品", "丝"],
        "surface_color": ["黄绿色", "灰绿色", "灰黄色"], "surface_texture": ["纵向细纹", "光滑"],
    }),
    "淫羊藿": ("叶类", "NORMAL", "切丝", {
        "shape": ["片叶状", "丝状"], "cut_type": ["丝", "原药材/整品"],
        "surface_color": ["黄绿色", "灰绿色"], "surface_texture": ["光滑", "网状皱纹"],
        "special_structures": ["硬刺"],
    }),
    "罗布麻叶": ("叶类", "NORMAL", "生品", {
        "shape": ["片叶状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "黄绿色", "灰黄色"], "surface_texture": ["光滑", "网状皱纹"],
    }),
    "紫珠叶": ("叶类", "NORMAL", "切段/片", {
        "shape": ["片叶状", "不规则块状"], "cut_type": ["块", "原药材/整品"],
        "surface_color": ["灰绿色", "暗褐色", "灰棕色"], "surface_texture": ["网状皱纹", "绒毛/毛茸"],
    }),
    "艾叶炭": ("叶类", "NORMAL", "炒炭", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["块", "丝"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["绒毛/毛茸"],
    }),
    "侧柏炭": ("叶类", "NORMAL", "炒炭", {
        "shape": ["片叶状", "细长条状"], "cut_type": ["段"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["鳞片/节环"],
    }),
    "荷叶炭": ("叶类", "NORMAL", "煅炭", {
        "shape": ["片叶状", "不规则块状"], "cut_type": ["块"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["网状皱纹"],
    }),
    "棕榈炭": ("叶类", "NORMAL", "煅炭", {
        "shape": ["丝状", "不规则块状"], "cut_type": ["块", "丝"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["纵向细纹"],
    }),
    "苦楝皮": ("皮类", "HIGH", "切丝/块", {
        "shape": ["卷筒状", "丝状", "不规则块状"], "cut_type": ["丝", "块"],
        "surface_color": ["灰棕色", "红棕色", "黄白色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
    }),
    "土荆皮": ("皮类", "HIGH", "切丝/块", {
        "shape": ["卷筒状", "不规则块状"], "cut_type": ["块", "丝"],
        "surface_color": ["灰棕色", "红棕色"], "surface_texture": ["粗糙裂纹"],
    }),
    "椿皮": ("皮类", "NORMAL", "切丝/块", {
        "shape": ["不规则块状", "丝状"], "cut_type": ["丝", "块"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
    }),
    "地枫皮": ("皮类", "HIGH", "切丝/块", {
        "shape": ["卷筒状", "不规则块状"], "cut_type": ["块", "丝"],
        "surface_color": ["红棕色", "灰棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
    }),
    "黄柏炭": ("皮类", "NORMAL", "炒炭", {
        "shape": ["丝状", "不规则块状"], "cut_type": ["丝", "块"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "杜仲炭": ("皮类", "NORMAL", "炒炭", {
        "shape": ["不规则块状", "丝状"], "cut_type": ["块", "丝"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "木通": ("茎木类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["灰棕色", "灰黄色", "黄白色"], "surface_texture": ["粗糙裂纹", "横向皮孔"],
        "cross_section_color": ["浅黄色", "棕黄色"], "cross_section_pattern": ["车轮纹", "木质放射纹"],
    }),
    "小通草": ("茎木类", "NORMAL", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
    }),
    "丁公藤": ("茎木类", "HIGH", "切片/段", {
        "shape": ["斜切片", "圆形切片", "段状"], "cut_type": ["厚片", "段"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["粗糙裂纹", "纵向细纹"],
        "cross_section_color": ["浅黄色", "黄白色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "天仙藤": ("茎木类", "HIGH", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰黄色", "灰棕色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["节环"],
    }),
    "姜竹茹": ("茎木类", "NORMAL", "姜炙", {
        "shape": ["丝状"], "cut_type": ["丝"],
        "surface_color": ["灰黄色", "金黄色", "黄绿色"], "surface_texture": ["光滑"],
    }),
    "寻骨风": ("茎木类", "HIGH", "切段", {
        "shape": ["细长条状", "段状"], "cut_type": ["段"],
        "surface_color": ["灰绿色", "灰黄色", "灰棕色"], "surface_texture": ["绒毛/毛茸"],
        "special_structures": ["绒毛/毛茸"],
    }),

    # ==================== E. 菌藻树脂及其他高频药典补齐 ====================
    "冬虫夏草": ("菌藻树脂及其他", "NORMAL", "生品", {
        "shape": ["细长条状"], "cut_type": ["原药材/整品"],
        "surface_color": ["金黄色", "灰黄色", "暗褐色"], "surface_texture": ["鳞片/节环"],
        "special_structures": ["节环"],
    }),
    "茯苓皮": ("菌藻树脂及其他", "NORMAL", "生品", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["块"],
        "surface_color": ["暗褐色", "紫黑色", "黄白色"], "surface_texture": ["粗糙裂纹", "网状皱纹"],
    }),
    "茯神": ("菌藻树脂及其他", "NORMAL", "切块", {
        "shape": ["不规则块状"], "cut_type": ["块"],
        "surface_color": ["乳白色", "黄白色", "红棕色"], "surface_texture": ["光滑"],
        "cross_section_color": ["白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "雷丸": ("菌藻树脂及其他", "NORMAL", "生品/切片", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
        "cross_section_color": ["灰白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "马勃": ("菌藻树脂及其他", "NORMAL", "生品/块", {
        "shape": ["不规则块状"], "cut_type": ["块"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["光滑", "绒毛/毛茸"],
    }),
    "昆布": ("菌藻树脂及其他", "NORMAL", "切丝/段", {
        "shape": ["丝状", "片叶状"], "cut_type": ["丝", "段"],
        "surface_color": ["紫黑色", "暗褐色", "灰绿色"], "surface_texture": ["网状皱纹", "光滑"],
        "special_structures": ["粉霜"],
    }),
    "乳香": ("菌藻树脂及其他", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒", "原药材/整品"],
        "surface_color": ["黄白色", "金黄色", "灰黄色"], "surface_texture": ["光滑"],
        "special_structures": ["粉霜"],
    }),
    "没药": ("菌藻树脂及其他", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒", "原药材/整品"],
        "surface_color": ["红棕色", "暗褐色", "灰棕色"], "surface_texture": ["粗糙裂纹", "光滑"],
    }),
    "血竭": ("菌藻树脂及其他", "NORMAL", "树脂块", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["红棕色", "紫黑色", "暗褐色"], "surface_texture": ["光滑"],
    }),
    "儿茶": ("菌藻树脂及其他", "NORMAL", "干燥煎膏", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["暗褐色", "紫黑色", "红棕色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "青黛": ("菌藻树脂及其他", "NORMAL", "加工粉块", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["紫黑色", "灰绿色"], "surface_texture": ["光滑"],
    }),
    "冰片": ("菌藻树脂及其他", "NORMAL", "结晶品", {
        "shape": ["片叶状", "颗粒/籽粒状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["乳白色"], "surface_texture": ["光滑"],
    }),
    "安息香": ("菌藻树脂及其他", "NORMAL", "树脂块", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["红棕色", "灰棕色", "乳白色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "芦荟": ("菌藻树脂及其他", "NORMAL", "浓缩干膏", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["光滑"],
    }),
    "干漆": ("菌藻树脂及其他", "HIGH", "煅炭", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["粗糙裂纹", "光滑"],
    }),
    "六神曲": ("菌藻树脂及其他", "NORMAL", "发酵块", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["粗糙裂纹"],
    }),
    "血余炭": ("菌藻树脂及其他", "NORMAL", "煅炭", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["紫黑色"], "surface_texture": ["粗糙裂纹", "光滑"],
    }),

    # ==================== F. 动物类高频药典补齐 ====================
    "阿胶": ("动物类", "NORMAL", "熬胶块/蛤粉炒", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["紫黑色", "暗褐色", "红棕色"], "surface_texture": ["光滑"],
    }),
    "鹿茸": ("动物类", "NORMAL", "切片", {
        "shape": ["圆形切片"], "cut_type": ["薄片"],
        "surface_color": ["灰棕色", "红棕色", "黄白色"], "surface_texture": ["绒毛/毛茸", "网状皱纹"],
        "cross_section_color": ["黄白色", "红棕色"], "cross_section_pattern": ["中空/髓部疏松"],
    }),
    "鹿角片": ("动物类", "NORMAL", "切片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["薄片", "厚片"],
        "surface_color": ["黄白色", "灰黄色", "灰棕色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "鹿角胶": ("动物类", "NORMAL", "熬胶块", {
        "shape": ["不规则块状"], "cut_type": ["块"],
        "surface_color": ["红棕色", "金黄色", "暗褐色"], "surface_texture": ["光滑"],
    }),
    "龟甲胶": ("动物类", "NORMAL", "熬胶块", {
        "shape": ["不规则块状"], "cut_type": ["块"],
        "surface_color": ["暗褐色", "红棕色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "水牛角": ("动物类", "NORMAL", "刨片/丝", {
        "shape": ["丝状", "片叶状"], "cut_type": ["薄片", "丝"],
        "surface_color": ["灰棕色", "暗褐色", "灰黄色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "人工牛黄": ("动物类", "NORMAL", "配制粉块", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["金黄色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "珍珠母": ("动物类", "NORMAL", "生品/煅碎", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色", "灰棕色"], "surface_texture": ["光滑", "鳞片/节环"],
    }),
    "石决明": ("动物类", "NORMAL", "生品/煅碎", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["灰棕色", "乳白色", "灰绿色"], "surface_texture": ["粗糙裂纹", "光滑"],
    }),
    "煅牡蛎": ("动物类", "NORMAL", "煅制", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色", "灰黄色"], "surface_texture": ["粗糙裂纹"],
    }),
    "瓦楞子": ("动物类", "NORMAL", "生品/煅制", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["乳白色", "灰黄色", "灰棕色"], "surface_texture": ["纵向细纹"],
        "special_structures": ["纵沟/棱线"],
    }),
    "海蛤壳": ("动物类", "NORMAL", "生品/煅制", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "蛤蚧": ("动物类", "NORMAL", "干燥整品", {
        "shape": ["不规则块状"], "cut_type": ["原药材/整品", "块"],
        "surface_color": ["灰棕色", "灰黄色", "暗褐色"], "surface_texture": ["鳞片/节环"],
    }),
    "海马": ("动物类", "NORMAL", "干燥整品", {
        "shape": ["细长条状", "卷筒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "黄白色", "灰棕色"], "surface_texture": ["鳞片/节环"],
        "special_structures": ["节环"],
    }),
    "僵蚕": ("动物类", "NORMAL", "生品", {
        "shape": ["细长条状", "段状"], "cut_type": ["原药材/整品"],
        "surface_color": ["黄白色", "灰黄色", "乳白色"], "surface_texture": ["鳞片/节环"],
        "special_structures": ["粉霜", "节环"],
    }),
    "水蛭": ("动物类", "HIGH", "生品", {
        "shape": ["细长条状", "段状"], "cut_type": ["原药材/整品", "段"],
        "surface_color": ["暗褐色", "紫黑色", "灰棕色"], "surface_texture": ["鳞片/节环"],
        "special_structures": ["节环"],
    }),
    "虻虫": ("动物类", "HIGH", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "灰棕色", "紫黑色"], "surface_texture": ["鳞片/节环", "绒毛/毛茸"],
    }),
    "九香虫": ("动物类", "NORMAL", "生品/炒制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "紫黑色", "红棕色"], "surface_texture": ["光滑", "鳞片/节环"],
    }),
    "蜂房": ("动物类", "NORMAL", "切块", {
        "shape": ["不规则块状"], "cut_type": ["块"],
        "surface_color": ["灰棕色", "灰黄色", "暗褐色"], "surface_texture": ["网状皱纹"],
    }),
    "五灵脂": ("动物类", "NORMAL", "生品/醋炙", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["原药材/整品", "块"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "夜明砂": ("动物类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "灰棕色", "紫黑色"], "surface_texture": ["粗糙裂纹"],
    }),
    "鸡内金": ("动物类", "NORMAL", "生品", {
        "shape": ["片叶状", "不规则块状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["金黄色", "灰黄色", "黄绿色"], "surface_texture": ["网状皱纹"],
    }),
    "乌梢蛇": ("动物类", "NORMAL", "切段", {
        "shape": ["段状", "不规则块状"], "cut_type": ["段"],
        "surface_color": ["紫黑色", "暗褐色", "灰棕色"], "surface_texture": ["鳞片/节环"],
    }),
    "金钱白花蛇": ("动物类", "HIGH", "干燥整品/段", {
        "shape": ["卷筒状", "段状"], "cut_type": ["原药材/整品", "段"],
        "surface_color": ["紫黑色", "黄白色", "暗褐色"], "surface_texture": ["鳞片/节环"],
    }),
    "蛇蜕": ("动物类", "NORMAL", "切段", {
        "shape": ["卷筒状", "片叶状", "段状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["乳白色", "黄白色", "灰黄色"], "surface_texture": ["鳞片/节环", "光滑"],
    }),
    "龟甲": ("动物类", "NORMAL", "生品/块", {
        "shape": ["不规则块状"], "cut_type": ["块"],
        "surface_color": ["灰黄色", "暗褐色", "红棕色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "鳖甲": ("动物类", "NORMAL", "生品/块", {
        "shape": ["不规则块状"], "cut_type": ["块"],
        "surface_color": ["灰棕色", "暗褐色", "黄白色"], "surface_texture": ["网状皱纹", "光滑"],
    }),

    # ==================== G. 矿物类高频药典补齐 ====================
    "石膏": ("矿物类", "NORMAL", "生品打碎", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["纵向细纹", "光滑"],
    }),
    "煅石膏": ("矿物类", "NORMAL", "煅制", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色"], "surface_texture": ["粗糙裂纹"],
    }),
    "寒水石": ("矿物类", "NORMAL", "生品打碎", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色", "灰黄色"], "surface_texture": ["光滑"],
    }),
    "滑石": ("矿物类", "NORMAL", "生品/水飞粉", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色", "灰绿色"], "surface_texture": ["光滑"],
    }),
    "芒硝": ("矿物类", "NORMAL", "结晶品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
    }),
    "玄明粉": ("矿物类", "NORMAL", "风化精制粉", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["乳白色"], "surface_texture": ["光滑"],
    }),
    "朱砂": ("矿物类", "HIGH", "水飞/生品", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒", "块"],
        "surface_color": ["红棕色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "硫黄": ("矿物类", "HIGH", "生品/豆腐制", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["金黄色", "黄绿色", "灰黄色"], "surface_texture": ["光滑", "粗糙裂纹"],
    }),
    "白矾": ("矿物类", "NORMAL", "生品", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑"],
    }),
    "枯矾": ("矿物类", "NORMAL", "煅制", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色"], "surface_texture": ["粗糙裂纹"],
    }),
    "硼砂": ("矿物类", "NORMAL", "生品/煅制", {
        "shape": ["颗粒/籽粒状", "不规则块状"], "cut_type": ["碎块/颗粒"],
        "surface_color": ["乳白色"], "surface_texture": ["光滑"],
    }),
    "炉甘石": ("矿物类", "NORMAL", "煅淬水飞", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["粗糙裂纹"],
    }),
    "青礞石": ("矿物类", "NORMAL", "煅制", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["灰绿色", "暗褐色", "灰棕色"], "surface_texture": ["鳞片/节环", "光滑"],
    }),
    "金礞石": ("矿物类", "NORMAL", "煅制", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["灰棕色", "金黄色", "暗褐色"], "surface_texture": ["鳞片/节环", "光滑"],
    }),
    "花蕊石": ("矿物类", "NORMAL", "煅制", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "灰绿色", "灰黄色"], "surface_texture": ["粗糙裂纹", "光滑"],
    }),
    "自然铜": ("矿物类", "NORMAL", "生品", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["金黄色", "灰黄色", "灰棕色"], "surface_texture": ["光滑"],
    }),
    "代赭石": ("矿物类", "NORMAL", "生品/煅淬", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["红棕色", "暗褐色", "紫黑色"], "surface_texture": ["疣状突起", "光滑"],
    }),
    "龙骨": ("矿物类", "NORMAL", "生品", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["黄白色", "乳白色", "灰黄色"], "surface_texture": ["粗糙裂纹", "光滑"],
    }),
    "煅龙骨": ("矿物类", "NORMAL", "煅制", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "黄白色", "灰黄色"], "surface_texture": ["粗糙裂纹"],
    }),
    "龙齿": ("矿物类", "NORMAL", "生品/煅制", {
        "shape": ["不规则块状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["乳白色", "灰黄色", "灰棕色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "赤石脂": ("矿物类", "NORMAL", "生品/煅制", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["红棕色", "黄白色", "乳白色"], "surface_texture": ["光滑"],
    }),
    "禹余粮": ("矿物类", "NORMAL", "生品/煅淬", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["灰棕色", "红棕色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
    }),
    "紫石英": ("矿物类", "NORMAL", "生品/煅淬", {
        "shape": ["不规则块状", "颗粒/籽粒状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["紫黑色", "乳白色", "灰绿色"], "surface_texture": ["光滑"],
    }),
    "阳起石": ("矿物类", "NORMAL", "生品/酒淬", {
        "shape": ["不规则块状", "细长条状"], "cut_type": ["块", "碎块/颗粒"],
        "surface_color": ["灰绿色", "乳白色", "灰黄色"], "surface_texture": ["纵向细纹", "光滑"],
    }),
    # ==================== V5 新增数据集补齐 (9 味 TOXIC 硬阻断 + 7 味常规/小毒饮片) ====================
    "马钱子": ("果实种子类", "TOXIC", "生品/砂烫", {
        "shape": ["圆形切片", "颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰绿色", "灰黄色"], "surface_texture": ["绒毛/毛茸", "光滑"],
        "special_structures": ["绒毛/毛茸"],
    }),
    "天南星": ("根及根茎类", "TOXIC", "生品/制片", {
        "shape": ["圆形切片", "不规则块状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["粗糙裂纹", "鳞片/节环"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "甘遂": ("根及根茎类", "TOXIC", "生品/醋制", {
        "shape": ["不规则块状", "细长条状"], "cut_type": ["原药材/整品", "厚片"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["纵向细纹", "粗糙裂纹"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "白附子": ("根及根茎类", "TOXIC", "生品/制片", {
        "shape": ["圆形切片", "斜切片"], "cut_type": ["厚片", "原药材/整品"],
        "surface_color": ["黄白色", "灰黄色"], "surface_texture": ["光滑", "鳞片/节环"],
        "cross_section_color": ["白色", "黄白色"], "cross_section_pattern": ["粉性均质"],
    }),
    "千金子": ("果实种子类", "TOXIC", "生品/制霜", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["网状皱纹", "粗糙裂纹"],
        "special_structures": ["种脐"],
    }),
    "天仙子": ("果实种子类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰棕色", "灰黄色"], "surface_texture": ["网状皱纹"],
    }),
    "狼毒": ("根及根茎类", "TOXIC", "生品/醋制", {
        "shape": ["圆形切片", "不规则块状"], "cut_type": ["厚片", "薄片"],
        "surface_color": ["灰棕色", "暗褐色"], "surface_texture": ["粗糙裂纹"],
        "cross_section_color": ["黄白色", "浅黄色"], "cross_section_pattern": ["木质放射纹"],
    }),
    "罂粟壳": ("果实种子类", "TOXIC", "生品/蜜炙", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["原药材/整品", "碎块/颗粒"],
        "surface_color": ["黄白色", "灰黄色", "灰棕色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "相思子": ("果实种子类", "TOXIC", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["红棕色", "紫黑色"], "surface_texture": ["光滑"],
    }),
    "吴茱萸": ("果实种子类", "HIGH", "生品/甘草制", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "灰绿色"], "surface_texture": ["粗糙裂纹"],
        "special_structures": ["油点/油室"],
    }),
    "九里香": ("全草类", "NORMAL", "生品/切段", {
        "shape": ["片叶状", "段状"], "cut_type": ["段", "原药材/整品"],
        "surface_color": ["灰绿色", "黄绿色"], "surface_texture": ["光滑"],
    }),
    "毕澄茄": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["暗褐色", "紫黑色"], "surface_texture": ["网状皱纹"],
    }),
    "猪牙皂": ("果实种子类", "NORMAL", "生品", {
        "shape": ["细长条状", "不规则块状"], "cut_type": ["原药材/整品"],
        "surface_color": ["紫黑色", "暗褐色"], "surface_texture": ["光滑", "纵向细纹"],
    }),
    "羚羊角": ("动物类", "NORMAL", "镑片/磨粉", {
        "shape": ["片叶状", "斜切片"], "cut_type": ["薄片", "原药材/整品"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑", "鳞片/节环"],
        "special_structures": ["节环"],
    }),
    "蛤壳": ("动物类", "NORMAL", "生品/煅制", {
        "shape": ["不规则块状", "片叶状"], "cut_type": ["碎块/颗粒", "原药材/整品"],
        "surface_color": ["乳白色", "黄白色"], "surface_texture": ["光滑", "鳞片/节环"],
    }),
    "蕤仁": ("果实种子类", "NORMAL", "生品", {
        "shape": ["颗粒/籽粒状"], "cut_type": ["原药材/整品"],
        "surface_color": ["灰黄色", "灰棕色"], "surface_texture": ["粗糙裂纹", "网状皱纹"],
    }),
}

# Additional hospital confusable pairs across the full 600+ Chinese Pharmacopoeia KB
PHARMACOPOEIA_CHP600_CONFUSABLE_PAIRS: List[Tuple[str, str, List[str], str]] = [
    ("生地黄", "熟地黄", ["surface_color", "surface_texture"], "NORMAL"),
    ("生川乌", "生草乌", ["surface_color", "shape"], "HIGH"),
    ("生附子", "生川乌", ["shape", "surface_texture"], "HIGH"),
    ("白附片", "黑顺片", ["surface_color"], "HIGH"),
    ("生半夏", "清半夏", ["shape", "cut_type", "surface_color"], "HIGH"),
    ("清半夏", "法半夏", ["surface_color", "shape"], "HIGH"),
    ("生天南星", "制天南星", ["surface_color", "cross_section_pattern"], "HIGH"),
    ("生马钱子", "制马钱子", ["surface_color", "surface_texture"], "HIGH"),
    ("生巴豆", "巴豆霜", ["shape", "surface_color"], "HIGH"),
    ("生甘遂", "醋甘遂", ["surface_color"], "HIGH"),
    ("京大戟", "红大戟", ["surface_color", "cross_section_color"], "HIGH"),
    ("北沙参", "南沙参", ["cross_section_pattern", "surface_texture"], "NORMAL"),
    ("川贝母", "平贝母", ["shape"], "NORMAL"),
    ("川贝母", "伊贝母", ["shape", "surface_color"], "NORMAL"),
    ("三棱", "莪术", ["surface_color", "cross_section_pattern"], "NORMAL"),
    ("银柴胡", "柴胡", ["surface_color", "cross_section_pattern"], "NORMAL"),
    ("黄连", "胡黄连", ["surface_color", "special_structures"], "NORMAL"),
    ("木香", "川木香", ["surface_color", "surface_texture"], "NORMAL"),
    ("苦杏仁", "甜杏仁", ["shape", "surface_color"], "HIGH"),
    ("红花", "西红花", ["surface_color", "shape"], "NORMAL"),
    ("大蓟", "小蓟", ["shape", "special_structures"], "NORMAL"),
    ("金钱草", "广金钱草", ["surface_texture", "special_structures"], "NORMAL"),
    ("青礞石", "金礞石", ["surface_color"], "NORMAL"),
    ("石膏", "寒水石", ["surface_texture"], "NORMAL"),
    ("滑石", "白矾", ["surface_texture"], "NORMAL"),
    ("朱砂", "雄黄", ["surface_color"], "HIGH"),
    ("龙骨", "龙齿", ["surface_texture", "shape"], "NORMAL"),
    ("茯苓", "茯神", ["surface_color", "shape"], "NORMAL"),
    ("乳香", "没药", ["surface_color", "surface_texture"], "NORMAL"),
    ("乌梢蛇", "蕲蛇", ["surface_color", "surface_texture"], "HIGH"),
    ("鹤虱", "南鹤虱", ["special_structures", "shape"], "HIGH"),
    ("草果", "肉豆蔻", ["surface_texture", "special_structures"], "NORMAL"),
    ("通草", "小通草", ["shape", "cut_type"], "NORMAL"),
    ("木通", "川木通", ["surface_color", "cross_section_pattern"], "NORMAL"),
    ("白果", "白扁豆", ["shape", "special_structures"], "HIGH"),
    ("紫苏子", "莱菔子", ["surface_color", "surface_texture"], "NORMAL"),
    ("车前子", "葶苈子", ["surface_color"], "NORMAL"),
    ("地榆", "赤芍", ["surface_color", "cross_section_color"], "NORMAL"),
]
