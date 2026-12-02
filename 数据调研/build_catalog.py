# -*- coding: utf-8 -*-
"""生成中药饮片数据集清单（CSV + JSON）。
核验等级：
  实测   = 本次调研实际下载/解析过文件（ZIP 目录、API 元数据、PDF）
  页面   = 逐条打开页面核对过
  论文   = 仅论文/摘要口径，数据未公开
  待确认 = 目标站点被 403/验证码拦截，未能核实
"""
import csv
import json
import os

FIELDS = ["id", "名称", "对象", "图像数", "类别数", "标注", "采集条件",
          "许可", "能否商用", "获取方式", "链接", "体量", "核验", "相关度", "备注"]

ROWS = [
    dict(id="zenodo-55", 名称="TCM decoction pieces dataset（Zhipeng）", 对象="饮片",
         图像数=43923, 类别数=56, 标注="分类（按类目录）",
         采集条件="网络/电商商品图，299×299，部分带店铺水印",
         许可="CC BY 4.0（上传者声明）", 能否商用="名义可，版权存疑",
         获取方式="直接下载", 链接="https://zenodo.org/records/23587575",
         体量="888 MB（已下载）", 核验="实测", 相关度=5,
         备注="已完整下载并审计：56类/43,923张/0损坏；近重复连通分量仅28,843（65.7%）；白芍↔赤芍、罗汉果↔野菊花跨类同图；随机划分泄漏42-50%"),

    dict(id="chm-315", 名称="CHM-315", 对象="药材/饮片",
         图像数=126000, 类别数=315, 标注="分类（含 AUG 增强副本）",
         采集条件="标准台面、背景替换、640×640、每类 400 张",
         许可="CC BY 4.0 + 仅限学术、禁商用、禁二次分发", 能否商用="否",
         获取方式="直接下载", 链接="https://figshare.com/articles/dataset/CHM-315_A_large-scale_and_Class-Blanced_Chinese_Herbal_Medicine_Image_Dataset_for_Deep_Learing-Based_Recognition/32745123",
         体量="12.66 GB（已下载）", 核验="实测", 相关度=5,
         备注="已下+审计：126,000张中仅48,398张唯一原图；官方val 83.2%基准照片在train出现；已生成无泄漏splits.csv"),

    dict(id="cm163", 名称="Chinese-Medicine-163（智慧岐黄）", 对象="药材/饮片",
         图像数=266767, 类别数=163, 标注="分类",
         采集条件="百度图片爬取 + 人工复检，炮制后药材，含增强",
         许可="页面标 GPL-2.0（待确认）", 能否商用="待确认",
         获取方式="注册后下载", 链接="https://aistudio.baidu.com/datasetdetail/246739",
         体量="约 ?", 核验="页面", 相关度=5,
         备注="原始约 3.4 万张，26.6 万含增强；需百度账号，页面 JS 渲染"),

    dict(id="chm-100", 名称="CHM-100", 对象="药材",
         图像数=6556, 类别数=100, 标注="分类 + 7 类药用部位",
         采集条件="真实场景，8:1:1 划分", 许可="仅声明学术用途",
         能否商用="需授权", 获取方式="直接下载（网盘/GDrive）",
         链接="https://github.com/KevinYang95/MPM-Net", 体量="1.5 GB（已下载）",
         核验="实测", 相关度=4, 备注="已下：100类/6,556张（train5207/val649/test700）；跨split近重复仅11对；class_map与splits已生成"),

    dict(id="nb-tcm", 名称="NB-TCM-CHM", 对象="果实类饮片",
         图像数=3784, 类别数=20, 标注="分类",
         采集条件="3,384 张网络图 + 400 张药房手机实拍",
         许可="CC BY 4.0", 能否商用="可", 获取方式="直接下载",
         链接="https://data.mendeley.com/datasets/2kjmzjyrmd/3", 体量="1.2 GB（已下载）",
         核验="实测", 相关度=4, 备注="已下：20类/3,784张，Dataset2为400张药房手机实拍，可做域适应测试；24张完全重复"),

    dict(id="herb45", 名称="Herb45-Diversity", 对象="药材",
         图像数=10000, 类别数=45, 标注="分类（页面未说明）",
         采集条件="未标注", 许可="CC BY-NC-SA 4.0", 能否商用="否",
         获取方式="注册后下载", 链接="https://www.kaggle.com/datasets/kuimeng/herb45-diversity1212",
         体量="480 MB", 核验="实测", 相关度=3,
         备注="Kaggle API 核实数字与许可；个人新上传，无文档，需抽样确认是否饮片"),

    dict(id="roboflow-99", 名称="Roboflow TCM（99 类饮片检测）", 对象="饮片",
         图像数=9995, 类别数=99, 标注="检测框（YOLO/COCO）",
         采集条件="桌面俯拍，单/多味摊放", 许可="CC BY 4.0",
         能否商用="可（署名）", 获取方式="注册后下载",
         链接="https://universe.roboflow.com/image-recognition-tcm-bnnhv/tcm-3yfbh",
         体量="285 MB（第三方镜像口径）", 核验="待确认", 相关度=5,
         备注="页面被 Cloudflare 403，规模未核实；类名拉丁/拼音混写"),

    dict(id="smart-161", 名称="chinese-medicine-smart（161 类含规格）", 对象="饮片",
         图像数=31660, 类别数=161, 标注="分类",
         采集条件="未标注；类名区分片/条/块/炒制",
         许可="MIT", 能否商用="可", 获取方式="注册后下载",
         链接="https://universe.roboflow.com/cls-dgkfr/chinese-medicine-smart",
         体量="?", 核验="待确认", 相关度=5,
         备注="证据最弱：403 且无第三方引用，务必人工打开确认是否 404"),

    dict(id="chsd1", 名称="CHSD1", 对象="饮片", 图像数=8886, 类别数=100,
         标注="分类", 采集条件="数码相机、自然光、多角度、单粒切片",
         许可="论文 CC BY；数据未公开", 能否商用="需作者许可",
         获取方式="联系作者", 链接="https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2022.920820/full",
         体量="-", 核验="论文", 相关度=5, 备注="浙江中医药大学；需邮件索取"),

    dict(id="chsd2", 名称="CHSD2", 对象="饮片", 图像数=14196, 类别数=182,
         标注="分类", 采集条件="文档高拍仪、分格托盘、648×648、每类 78 张",
         许可="论文 CC BY；数据未公开", 能否商用="需作者许可",
         获取方式="联系作者", 链接="https://pmc.ncbi.nlm.nih.gov/articles/PMC9234258/",
         体量="-", 核验="论文", 相关度=5, 备注="CCSM-Net 99.27%；场景最接近分格复核"),

    dict(id="yolo201", 名称="201 类饮片（YOLOv8 改进）", 对象="饮片", 图像数=3879, 类别数=201,
         标注="检测框，7:2:1", 采集条件="中国中医科学院门诊药房、EOS 80D、白底",
         许可="未公开", 能否商用="需作者许可", 获取方式="联系作者",
         链接="https://www.tiprpress.com/zcy/article/pdf/20250121", 体量="-",
         核验="实测", 相关度=5, 备注="已下 PDF 核对；6 大类：切段45/切片56/果实36/皮17/叶9/其他38"),

    dict(id="rtdetr201", 名称="201 类饮片（RT-DETR-FDN）", 对象="饮片", 图像数=3909, 类别数=201,
         标注="检测", 采集条件="同上团队，另有动物类/矿物类",
         许可="论文开放获取；数据需申请", 能否商用="需作者许可",
         获取方式="联系作者", 链接="https://doi.org/10.1097/st9.0000000000000096",
         体量="-", 核验="页面", 相关度=5, 备注="与 yolo201 疑同源，统计时去重"),

    dict(id="yolo108", 名称="108 类饮片（YOLOv4）", 对象="饮片", 图像数=14058, 类别数=108,
         标注="检测框", 采集条件="市售中药饮片", 许可="未公开",
         能否商用="需作者许可", 获取方式="联系作者",
         链接="https://www.syfjxzz.com/cn/article/doi/10.13422/j.cnki.syfjx.20230614",
         体量="-", 核验="页面", 相关度=5, 备注="中国中医科学院；cguo@icmm.ac.cn / aliu@icmm.ac.cn"),

    dict(id="yolo152", 名称="152 类饮片（YOLOv3）", 对象="饮片", 图像数=19692, 类别数=152,
         标注="检测框", 采集条件="不同实际场景", 许可="未公开",
         能否商用="需作者许可", 获取方式="联系作者",
         链接="https://www.cnki.com.cn/Article/CJFDTOTAL-ZYCA202301010.htm", 体量="-",
         核验="论文", 相关度=4, 备注="南阳理工学院；公开文献中规模最大的药房饮片检测集"),

    dict(id="chdp4k", 名称="CHDP4K / CHDP5H", 对象="饮片", 图像数=4004, 类别数=38,
         标注="检测框（LabelImg）", 采集条件="手机、桌面/木纹、多光照、双分辨率",
         许可="未公开", 能否商用="需作者许可", 获取方式="联系作者",
         链接="https://link.springer.com/article/10.1007/s44443-025-00111-5", 体量="-",
         核验="论文", 相关度=5, 备注="最像药房台面抓拍的公开研究协议，可复刻采集条件"),

    dict(id="sdutcm", 名称="山东中医药大学饮片识别赛题", 对象="饮片", 图像数="未知", 类别数="未知",
         标注="未知", 采集条件="未知", 许可="未标注", 能否商用="未知",
         获取方式="百度网盘", 链接="https://medai.sdutcm.edu.cn/info/1041/1949.htm",
         体量="?", 核验="页面", 相关度=4, 备注="仅两行网盘链接；类增量包已失效，单任务包可下"),

    dict(id="ali-100", 名称="100 类 9200 张 YOLO 集", 对象="药材", 图像数=9200, 类别数=100,
         标注="称 YOLO，实为 train/val 分类目录", 采集条件="自称真实场景",
         许可="无", 能否商用="未知", 获取方式="百度网盘",
         链接="https://developer.aliyun.com/article/1711999", 体量="?",
         核验="页面", 相关度=3, 备注="无许可、无出处；类目表可用，但宣称的检测标注与结构不符"),

    dict(id="chineseMed", 名称="ChineseMed-dataset（TCM-YOLOv11）", 对象="药材",
         图像数=18000, 类别数="100+", 标注="COCO",
         采集条件="640×640、多角度/光照/遮挡", 许可="自称 CC BY 4.0",
         能否商用="待确认", 获取方式="百度网盘", 链接="https://github.com/shaojiwan/ChineseMed-dataset",
         体量="?", 核验="实测", 相关度=3,
         备注="已查仓库树：仅 README/DATA.md/teaser 三文件，无数据、无 LICENSE"),

    dict(id="chm-morph", 名称="CHM-Morph-50", 对象="药用植物", 图像数=26510, 类别数=50,
         标注="分类 + 背景复杂度", 采集条件="根/茎/叶/花/果多器官、复杂背景",
         许可="未标注", 能否商用="需确认", 获取方式="Google Drive",
         链接="https://www.sciencedirect.com/science/article/pii/S1574954125004583",
         体量="-", 核验="论文", 相关度=2, 备注="原植物多器官，不能当饮片训练，可做骨干预训练"),

    dict(id="tcmp-300", 名称="TCMP-300", 对象="药用植物", 图像数=52089, 类别数=300,
         标注="分类", 采集条件="野外/植物", 许可="CC BY-NC-SA 4.0",
         能否商用="否", 获取方式="直接下载",
         链接="https://huggingface.co/datasets/anzhulin/tcmp-300", 体量="-",
         核验="页面", 相关度=2, 备注="Sci Data 公开集；类别数/张数沿用论文口径，HF 卡片为空"),

    dict(id="toxic39", 名称="毒性中药图像集", 对象="药材", 图像数="?", 类别数=39,
         标注="分类", 采集条件="公开网络图", 许可="CC BY 4.0", 能否商用="可",
         获取方式="直接下载",
         链接="https://figshare.com/articles/dataset/Image_dataset_of_toxic_Chinese_herbal_medicines/31136233",
         体量="496 MB", 核验="实测", 相关度=3,
         备注="Figshare API 核实 496MB；毒性品种专项，可做高风险子集"),

    dict(id="cmro-19", 名称="香港皮类饮片性状与显微鉴定", 对象="饮片", 图像数="少量", 类别数=19,
         标注="无标注（鉴定专论 PDF）", 采集条件="官方留样、白底标尺、显微双图",
         许可="非商业可复制，需署名", 能否商用="需书面授权", 获取方式="直接下载",
         链接="https://www.cmro.gov.hk/html/gb/useful_information/pgcmti/innovation_and_standards_setting/research/mmi/Cortex-type-of-Decoction-Pieces-Commonly-Found-in-HK.html",
         体量="每册 <1 MB", 核验="页面", 相关度=4,
         备注="唯一官方免费的真饮片图源；19 种全为皮类，可 pdfimages 抽图做评测"),

    dict(id="cmherbarium", 名称="数码中药标本馆", 对象="药材", 图像数="220 种", 类别数=220,
         标注="无标注（在线标本馆）", 采集条件="官方标本 2D + 27 种 3D",
         许可="未声明开放许可", 能否商用="需授权", 获取方式="仅在线浏览",
         链接="https://www.cmherbarium.gov.hk/", 体量="-", 核验="页面", 相关度=3,
         备注="药材原品为主，非饮片；401 反爬，无 API"),

    dict(id="hkbu-cmmid", 名称="HKBU 中药材图像数据库", 对象="药材", 图像数="?", 类别数="420+",
         标注="无标注", 采集条件="教学标本、影棚布光", 许可="版权归 HKBU",
         能否商用="需授权", 获取方式="仅在线浏览",
         链接="https://library.hkbu.edu.hk/electronic/libdbs/mmd/index.html", 体量="-",
         核验="页面", 相关度=3, 备注="人机验证拦截，无批量下载"),

    dict(id="nifdc", 名称="中检院中药民族药数字标本平台", 对象="药材", 图像数="?", 类别数="约 200",
         标注="无标注", 采集条件="药检留样标本", 许可="未声明",
         能否商用="未知", 获取方式="不可达", 链接="http://223.71.250.73/zhybiaoben/index.do",
         体量="-", 核验="待确认", 相关度=3, 备注="裸 IP 连接超时；有「AI 识药」专题，值得走科研合作"),

    dict(id="digital-standard", 名称="《数字化中药材标准》", 对象="药材+饮片", 图像数="?", 类别数="药典全量",
         标注="图集/标准", 采集条件="药典图鉴级、标比例尺",
         许可="商业授权", 能否商用="需购买", 获取方式="付费",
         链接="https://www.app17.com/c149262/products/d9214873.html", 体量="-",
         核验="页面", 相关度=3, 备注="唯一覆盖药材+饮片双形态的权威图集；DRM，难批量导出"),

    dict(id="tcm-ladder", 名称="TCM-Ladder", 对象="多模态问答", 图像数="?", 类别数="52,000+ 题",
         标注="VQA", 采集条件="教材/图谱", 许可="CC BY 4.0", 能否商用="可",
         获取方式="直接下载", 链接="https://huggingface.co/datasets/timzzyus/TCM-Ladder",
         体量="-", 核验="页面", 相关度=2, 备注="评测 VLM 领域知识，不能训练识别"),

    dict(id="tcm-vision", 名称="TCM-Vision-Benchmark", 对象="多模态问答", 图像数=7204, 类别数="8 板块",
         标注="四选一 VQA", 采集条件="权威图谱/教材", 许可="Apache-2.0",
         能否商用="可", 获取方式="直接下载",
         链接="https://huggingface.co/datasets/FreedomIntelligence/TCM-Vision-Benchmark",
         体量="739 MB", 核验="实测", 相关度=3,
         备注="TCM Herb 1,100 题，选项含生/制炮制规格，可改造为品规判别评测"),

    dict(id="kaggle-chm", 名称="Chinese Herbal Medicine（Kaggle）", 对象="饮片", 图像数="?", 类别数="?",
         标注="分类（含 train/test）", 采集条件="文件路径含「三七」，疑与 Zenodo 同源",
         许可="Apache 2.0", 能否商用="待确认", 获取方式="注册后下载",
         链接="https://www.kaggle.com/datasets/yihengyan111/chinese-herbal-medicine",
         体量="5.3 GB", 核验="实测", 相关度=3,
         备注="Kaggle API 核实体量与许可；可能是 56 类饮片集的高分辨率版本，值得对比"),

    dict(id="yaodian-2020", 名称="中国药典 2020 年版一部", 对象="标准/类别体系", 图像数="-", 类别数=616,
         标注="-", 采集条件="-", 许可="官方标准", 能否商用="-", 获取方式="购买/在线阅读",
         链接="https://www.chp.org.cn/", 体量="-", 核验="页面", 相关度=5,
         备注="616 种药材与饮片；医保目录另列 892 种饮片，是类别体系上限依据"),
]

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(OUT_DIR, "dataset_catalog.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for r in ROWS:
        w.writerow({k: r.get(k, "") for k in FIELDS})

with open(os.path.join(OUT_DIR, "dataset_catalog.json"), "w", encoding="utf-8") as f:
    json.dump(ROWS, f, ensure_ascii=False, indent=2)

print("rows:", len(ROWS))
print("csv bytes:", os.path.getsize(os.path.join(OUT_DIR, "dataset_catalog.csv")))
