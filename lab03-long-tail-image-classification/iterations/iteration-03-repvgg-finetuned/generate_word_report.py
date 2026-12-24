"""按《案例模版XX.pdf》结构生成完整实验报告 Word 文档。"""
from __future__ import annotations

import json

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from data import FIG, OUTPUT, ROOT


def figure_path(filename: str):
    for pattern in (f"iteration-*/figures/{filename}", f"iteration-*/{filename}"):
        for candidate in sorted((ROOT / "results").glob(pattern)):
            if candidate.exists():
                return candidate
    for pattern in (f"*/figures/{filename}", f"*/{filename}"):
        for candidate in sorted((ROOT / "results" / "experiments").glob(pattern)):
            if candidate.exists():
                return candidate
    return FIG / filename


def set_font(run, name: str = "宋体", size: float = 10.5, bold: bool = False) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    r = run._element
    rPr = r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:eastAsia"), name)


def add_para(doc, text: str, size: float = 10.5, bold: bool = False,
             align=None, space_after: float = 4) -> None:
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    set_font(run, size=size, bold=bold)
    return p


def add_heading_cn(doc, text: str, level: int) -> None:
    p = doc.add_heading(level=level)
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(6 if level == 1 else 4)
    run = p.add_run(text)
    sizes = {0: 15, 1: 13, 2: 11.5}
    set_font(run, name="黑体", size=sizes.get(level, 11), bold=True)
    return p


def add_figure(doc, filename: str, caption: str, width_cm: float = 14.5) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(figure_path(filename)), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    set_font(run, name="宋体", size=9, bold=False)
    cap.paragraph_format.space_after = Pt(8)


def add_table(doc, caption: str, headers: list, rows: list,
              font_size: float = 9) -> None:
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    set_font(run, name="宋体", size=9, bold=True)
    cap.paragraph_format.space_after = Pt(3)

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(str(h))
        set_font(run, name="黑体", size=font_size, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(val))
            set_font(run, name="宋体", size=font_size, bold=False)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def main() -> None:
    version_data = json.loads(
        (ROOT / "results" / "iterations.json").read_text(encoding="utf-8")
    )
    model_data = json.loads(
        (
            ROOT
            / "results"
            / "iteration-01-three-model-comparison"
            / "model_comparison.json"
        ).read_text(encoding="utf-8")
    )
    repvgg_final = json.loads(
        (OUTPUT / "repvgg_finetune_final.json").read_text(encoding="utf-8")
    )
    reports = model_data["classification_report"]
    repvgg_report = repvgg_final["classification_report"]
    names = ["airplane", "automobile", "bird", "cat", "deer",
             "dog", "frog", "horse", "ship", "truck"]
    train_dist = {0: 56, 1: 100, 2: 42, 3: 10, 4: 24, 5: 13, 6: 18, 7: 8, 8: 75, 9: 32}
    pred_dist = {0: 43, 1: 75, 2: 40, 3: 20, 4: 28, 5: 29, 6: 32, 7: 9, 8: 64, 9: 38}

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("实验三：基于预训练迁移学习的长尾图像分类")
    set_font(run, name="黑体", size=16, bold=True)

    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = info.add_run("姓名：__________　学号：__________")
    set_font(run, name="宋体", size=10.5)

    add_para(
        doc,
        "摘要：本实验针对 378 张 32×32 RGB 图像的 10 类长尾分类问题展开。首先对数据进行分析，"
        "揭示类别分布的长尾特征与类间相似性；正式路线分为三个版本：V1 并行比较自定义 CNN、"
        "ResNet18 与 DenseNet121，V2 优化冻结 ResNet18，V3 使用 CIFAR-10 预训练 RepVGG-A0 "
        "做部分层微调与 TTA。未带来提升的对照方案作为尝试单列，不占用版本编号。统一采用分层 5 折"
        "交叉验证与多 seed 平均，"
        "以 Macro-F1 为筛选指标。最终 RepVGG-A0 微调模型取得 OOF Macro-F1 = 0.6602、"
        "OOF Accuracy = 0.7751，并据此生成测试集提交文件。",
        size=10.5,
    )

    add_heading_cn(doc, "01 对问题数据的分析", 1)
    add_heading_cn(doc, "1.1 任务与数据概况", 2)
    add_para(
        doc,
        "本任务是根据单张 32×32 RGB 图像预测其所属类别（0–9），类别与 CIFAR-10 一致。训练集共"
        "378 张图像及标签，测试集公开 378 张图像，教师保管测试标签；提交格式与 sample_submission.csv"
        "一致。评分指标为 Macro-F1，即 10 个类别 F1 的算术平均，因此每个类别（尤其是少数类）都同等"
        "重要。"
    )
    add_heading_cn(doc, "1.2 类别分布与长尾特征", 2)
    add_table(
        doc,
        "表 1 训练集类别分布",
        ["类别", "名称", "样本数"],
        [[str(c), names[c], str(train_dist[c])] for c in range(10)],
    )
    add_figure(doc, "class_distribution.png", "图 1 训练集类别分布（长尾分布）", 13.5)
    add_para(
        doc,
        "由表 1 和图 1 可见，训练集呈明显长尾分布：automobile 有 100 张、ship 有 75 张，而 horse"
        "只有 8 张、cat 只有 10 张。测试集类别比例与训练集相同。长尾分布意味着若直接优化整体准确率，"
        "模型会倾向于预测多数类，少数类的 F1 会非常低，从而拉低 Macro-F1。"
    )
    add_heading_cn(doc, "1.3 样本与类别相似性分析", 2)
    add_figure(doc, "class_samples.png", "图 2 每类示例图像", 15.0)
    add_figure(doc, "mean_images.png", "图 3 每类平均图", 14.0)
    add_para(
        doc,
        "从图 2、图 3 可以看出，图像分辨率低、目标较小，且部分类别外观高度相似（如 cat/deer/dog，"
        "automobile/truck），容易互相混淆。数据规模小、类不平衡、类间相似，是本任务的主要难点，"
        "也决定了后续应优先使用预训练特征与强正则化，而不是从零训练大型网络。"
    )

    add_heading_cn(doc, "02 初版算法的思路", 1)
    add_heading_cn(doc, "2.1 初版模型设计", 2)
    add_para(
        doc,
        "初版选择从零训练一个自定义轻量 CNN，理由是数据极少（378 张），浅层结构更容易控制过拟合。"
        "网络由 4 个卷积块组成，每个块包含两组 Conv3×3→BatchNorm→ReLU，后接 2×2 MaxPool，通道数"
        "依次为 32、64、128、256；最后使用全局平均池化将特征图压缩为 256 维向量，经 Dropout(0.4) 后"
        "由全连接层输出 10 类。"
    )
    add_table(
        doc,
        "表 2 初版自定义 CNN 结构",
        ["模块", "结构说明"],
        [
            ["输入", "32×32×3 RGB 图像，标准化到 [0,1] 后按 ImageNet 均值方差归一化"],
            ["Block1", "Conv3×3(3→32)→BN→ReLU，Conv3×3(32→32)→BN→ReLU，MaxPool2×2"],
            ["Block2", "Conv3×3(32→64)→BN→ReLU，Conv3×3(64→64)→BN→ReLU，MaxPool2×2"],
            ["Block3", "Conv3×3(64→128)→BN→ReLU，Conv3×3(128→128)→BN→ReLU，MaxPool2×2"],
            ["Block4", "Conv3×3(128→256)→BN→ReLU，Conv3×3(256→256)→BN→ReLU，MaxPool2×2"],
            ["分类头", "AdaptiveAvgPool2d(1)→Flatten→Dropout(0.4)→Linear(256,10)"],
        ],
    )
    add_heading_cn(doc, "2.2 训练与评估设置", 2)
    add_para(
        doc,
        "损失函数为类别加权交叉熵，权重 w_c = mean(count) / count_c，用于缓解长尾分布。优化器采用"
        "AdamW（lr=1e-3，weight_decay=1e-4），余弦退火训练 40 轮，每折按验证集 Macro-F1 早停。评估"
        "采用分层 5 折交叉验证，每折 3 个随机 seed 平均预测概率，再汇总为袋外（OOF）指标。"
    )
    add_heading_cn(doc, "2.3 初版结果与分析", 2)
    add_para(
        doc,
        "初版模型 OOF Macro-F1 = 0.4125，OOF Accuracy = 0.5265。如图 4 所示，模型对 automobile、"
        "ship 等大类识别尚可，但对 horse、cat 等少数类区分能力很弱。这说明仅靠从零训练的小网络，"
        "在 378 张图的极小样本下难以学到足够的判别特征，需要引入更强的先验知识。"
    )
    add_figure(doc, "confusion_matrix_CustomCNN.png", "图 4 初版自定义 CNN 的 OOF 混淆矩阵", 12.5)

    add_heading_cn(doc, "03 正式版本的改进项和改进后的精度", 1)
    add_heading_cn(doc, "3.1 正式版本总览", 2)
    add_table(
        doc,
        "表 3 三个正式版本与改进精度汇总",
        ["版本", "模型/方案", "改进项", "OOF Macro-F1", "OOF Accuracy"],
        [
            [
                v["version"], v["name"], v["improvement"],
                f"{v['oof_macro_f1']:.4f}", f"{v['oof_accuracy']:.4f}",
            ]
            for v in version_data["versions"]
        ],
        font_size=8.5,
    )
    add_figure(doc, "iteration_macro_f1.png", "图 5 三个正式版本的 OOF Macro-F1 对比", 13.0)
    add_figure(doc, "repvgg_per_class_f1.png", "图 6 最终 RepVGG-A0 微调模型逐类 F1（OOF）", 15.0)

    add_heading_cn(doc, "3.2 V1：三模型并行比较", 2)
    add_para(
        doc,
        "初版在同一分层 5 折下并行比较自定义轻量 CNN、冻结 ImageNet ResNet18 与冻结 ImageNet "
        "DenseNet121，三者均使用类别加权交叉熵、AdamW 和每折 3 个 seed 平均概率。OOF Macro-F1 "
        "分别为 0.4125、0.4893 和 0.4748，因此选择 ResNet18 进入后续开发。DenseNet121 虽然 "
        "Accuracy 略高，但 Macro-F1 更低，作为 V1 内部候选，不单独编号。"
    )
    add_heading_cn(doc, "3.3 V2：冻结 ResNet18 优化", 2)
    add_para(
        doc,
        "V2 保留冻结 ResNet18 特征和 MLP 分类头，将每折 seed 由 3 个增加到 5 个，分类头训练上限"
        "由 150 提高到 250 轮，继续使用余弦退火、类别加权交叉熵和早停。OOF Macro-F1 从 0.4893 "
        "提升到 0.4925，Accuracy 保持 0.6190，折间 F1 标准差从 0.0621 降到 0.0561。提升有限，"
        "但方向为正向，因此 V2 是第二个正式版本。"
    )
    add_heading_cn(doc, "3.4 V3：RepVGG-A0 微调与 TTA", 2)
    add_para(
        doc,
        "V3 先零训练评测 ResNet56、ResNet32 和 RepVGG-A0，Macro-F1 分别为 0.4056、0.3980 和 "
        "0.4449，选择 RepVGG-A0 后冻结 stage0 至 stage2，只微调 stage3、stage4 和 linear 头。"
        "训练 2 epochs，使用类别加权交叉熵、标签平滑、轻量增强和每折 3 个 seed 平均；加入水平"
        "翻转 TTA 后 OOF Macro-F1 达到 0.6602，Accuracy 达到 0.7751，较 V2 提升 0.1677，"
        "因此构成第三个正式版本。"
    )
    add_heading_cn(doc, "3.5 尝试但未采用的改进", 2)
    add_table(
        doc,
        "表 4 尝试但未采用的改进方案",
        ["方案", "OOF Macro-F1", "结论"],
        [
            [a["name"], f"{a['oof_macro_f1']:.4f}", a["note"]]
            for a in version_data["failed_or_unused_attempts"]
        ],
        font_size=9,
    )
    add_para(
        doc,
        "这些实验表明：在 ResNet18 冻结特征阶段，TTA、翻转特征增强和部分层微调都没有稳定提升；"
        "直接用 CIFAR-10 少数类补充也因域差异下降；真正有效的改进是换成 CIFAR-10 预训练 RepVGG-A0 "
        "并只做少量层微调。"
    )

    add_heading_cn(doc, "04 最终模型与提交", 1)
    add_heading_cn(doc, "4.1 最优模型设计细节", 2)
    add_para(
        doc,
        "Backbone：chenyaofo/pytorch-cifar-models 的 cifar10_repvgg_a0，约 784 万参数，加载 CIFAR-10 "
        "预训练权重，输入 32×32 RGB。冻结 stage0~stage2，保留其通用低层特征；只对 stage3、stage4 "
        "和 linear 分类头进行微调。"
    )
    add_para(
        doc,
        "训练细节：stage3 学习率 1e-5，stage4 学习率 5e-5，linear 学习率 1e-4；AdamW，"
        "weight_decay=1e-2；损失为类别加权交叉熵并加 label_smoothing=0.1；只训练 2 epochs；"
        "增强为 RandomCrop(32,padding=4) + RandomHorizontalFlip；3 个 seed 平均预测概率，"
        "测试时做水平翻转 TTA。"
    )
    add_heading_cn(doc, "4.2 逐类表现分析", 2)
    add_table(
        doc,
        "表 5 最优模型（RepVGG-A0 微调 + TTA）逐类指标",
        ["类别", "名称", "Precision", "Recall", "F1", "Support"],
        [
            [str(c), names[c], f"{repvgg_report[names[c]]['precision']:.3f}",
             f"{repvgg_report[names[c]]['recall']:.3f}",
             f"{repvgg_report[names[c]]['f1-score']:.3f}",
             str(int(repvgg_report[names[c]]['support']))]
            for c in range(10)
        ],
        font_size=9,
    )
    add_figure(doc, "confusion_matrix_RepVGG_A0_finetuned_tta.png",
               "图 7 RepVGG-A0 微调 + TTA 的 OOF 混淆矩阵", 12.0)
    add_para(
        doc,
        "从表 5 和图 7 看，automobile（0.919）、ship（0.899）、airplane（0.860）等类别的 F1 已较高；"
        "cat（0.343）、horse（0.375）、dog（0.474）仍是主要瓶颈。与 ResNet18 方案相比，少数类已明显"
        "改善，但受样本数限制，cat 与 horse 仍是最难的部分。"
    )
    add_heading_cn(doc, "4.3 测试集提交", 2)
    add_table(
        doc,
        "表 6 训练集分布与测试集预测分布对比",
        ["分布"] + [f"c{c}" for c in range(10)],
        [
            ["训练集数量"] + [str(train_dist[c]) for c in range(10)],
            ["测试集预测数量"] + [str(pred_dist[c]) for c in range(10)],
        ],
        font_size=8.5,
    )
    add_para(
        doc,
        "最终在全部 378 张训练图上，用 3 个 seed 分别微调 RepVGG-A0 2 epochs，对 378 张测试图使用"
        "水平翻转 TTA 并平均概率，取 argmax 生成 sample_submission.csv 格式的提交文件 "
        "results/iteration-03-repvgg-finetuned/submission.csv。预测数量只用于一致性检查，"
        "不能替代真实测试 Macro-F1；dog、frog 的预测数量高于训练集数量，提示仍有跨类误报风险。"
    )

    add_heading_cn(doc, "05 结论", 1)
    add_heading_cn(doc, "5.1 模型对比", 2)
    add_para(
        doc,
        "三个正式版本的 OOF Macro-F1 依次为 V1 0.4893、V2 0.4925、V3 0.6602。DenseNet121、"
        "冻结 ResNet18 上的 TTA 与特征增强、layer4 微调及 CIFAR-10 少数类补充均未带来改进，"
        "因此只列为未采用尝试，不占用版本编号。"
    )
    add_heading_cn(doc, "5.2 核心结论", 2)
    add_para(
        doc,
        "在 378 张图的极小样本长尾分类任务中，从与数据类型匹配的预训练架构出发，再做少量层微调，"
        "比只使用冻结特征或从零训练更有效；微调时必须冻结浅层、使用小学习率、强增强、类别权重和"
        "多 seed 平均。最终 RepVGG-A0 微调 + TTA 的 OOF Macro-F1 为 0.6602，明显优于 ResNet18 的 "
        "0.4925。"
    )

    add_heading_cn(doc, "附录：核心脚本与依赖版本", 1)
    add_para(
        doc,
        "依赖环境：Python 3.13，numpy、pandas、scikit-learn、matplotlib、torch、torchvision、"
        "reportlab、python-docx。固定随机种子：seed=42。核心脚本：data.py（数据加载）、model.py/"
        "cnn.py（自定义 CNN）、transfer.py（ImageNet 迁移学习）、finetune.py（ResNet18 微调实验）、"
        "evaluate_pretrained_cifar.py（CIFAR-10 预训练模型直接评测）、finetune_repvgg.py"
        "（RepVGG-A0 微调与交叉验证）、final_predict_repvgg.py（生成最终提交文件）、"
        "generate_word_report.py（Word 报告生成）。"
    )

    out_path = ROOT / "results" / "long-tail-image-classification-report.docx"
    doc.save(out_path)
    print("DOCX saved:", out_path)


if __name__ == "__main__":
    main()
