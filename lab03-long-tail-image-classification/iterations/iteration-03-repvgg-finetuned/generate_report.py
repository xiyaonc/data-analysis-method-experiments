"""生成实验三简版报告 PDF（含三个正式版本与未采用尝试）。"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from data import FIG, OUTPUT, ROOT


FONT_NAME = "STSong-Light"
for font_path in (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
):
    if Path(font_path).is_file():
        try:
            pdfmetrics.registerFont(TTFont("ReportUnicode", font_path))
            FONT_NAME = "ReportUnicode"
            break
        except Exception:
            pass
else:
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))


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


def P(text: str, style) -> Paragraph:
    return Paragraph(text, style)


def style_table(rows: list[list], widths: list[float], font_size: float = 9) -> Table:
    table = Table(rows, colWidths=widths)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), FONT_NAME),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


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
    reports = model_data["classification_report"]
    names = ["airplane", "automobile", "bird", "cat", "deer",
             "dog", "frog", "horse", "ship", "truck"]

    styles = getSampleStyleSheet()
    title = ParagraphStyle("title", parent=styles["Title"], fontName=FONT_NAME,
                           fontSize=17, leading=24, spaceAfter=8)
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName=FONT_NAME,
                        fontSize=13, leading=18, spaceBefore=12, spaceAfter=6,
                        textColor=colors.HexColor("#1a1a1a"))
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName=FONT_NAME,
                        fontSize=11, leading=15, spaceBefore=8, spaceAfter=4)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontName=FONT_NAME,
                          fontSize=9.5, leading=14.5, spaceAfter=5)
    caption = ParagraphStyle("caption", parent=body, fontSize=8.5, leading=11,
                             alignment=1, textColor=colors.HexColor("#555555"))
    mono = ParagraphStyle("mono", parent=body, fontName=FONT_NAME,
                          fontSize=8.5, leading=12, backColor=colors.HexColor("#f5f5f5"),
                          borderPadding=5, spaceAfter=5)

    doc = SimpleDocTemplate(
        str(ROOT / "results" / "long-tail-image-classification-report.pdf"),
        pagesize=A4,
        leftMargin=2.0 * cm, rightMargin=2.0 * cm,
        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="长尾图像分类实验报告",
    )
    story = []
    story.append(P("长尾图像分类实验报告", title))
    story.append(P("任务：根据单张 32×32 RGB 图像预测类别（0–9），评分指标为 Macro-F1", caption))
    story.append(Spacer(1, 8))

    story.append(P("一、问题与数据分析", h1))
    story.append(P(
        "本任务是一个 10 类小样本图像分类问题，类别与 CIFAR-10 一致：airplane、automobile、bird、"
        "cat、deer、dog、frog、horse、ship、truck。训练集 378 张、测试集 378 张，测试集类别比例与"
        "训练集相同。评价指标 Macro-F1 是 10 个类别 F1 的算术平均，因此少数类同样重要，模型不能只"
        "优化数量多的类别。", body))
    story.append(P(
        "从图 1 可见训练集呈明显长尾分布：automobile 有 100 张，ship 75 张，而 horse 只有 8 张、"
        "cat 只有 10 张。图 2、图 3 显示部分类别外观相近（如 cat/deer/dog，automobile/truck），"
        "这会带来混淆。数据规模小、类不平衡、类间相似，是本次任务的主要难点。", body))

    for img, cap in [
        ("class_distribution.png", "图 1 训练集类别分布（长尾分布）"),
        ("class_samples.png", "图 2 每类示例图像"),
        ("mean_images.png", "图 3 每类平均图"),
    ]:
        story.append(Image(str(figure_path(img)), width=14.5 * cm, height=7.8 * cm))
        story.append(P(cap, caption))
        story.append(Spacer(1, 6))

    story.append(P("二、初版算法思路", h1))
    story.append(P(
        "初版选择从零训练一个自定义轻量 CNN，而不是直接使用大型预训练网络，理由是小样本下浅层结构"
        "更容易控制过拟合。网络由 4 个卷积块组成，每个块包含两组 Conv3×3→BatchNorm→ReLU，随后接"
        "2×2 MaxPool，通道数依次为 32、64、128、256；最后用全局平均池化把特征图压缩为 256 维向量，"
        "经过 Dropout(0.4) 后由全连接层输出 10 类。损失使用类别加权交叉熵，给少数类更高权重；优化器"
        "AdamW（lr=1e-3，wd=1e-4），余弦退火训练 40 轮，按验证集 Macro-F1 早停。", body))
    story.append(P(
        "评估采用分层 5 折交叉验证、每折 3 个随机 seed 平均。初版 OOF Macro-F1 = 0.4125，"
        "OOF Accuracy = 0.5265。从图 4 混淆矩阵看，模型对 automobile、ship 等大类识别尚可，"
        "但对 horse、cat 等少数类几乎无法区分。", body))
    story.append(Image(str(figure_path("confusion_matrix_CustomCNN.png")), width=12.5 * cm, height=10.5 * cm))
    story.append(P("图 4 初版自定义 CNN 的 OOF 混淆矩阵", caption))
    story.append(Spacer(1, 6))

    story.append(P("三、正式版本与改进", h1))
    story.append(P("正式路线只记录带来提升并进入后续开发的三个版本；未采用尝试单列。", body))
    for v in version_data["versions"]:
        story.append(P(f"{v['version']}：{v['name']}", h2))
        story.append(P(f"<b>改进项：</b>{v['improvement']}", body))
        story.append(P(f"<b>设计说明：</b>{v['idea']}", body))
        story.append(P(
            f"<b>精度：</b>OOF Macro-F1 = {v['oof_macro_f1']:.4f}，OOF Accuracy = "
            f"{v['oof_accuracy']:.4f}（折间 F1 {v['mean_fold_f1']:.4f} ± "
            f"{v['std_fold_f1']:.4f}）。", body))

    story.append(P("正式版本结果汇总", h2))
    rows = [["版本", "模型/方案", "OOF Macro-F1", "OOF Accuracy", "折间 F1 均值 ± 标准差"]]
    for v in version_data["versions"]:
        rows.append([v["version"], v["name"], f"{v['oof_macro_f1']:.4f}",
                     f"{v['oof_accuracy']:.4f}",
                     f"{v['mean_fold_f1']:.4f} ± {v['std_fold_f1']:.4f}"])
    story.append(style_table(rows, [1.2 * cm, 7.2 * cm, 2.4 * cm, 2.4 * cm, 4.0 * cm], 8))
    story.append(Spacer(1, 6))

    story.append(P("尝试但未采用的改进", h2))
    rows = [["方案", "OOF Macro-F1", "结论"]]
    for a in version_data["failed_or_unused_attempts"]:
        rows.append([a["name"], f"{a['oof_macro_f1']:.4f}", a["note"]])
    story.append(style_table(rows, [6.0 * cm, 2.4 * cm, 8.6 * cm], 8))
    story.append(Spacer(1, 6))

    story.append(P("四、最终模型设计细节", h1))
    story.append(P(
        "最终模型采用 CIFAR-10 预训练 RepVGG-A0，冻结浅层并微调高层：", body))
    story.append(P(
        "Backbone：加载 chenyaofo/pytorch-cifar-models 的 cifar10_repvgg_a0 权重；冻结 stage0、"
        "stage1、stage2，只更新 stage3、stage4 与 linear 分类头。", mono))
    story.append(P(
        "分层学习率：stage3=1e-5，stage4=5e-5，分类头=1e-4；AdamW weight_decay=1e-2。", mono))
    story.append(P(
        "训练：类别加权交叉熵 + label smoothing 0.1；RandomCrop(32, padding=4) 与水平翻转；"
        "只训练 2 epochs，每折使用 seed 0、1、2 并平均概率。", mono))
    story.append(P(
        "评估与预测：分层 5 折形成 OOF；测试时对原图与水平翻转图求 logits 平均并取 argmax。", mono))
    story.append(P(
        "冻结 ResNet18 上的 TTA、水平翻转特征增强、layer4 微调以及 CIFAR-10 少数类补充均未超过"
        "各自正式基线，因此仅保留为未采用尝试，不占用 V1 至 V3 的版本编号。", body))

    story.append(P("五、模型对比与逐类分析", h1))
    story.append(Image(str(figure_path("cv_comparison.png")), width=14.5 * cm, height=7.8 * cm))
    story.append(P("图 5 三个模型 5 折交叉验证 Macro-F1 对比", caption))
    story.append(Spacer(1, 6))
    story.append(Image(str(figure_path("per_class_f1.png")), width=15.2 * cm, height=7.8 * cm))
    story.append(P("图 6 三个模型逐类 F1 对比（OOF）", caption))
    story.append(Spacer(1, 6))

    story.append(P("V1 最优 ResNet18 逐类指标（用于模型筛选）", h2))
    r18 = reports["ResNet18"]
    rows = [["类别", "名称", "Precision", "Recall", "F1", "Support"]]
    for c in range(10):
        e = r18[str(c)]
        rows.append([str(c), names[c], f"{e['precision']:.3f}", f"{e['recall']:.3f}",
                     f"{e['f1-score']:.3f}", str(int(e['support']))])
    story.append(style_table(rows, [1.8 * cm, 3.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.0 * cm], 8))
    story.append(Spacer(1, 6))
    story.append(Image(str(figure_path("confusion_matrix_ResNet18.png")), width=12.5 * cm, height=10.5 * cm))
    story.append(P("图 7 ResNet18 迁移学习 OOF 混淆矩阵", caption))
    story.append(Spacer(1, 6))

    story.append(P("六、最终提交", h1))
    story.append(P(
        "按以上 V3 配置，在全部 378 张训练图上分别用 seed 0、1、2 微调 2 epochs，对 378 张测试图"
        "使用水平翻转 TTA 并平均概率，再取 argmax 生成 sample_submission.csv 格式的提交文件。", body))
    pred_dist = {0: 43, 1: 75, 2: 40, 3: 20, 4: 28, 5: 29, 6: 32, 7: 9, 8: 64, 9: 38}
    train_dist = {0: 56, 1: 100, 2: 42, 3: 10, 4: 24, 5: 13, 6: 18, 7: 8, 8: 75, 9: 32}
    rows = [["类别"] + [f"c{c}" for c in range(10)]]
    rows.append(["训练集数量"] + [str(train_dist[c]) for c in range(10)])
    rows.append(["测试集预测数量"] + [str(pred_dist[c]) for c in range(10)])
    story.append(style_table(rows, [2.8 * cm] + [1.35 * cm] * 10, 7.5))
    story.append(Spacer(1, 6))
    story.append(P(
        "测试集预测分布与训练集不同；预测数量只用于一致性检查，不能替代真实测试 Macro-F1，"
        "尤其是 dog、frog 预测数高于训练集数量，提示仍存在跨类误报风险。", body))

    story.append(P("七、结论", h1))
    story.append(P(
        "实验按 V1 三模型比较 → V2 冻结 ResNet18 优化 → V3 RepVGG-A0 微调与 TTA 三个正式版本推进，"
        "OOF Macro-F1 分别为 0.4893、0.4925 和 0.6602。DenseNet121、TTA 叠加在冻结 ResNet18 上、"
        "layer4 微调与少数类补充都属于未采用尝试，没有带来提升，因此不单独编为版本。最终结果表明，"
        "同域预训练加受控的部分层微调，显著优于只调整冻结特征分类头。", body))

    doc.build(story)
    print("PDF saved:", ROOT / "results" / "long-tail-image-classification-report.pdf")


if __name__ == "__main__":
    main()
