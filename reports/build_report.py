"""Build the assignment PDF and figures from run evidence."""

import argparse
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


NAVY = "#172944"
TEAL = "#116969"
GOLD = "#D99836"
TEXT = "#263B51"
REPO = "https://github.com/ashishthakur08/mini-production-ml-system"
KAGGLE = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
MIRROR = "https://www.tensorflow.org/tutorials/structured_data/imbalanced_data"
WIDTH = A4[0] - 88
PLOT_WIDTH = 7.0
LATENCY_HEIGHT = 2.55
PR_HEIGHT = 2.70
CONFUSION_HEIGHT = 2.02
DRIFT_HEIGHT = 2.25
STYLES = {
    "eyebrow": ParagraphStyle("eyebrow", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=colors.HexColor(TEAL), spaceAfter=12),
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=31, leading=35, textColor=colors.HexColor(NAVY), spaceAfter=16),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=23, leading=27, textColor=colors.HexColor(NAVY), spaceAfter=14),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=colors.HexColor(TEAL), spaceBefore=9, spaceAfter=5),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=16.5, textColor=colors.HexColor(TEXT), spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=9.6, leading=13.5, textColor=colors.HexColor(TEXT)),
    "head": ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=8.7, leading=11, textColor=colors.white),
    "caption": ParagraphStyle("caption", fontName="Helvetica", fontSize=8.5, leading=12, alignment=TA_CENTER, textColor=colors.HexColor(TEXT), spaceAfter=6),
}


def p(text, style="body"):
    return Paragraph(text, STYLES[style])


def link(url, label=None):
    return f'<link href="{url}" color="{TEAL}"><u>{escape(label or url)}</u></link>'


def grid(header, rows, weights=None):
    contents = [[p(label, "head") for label in header]] + [[p(escape(str(value)), "cell") for value in row] for row in rows]
    weights = weights or [1] * len(header)
    sizes = [WIDTH * value / sum(weights) for value in weights]
    tbl = Table(contents, colWidths=sizes, repeatRows=1, hAlign="LEFT")
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EEF4F7"), colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return tbl


def save_plot(fig, directory, filename):
    fig.savefig(directory / filename, dpi=220, facecolor="white")
    plt.close(fig)


def picture(directory, filename, height):
    return Image(str(directory / filename), width=WIDTH, height=WIDTH * height / PLOT_WIDTH)


def legend_above(ax, columns):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0,
              frameon=False, ncols=columns)


def figures(results, timing, curves, shift, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT})
    fig, ax = plt.subplots(figsize=(7.0, 2.0), layout="constrained")
    series = [results[name]["modelled_cost_eur"] for name in ("no_review", "primary", "fallback")]
    bars = ax.barh(["No-review baseline", "Boosted trees", "Logistic regression"], series, color=[NAVY, GOLD, TEAL])
    ax.bar_label(bars, labels=[f"{n:,.0f}" for n in series], padding=4)
    ax.invert_yaxis()
    ax.set_xlim(0, max(series) * 1.16)
    ax.set_xlabel("Modelled cost on the same test transactions (EUR)")
    for edge in ("top", "right", "left"):
        ax.spines[edge].set_visible(False)
    save_plot(fig, directory, "test_cost.png")

    fig, ax = plt.subplots(figsize=(PLOT_WIDTH, LATENCY_HEIGHT), layout="constrained")
    for i, scenario in enumerate(timing):
        values = scenario["successful_client_latency_ms"]
        bar = ax.bar(
            [number + i * 0.32 for number in range(3)], [values[key] for key in ("p50", "p95", "p99")],
            width=0.30, label=f'{scenario["clients"]} client' + ("s" if scenario["clients"] > 1 else ""),
            color=[TEAL, GOLD][i],
        )
        ax.bar_label(bar, fmt="%.1f", padding=3)
    ax.axhline(50, color=NAVY, linewidth=1, linestyle="--", label="50 ms target")
    ax.set_xticks([0.16, 1.16, 2.16], ["p50", "p95", "p99"])
    ax.set_ylabel("Client latency (ms)")
    ax.set_ylim(0, max(62, max(s["successful_client_latency_ms"]["p99"] for s in timing) * 1.2))
    legend_above(ax, 3)
    for edge in ("right", "top"):
        ax.spines[edge].set_visible(False)
    save_plot(fig, directory, "api_latency.png")

    fig, ax = plt.subplots(figsize=(PLOT_WIDTH, PR_HEIGHT), layout="constrained")
    compared = (("primary", "Boosted trees", GOLD), ("fallback", "Logistic regression", TEAL))
    for tier, label, color in compared:
        curve = curves[tier]
        holdout = results[tier]
        ax.step(curve["recall"][::-1], curve["precision"][::-1], where="pre", color=color,
                linewidth=1.8, label=f'{label} (AP {holdout["average_precision"]:.3f})')
        ax.scatter(holdout["recall"], holdout["precision"], s=42, color=color, zorder=3,
                   edgecolors=NAVY, linewidths=.8)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.06), xlabel="Recall", ylabel="Precision")
    ax.grid(alpha=.18)
    ax.spines[["right", "top"]].set_visible(False)
    legend_above(ax, 2)
    save_plot(fig, directory, "precision_recall.png")

    fig, axes = plt.subplots(1, 2, figsize=(PLOT_WIDTH, CONFUSION_HEIGHT), layout="constrained")
    for ax, (tier, label, _) in zip(axes, compared, strict=True):
        holdout = results[tier]
        counts = np.array([[holdout["tn"], holdout["fp"]], [holdout["fn"], holdout["tp"]]])
        shares = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (row, col), count in np.ndenumerate(counts):
            ax.text(col, row, f"{count:,}", ha="center", va="center", fontweight="bold",
                    color="white" if shares[row, col] >= .60 else NAVY)
        ax.set_title(label, fontsize=10)
        ax.set_xticks([0, 1], ["Pass", "Review"])
        ax.set_yticks([0, 1], ["Legitimate", "Fraud"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    save_plot(fig, directory, "confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(PLOT_WIDTH, DRIFT_HEIGHT), layout="constrained")
    labels = ("V4", "V14", "Amount", "Model score")
    locations = np.arange(len(labels))
    peak = 0.20
    for offset, key, label, color in (
        (-.17, "future_window", "Natural test window", TEAL),
        (.17, "injected_faults", "Injected stress", GOLD),
    ):
        values = [shift[key][feature]["psi"] for feature in labels]
        peak = max(peak, *values)
        bars = ax.bar(locations + offset, values, width=.32, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.axhline(.20, color=NAVY, linewidth=1, linestyle="--", label="0.20 reference")
    ax.set_xticks(locations, labels)
    ax.set(ylabel="Population Stability Index", ylim=(0, peak * 1.18))
    ax.spines[["right", "top"]].set_visible(False)
    legend_above(ax, 3)
    save_plot(fig, directory, "drift_comparison.png")


def chronological_flow(windows):
    drawing = Drawing(WIDTH, 57)
    accent = colors.HexColor(TEAL)
    ink = colors.HexColor(NAVY)
    pale = colors.HexColor("#EEF4F7")
    width, step = 86, 105
    for i, (name, window) in enumerate(windows.items()):
        x = i * step
        drawing.add(Rect(x, 7, width, 36, rx=5, ry=5, fillColor=pale, strokeColor=accent))
        drawing.add(String(x + width / 2, 28, name.title(), textAnchor="middle",
                           fontName="Helvetica-Bold", fontSize=9, fillColor=ink))
        drawing.add(String(x + width / 2, 15, f'{window["rows"]:,} rows', textAnchor="middle",
                           fontName="Helvetica", fontSize=8, fillColor=ink))
        if i:
            drawing.add(Line(x - step + width, 25, x, 25, strokeColor=accent))
            drawing.add(Polygon([x, 25, x - 5, 22, x - 5, 28], fillColor=accent, strokeColor=None))
    return drawing


def architecture():
    drawing = Drawing(WIDTH, 135)
    ink = colors.HexColor(NAVY)
    pale = colors.HexColor("#EEF4F7")
    accent = colors.HexColor(TEAL)

    def box(x, y, title, detail, width=109):
        drawing.add(Rect(x, y, width, 36, rx=5, ry=5, fillColor=pale, strokeColor=accent))
        drawing.add(String(x + width / 2, y + 22, title, textAnchor="middle",
                           fontName="Helvetica-Bold", fontSize=8.9, fillColor=ink))
        drawing.add(String(x + width / 2, y + 10, detail, textAnchor="middle",
                           fontName="Helvetica", fontSize=8, fillColor=ink))

    def arrow(x1, y1, x2, y2):
        drawing.add(Line(x1, y1, x2, y2, strokeColor=accent))
        if y1 == y2:
            head = [x2, y2, x2 - 5, y2 - 3, x2 - 5, y2 + 3]
        else:
            head = [x2, y2, x2 - 3, y2 + 5, x2 + 3, y2 + 5]
        drawing.add(Polygon(head, fillColor=accent, strokeColor=None))

    box(264, 88, "Versioned artifacts", "Fit, calibrate, tune policy")
    arrow(318.5, 88, 318.5, 62)
    box(0, 26, "HTTP or CSV", "Input adapters")
    box(132, 26, "Input contract", "Common Pydantic schema")
    box(264, 26, "Shared scorer", "Primary, then logistic")
    box(396, 26, "JSON or CSV", "Decision and model tier")
    for left, right in ((109, 132), (241, 264), (373, 396)):
        arrow(left, 44, right, 44)
    drawing.add(String(0, 7, "When both models fail, HTTP returns 503 and batch exits without publishing a file.",
                       fontName="Helvetica", fontSize=8, fillColor=ink))
    return drawing


def footer(canvas, doc):
    width, height = A4
    canvas.setStrokeColor(colors.HexColor("#D1DEE5"))
    canvas.line(44, 47, width - 44, 47)
    canvas.setFillColor(colors.HexColor(TEXT))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(44, 32, "ML Model Engineering  |  BITS Pilani WILP")
    canvas.drawRightString(width - 44, 32, str(doc.page))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = Path("reports")
    evidence = json.loads((reports / "training_evidence.json").read_text())
    timing = json.loads((reports / "http_benchmark.json").read_text())["scenarios"]
    batch = json.loads((reports / "batch_benchmark.json").read_text())
    curves = json.loads((reports / "precision_recall_curves.json").read_text())["curves"]
    results, policies = evidence["heldout_results"], evidence["validation_policies"]
    boost, logistic = results["primary"], results["fallback"]
    cost_gap = boost["modelled_cost_eur"] - logistic["modelled_cost_eur"]
    sequential, concurrent = timing
    sequential_p99 = sequential["successful_client_latency_ms"]["p99"]
    concurrent_p99 = concurrent["successful_client_latency_ms"]["p99"]
    target_result = "stayed within" if concurrent_p99 <= 50 else "exceeded"
    throughput_change = (
        "fell" if concurrent["successful_requests_per_second"] < sequential["successful_requests_per_second"]
        else "rose"
    )
    figure_dir = reports / "figures"
    figures(results, timing, curves, evidence["shift"], figure_dir)
    audit = evidence["data_audit"]
    future = evidence["shift"]["future_window"]
    stress = evidence["shift"]["injected_faults"]
    alert_count = sum(record["psi"] >= .2 for name, record in future.items()
                      if name != "Model score" and record["psi"] is not None)
    story = []
    add = story.extend

    add([
        p("BITS PILANI WILP  /  ML MODEL ENGINEERING", "eyebrow"),
        p("Credit-card fraud scoring under a review budget", "title"),
        p("Mini production ML system  |  Financial Transaction Fraud Detection"),
        grid(["Student", "Student ID", "Assessment"], [["Ashish Thakur", "2025EM1200029", "Graded Assignment 1"]]),
        Spacer(1, 14),
        p("Public code repository", "h2"), p(link(REPO)),
        p("Executive summary", "h2"),
        p("A payment team has limited capacity to investigate alerts. This experiment asks whether a calibrated "
          "gradient booster finds economically better alerts than a logistic baseline when both use an allowance "
          "of 15 reviews per 10,000 transactions. The service exposes the two versioned models through a shared HTTP and batch scorer."),
        p(f"The verified ULB input contains <b>{audit['raw_rows']:,} transactions</b>. The final time window includes "
          f"<b>{evidence['windows']['test']['frauds']} frauds</b>. Boosting improves average precision to "
          f"<b>{boost['average_precision']:.3f}</b> from <b>{logistic['average_precision']:.3f}</b>. "
          f"The logistic policy produces the lower modeled cost, by <b>EUR {abs(cost_gap):,.2f}</b>. "
          "The size of the frauds referred matters more than the additional number caught."),
        p(f"Across 2,000 sequential and 2,000 concurrent HTTP requests on test-window inputs, "
          f"both scenarios returned a primary prediction for every request. Four-client p99 was "
          f"<b>{timing[-1]['successful_client_latency_ms']['p99']:.2f} ms</b> in the measured loopback setup."),
        p("The review allowance is applied while fitting each policy. Traffic shifts can change the rate after launch, "
          "so realized volume is a separate monitored outcome."),
        PageBreak(),
    ])

    add([
        p("01  /  PROBLEM AND DATA", "eyebrow"), p("Five chronological windows", "h1"),
        p("The input is a transaction with an anonymized feature vector, an amount in EUR and capture time. "
          "A positive target is the recorded fraud label. The output is a probability and a recommendation "
          "to pass or route the transaction for review. The system does not authorize or decline payments."),
        p(f"Input provenance. Worldline and ULB collected the data. This run used the TensorFlow mirror of the "
          f"{link(KAGGLE, 'Kaggle dataset')}. The parser verified the SHA-256, column order and positive count. "
          f"It removed {audit['removed_exact_duplicates']:,} exact duplicate rows, including "
          f"{audit['removed_duplicate_frauds']} fraud rows."),
        chronological_flow(evidence["windows"]),
        p("Figure 1. Five non-overlapping windows from earlier to later transactions.", "caption"),
        grid(["Window", "Time in seconds", "Rows", "Frauds", "Role"], [
            [name.title(), f"{row['first_time']:,.0f} to {row['last_time']:,.0f}", f"{row['rows']:,}", row["frauds"], role]
            for (name, row), role in zip(evidence["windows"].items(), [
                "Fit transforms and classifiers", "Rank candidates by average precision",
                "Fit sigmoid mapping", "Select the alert thresholds", "Measure frozen policies",
            ], strict=True)
        ], [1, 1.6, .8, .65, 2.0]),
        Spacer(1, 10),
        p("Leakage controls", "h2"),
        p("Boundaries come from cumulative row fractions of 50%, 65%, 75% and 85% after duplicate removal. "
          "All rows at a boundary timestamp remain on the earlier side. Code checks strict separation, complete "
          "coverage and both labels in every window. Elapsed time is used only for splitting because its origin "
          "is specific to this capture."),
        p("Each candidate learns median imputation and clipping limits on the fit window. Standardization is used "
          "for logistic regression. The amount receives a fixed log1p transform, while V1 through V28 retain their "
          "anonymized feature definitions. Calibration and decision thresholds use separate later windows."),
        p("Study scope. This is a retrospective analysis of a two-day transaction capture. It provides evidence "
          "for this historical period. A new chronological sample would be needed to confirm future performance."),
        PageBreak(),
    ])

    add([
        p("02  /  MODEL DEVELOPMENT", "eyebrow"), p("Rank candidates, then price the decisions", "h1"),
        p("The no-review baseline assigns every row the fit-window fraud rate. Weighted logistic regression is a "
          "trained comparator and the service fallback. Three boosting variants use the same tree configuration "
          "and compare unweighted training against positive-to-negative weights of 15:1 and 35:1."),
        grid(["Candidate", "Selection average precision", "Evaluation role"], [
            [name.replace("_", " "), f"{ap:.4f}",
             "Primary boosting experiment" if name == evidence["primary_model"] else
             "Trained comparator and fallback" if name == "logistic" else "Boosting candidate"]
            for name, ap in evidence["selection_average_precision"].items()
        ], [1.1, 1.25, 1.6]),
        Spacer(1, 10),
        p("The model selection rule chooses the highest-average-precision booster for this experiment. "
          "Logistic regression is kept separately even though it ranked first on the selection window. "
          "A sigmoid trained on a distinct calibration window maps each finalist's classifier margin to probability."),
        p("The decision rule", "h2"),
        p("<b>Cost = EUR 5 per review + amount and EUR 10 for each missed fraud.</b> The example assumes a referred "
          "fraud avoids its full modeled loss. On the policy window, the code tries thresholds at complete score ties "
          "and picks the lowest-cost rule under the review allowance. It also considers making zero alerts."),
        grid(["Frozen policy", "Probability threshold", "Alerts", "Window allowance"], [
            [label, f"{policies[key]['threshold']:.6f}", policies[key]["alerts"], policies[key]["allowed_alerts"]]
            for key, label in (("primary", "Boosted trees"), ("fallback", "Logistic regression"))
        ], [1.25, 1.1, .65, 1.0]),
        Spacer(1, 9),
        p("Average precision summarizes the quality of the ranking with rare positives. Brier loss assesses the "
          "probability estimates. The review count, precision, recall and cost describe the frozen decision rule."),
        PageBreak(),
    ])

    add([
        p("03  /  HELD-OUT RESULTS", "eyebrow"), p("Which frauds did the models catch?", "h1"),
        p(f"Both models score the same {evidence['windows']['test']['rows']:,} transactions, including "
          f"{evidence['windows']['test']['frauds']} frauds. The curves track ranking quality over all thresholds. "
          "The dots show the precision and recall at the frozen review policies."),
        picture(figure_dir, "precision_recall.png", PR_HEIGHT),
        p("Figure 2. Precision and recall on the held-out window. AP is average precision.", "caption"),
        Spacer(1, 12),
        picture(figure_dir, "confusion_matrices.png", CONFUSION_HEIGHT),
        p("Figure 3. Counts at the frozen thresholds. Shading shows the share within each actual class.", "caption"),
        p(f"Boosting caught {boost['tp']} of {evidence['windows']['test']['frauds']} frauds and referred "
          f"{boost['fp']} legitimate transactions. Logistic regression caught {logistic['tp']} frauds and "
          f"referred {logistic['fp']} legitimate transactions. The next page connects those decisions to fraud value."),
        PageBreak(),
    ])

    add([
        p("03  /  HELD-OUT RESULTS", "eyebrow"), p("Ranking and cost tell different stories", "h1"),
        grid(["Policy", "Avg. precision", "Brier loss", "Precision", "Recall", "TP / FP / FN"], [
            [label, f"{row['average_precision']:.4f}", f"{row['brier']:.6f}", f"{row['precision']:.1%}",
             f"{row['recall']:.1%}", f"{row['tp']} / {row['fp']} / {row['fn']}"]
            for label, row in (("No review", results["no_review"]), ("Boosting", boost), ("Logistic", logistic))
        ], [1.14, 1.07, 1.05, .78, .68, 1.05]),
        Spacer(1, 12),
        picture(figure_dir, "test_cost.png", 2.0),
        p("Figure 4. A common test window and the same cost assumptions for all three policies.", "caption"),
        grid(["Policy", "Reviews per 10,000", "Fraud value referred (EUR)", "Modeled cost (EUR)"], [
            [label, f"{row['reviews_per_10000']:.2f}", f"{row['fraud_value_referred_eur']:,.2f}", f"{row['modelled_cost_eur']:,.2f}"]
            for label, row in (("Boosting", boost), ("Logistic", logistic))
        ], [1, 1, 1.2, 1]),
        Spacer(1, 10),
        p(f"Boosting referred {boost['tp']} frauds compared with {logistic['tp']} for logistic regression. "
          f"The logistic policy nevertheless referred EUR {logistic['fraud_value_referred_eur'] - boost['fraud_value_referred_eur']:,.2f} "
          "more fraud value. The modeled costs also show the consequence of paying for every review."),
        p(f"The paired cost difference (boosting minus logistic) is EUR {cost_gap:,.2f}. A 400-replicate "
          f"class-stratified row bootstrap gives an exploratory 95% interval of EUR "
          f"{evidence['paired_cost_difference_interval_eur'][0]:,.0f} to "
          f"{evidence['paired_cost_difference_interval_eur'][1]:,.0f}. "
          "It includes zero and does not account for serial dependence. A production decision would also require "
          "fresh shadow traffic and validated review and loss assumptions."),
        PageBreak(),
    ])

    add([
        p("04  /  PRODUCTION SYSTEM", "eyebrow"), p("One scorer for both input paths", "h1"),
        p("Training writes independent joblib artifacts with preprocessing, the classifier, sigmoid calibration and "
          "the frozen threshold. The scorer loads them once at startup. Both serving paths call the same decision code."),
        architecture(),
        p("Figure 5. Offline artifacts feed the inference path used by both input adapters.", "caption"),
        grid(["Contract", "Behavior"], [
            ["GET /health", "Reports loaded tiers. Returns 503 when both artifacts are unavailable."],
            ["POST /predict", "Returns a score, PASS or REVIEW, tier, version and number of imputed features."],
            ["POST /predict/batch", "Returns up to 1,000 predictions. The same schema governs each transaction."],
            ["Invalid input", "400 for malformed JSON, 413 over 1 MiB and 422 for a schema violation."],
            ["Primary scoring fails", "The logistic artifact scores the same request using its own frozen policy."],
            ["Neither artifact can score", "503 with DEFER_TO_RULES. The upstream payment system owns the fallback decision."],
        ], [1.25, 3.1]),
        Spacer(1, 11),
        p("Tests cover equal-time grouping, review-budget ties, primary predictions, batch consistency, missing "
          "feature limits, malformed and oversized inputs and model failover. Logs record the request ID, "
          "route, status, elapsed time and model tier."),
        PageBreak(),
    ])

    add([
        p("05  /  PERFORMANCE EVALUATION", "eyebrow"), p("Tail latency under load", "h1"),
        p("The load generator replayed the first 2,000 test-window transactions over loopback. Each scenario used "
          "the same records and excluded warm-up requests. The Linux x86-64 host ran one Uvicorn worker with "
          "numerical library thread limits of one. The client measures the full HTTP response, including "
          "transport and response body. The 50 ms p99 target is a study assumption."),
        grid(["Clients", "p50 ms", "p95 ms", "p99 ms", "Success / total", "Success req/s"], [
            [scene["clients"], *[f"{scene['successful_client_latency_ms'][key]:.2f}" for key in ("p50", "p95", "p99")],
             f"{scene['successful_primary_predictions']:,} / {scene['requests']:,}",
             f"{scene['successful_requests_per_second']:.1f}"]
            for scene in timing
        ]),
        Spacer(1, 13),
        picture(figure_dir, "api_latency.png", LATENCY_HEIGHT),
        p("Figure 6. End-to-end client percentiles with the 50 ms target shown as a dashed line.", "caption"),
        p(f"The four-client scenario {target_result} the target. The sequential p99 was {sequential_p99:.2f} ms "
          f"and the concurrent p99 was {concurrent_p99:.2f} ms. "
          f"Measured throughput {throughput_change} with four clients. The run did not isolate the cause. "
          "Before sizing a deployment, repeat across worker counts and use a separate load generator."),
        p(f"The batch CLI scored <b>{batch['rows']:,}</b> test records in <b>{batch['seconds']:.3f} s</b> "
          f"at <b>{batch['rows_per_second']:,.0f} records/s</b>. This includes local CSV reading, schema checks, "
          "scoring and writing. API and batch results measure different interfaces."),
        PageBreak(),
    ])

    add([
        p("05  /  OPERATIONAL MONITORING", "eyebrow"), p("Detect change and respond to failure", "h1"),
        p("The drift exercise compares a deterministic sample of 5,000 fit-window rows against equal samples "
          "from the natural test window and a stress window. It computes PSI using fit-window deciles and "
          "the KS statistic on finite values. Missingness is tracked separately."),
        picture(figure_dir, "drift_comparison.png", DRIFT_HEIGHT),
        p("Figure 7. Observed drift versus injected faults. The dashed reference is PSI 0.20.", "caption"),
        p(f"The natural window has {alert_count} input features with PSI at or above 0.20. Its score PSI is "
          f"{future['Model score']['psi']:.3f}. The stress window shifts V14 by one fit-window IQR, doubles Amount "
          f"and increases V4 missingness by {stress['V4']['missing_change_pp']:.2f} percentage points. "
          f"The stress KS statistic for V14 is {stress['V14']['ks']:.3f}."),
        grid(["Monitor", "Window and trigger", "Response"], [
            ["Feature and data quality", "5,000 rows. At least three inputs with PSI above 0.20, or any field missingness up 5 pp.", "Review feature pipeline, schema and recent deployments."],
            ["Prediction and capacity", "5,000 rows. Score PSI above 0.20 or more than 15 alerts per 10,000.", "Check feature health and queue capacity before adjusting policy."],
            ["System quality", "Five minutes. p99 above 50 ms, elevated 5xx rate or both artifacts failing.", "Page the service owner, check saturation and route to upstream rules if needed."],
            ["Delayed-label performance", "Weekly when labels mature. Monitor AP, recall and cost with confirmed fraud counts.", "Review new labels and shadow-test both policies before any promotion."],
        ], [1.05, 2.0, 1.6]),
        Spacer(1, 10),
        p("These thresholds are proposed operating rules. Drift in inputs or scores is an investigation signal. "
          "A claim about changing fraud behavior requires recent labels and sufficient positive outcomes."),
        PageBreak(),
    ])

    add([
        p("06  /  CODE AND REPRODUCIBILITY", "eyebrow"), p("From verified input to reported evidence", "h1"),
        p("Public repository", "h2"), p(link(REPO)),
        grid(["Stage", "Command or evidence"], [
            ["Install", "python -m pip install -r requirements.txt"],
            ["Train and evaluate", "python -m fraud.train --dataset data/creditcard.csv"],
            ["Run interface and policy tests", "python -m unittest discover -s tests -v"],
            ["Start local serving", "python -m uvicorn fraud.serve:app --host 127.0.0.1 --port 8000"],
            ["Collect HTTP measurements", f"python -m fraud.benchmark --csv data/holdout_inputs.csv --after-time {evidence['temporal_cutoffs'][-1]:.0f} --output reports/http_benchmark.json"],
            ["Collect batch measurements", "python -m reports.record_batch"],
            ["Record PR curves", "python -m reports.record_curves --dataset data/creditcard.csv"],
            ["Build the report PDF", "python -m reports.build_report --out MLME_Assignment_2025EM1200029_Ashish_Thakur.pdf"],
        ], [1, 2.8]),
        Spacer(1, 11),
        p("Source evidence", "h2"),
        p(f"Worldline and ULB published the anonymized transactions through {link(KAGGLE, 'Kaggle')}. The recorded "
          f"run fetched the file from the mirror used in the {link(MIRROR, 'TensorFlow imbalanced-data tutorial')}. "
          f"The input SHA-256 is <font name='Courier' size='8'>{audit['sha256']}</font>."),
        p(f"Training used Python {evidence['environment']['python']}, scikit-learn "
          f"{evidence['environment']['scikit-learn']} and a fixed seed of {evidence['seed']}. "
          "The saved JSON reports contain partition counts, selection metrics, policy thresholds, test costs, "
          "drift statistics and timing. The PDF builder reads those values."),
        p("A separate checkout in a newly installed Python environment passed all seven tests and reproduced the "
          "training evidence, including the thresholds, holdout cost and drift measurements."),
        p("Limitations", "h2"),
        p("The dataset spans about 48 hours and lacks merchant and customer history. Probabilities are calibrated "
          "with only 30 frauds in the calibration window. Review costs and the assumption that a review prevents "
          "the full loss are illustrative. The measured load was local. Longer labelled windows and independent "
          "load tests are needed before adopting the policy."),
    ])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(args.out), pagesize=A4, leftMargin=44, rightMargin=44, topMargin=43, bottomMargin=62,
        title="Credit-card fraud scoring under a review budget", subject="Mini Production ML System",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    main()
