"""FinSentinel: private, in-memory PDF export of a completed diagnosis."""
from datetime import datetime, timezone
from io import BytesIO
from xml.sax.saxutils import escape
import math

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Flowable
)

NAVY = colors.HexColor("#102338")
TEAL = colors.HexColor("#087F74")
RED = colors.HexColor("#C74444")
MUTED = colors.HexColor("#52677D")
PALE = colors.HexColor("#F4F7FB")
BORDER = colors.HexColor("#DCE5EF")


def _safe(value):
    # Built-in PDF fonts cover French/Western European characters.
    return escape(str(value).encode("cp1252", errors="replace").decode("cp1252"))


def _num(value, digits=2):
    try:
        value = float(value)
        if not math.isfinite(value):
            return "N/D"
        return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")
    except (TypeError, ValueError):
        return "N/D"


class RiskBar(Flowable):
    def __init__(self, probability, alert):
        super().__init__()
        self.probability = float(probability)
        self.alert = bool(alert)
        self.height = 37
        self.width = 490

    def wrap(self, availWidth, availHeight):
        self.width = availWidth
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.setFillColor(BORDER)
        c.roundRect(0, 18, self.width, 10, 5, fill=1, stroke=0)
        w = self.width * min(1, max(0, self.probability))
        if w > 0:
            c.setFillColor(RED if self.alert else TEAL)
            c.rect(0, 18, w, 10, fill=1, stroke=0)
        c.setFont("Helvetica", 8)
        c.setFillColor(MUTED)
        c.drawString(0, 4, "0 %")
        c.drawRightString(self.width, 4, "100 %")


def build_diagnostic_pdf(*, company, model, raw_score, probability, alert,
                         altman, zone, ratios, details, actions,
                         reference_shap, financials=None, financial_alerts=(),
                         unusual=(), unit="Unité de saisie"):
    """Return PDF bytes; no data is written to disk or sent to external services.

    ratios: DataFrame with Variable, Indicateur, Valeur.
    details: SHAP contributions in points of the uncalibrated score.
    actions: investigation plan from the existing rule engine.
    """
    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=46,
        rightMargin=46, topMargin=72, bottomMargin=56,
        title="FinSentinel AI - Rapport de diagnostic financier",
        author="FinSentinel AI")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="FSKicker", fontName="Helvetica-Bold",
        fontSize=9, leading=12, textColor=TEAL, spaceAfter=6))
    styles.add(ParagraphStyle(name="FSTitle", fontName="Helvetica-Bold",
        fontSize=24, leading=28, textColor=NAVY, spaceAfter=9))
    styles.add(ParagraphStyle(name="FSSection", fontName="Helvetica-Bold",
        fontSize=14, leading=19, textColor=NAVY, spaceBefore=12, spaceAfter=7,
        keepWithNext=True))
    styles.add(ParagraphStyle(name="FSBody", fontName="Helvetica",
        fontSize=10, leading=15, textColor=NAVY, spaceAfter=7))
    styles.add(ParagraphStyle(name="FSCell", fontName="Helvetica",
        fontSize=9, leading=13, textColor=NAVY, splitLongWords=True))
    styles.add(ParagraphStyle(name="FSHead", fontName="Helvetica-Bold",
        fontSize=9, leading=12, textColor=colors.white))
    styles.add(ParagraphStyle(name="FSNote", fontName="Helvetica",
        fontSize=8.5, leading=12.5, textColor=MUTED, spaceAfter=7))
    styles.add(ParagraphStyle(name="FSBig", fontName="Helvetica-Bold",
        fontSize=30, leading=34, textColor=RED if alert else TEAL, spaceAfter=3))

    story = []
    def p(value, style="FSBody"):
        return Paragraph(_safe(value), styles[style])
    def add(value, style="FSBody"):
        story.append(p(value, style))
    def table(headers, rows, widths):
        data = [[p(v, "FSHead") for v in headers]]
        data += [[p(v, "FSCell") for v in row] for row in rows]
        t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), NAVY),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, PALE]),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LINEBELOW", (0,1), (-1,-1), .35, BORDER),
            ("LEFTPADDING", (0,0), (-1,-1), 8),
            ("RIGHTPADDING", (0,0), (-1,-1), 8),
            ("TOPPADDING", (0,0), (-1,-1), 6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6)
        ]))
        story.append(t)
        story.append(Spacer(1, 8))

    add("01 / SYNTHÈSE EXÉCUTIVE", "FSKicker")
    add("Diagnostic financier", "FSTitle")
    add(str(company)[:180], "FSSection")
    add("Modèle : " + str(model) + " | Horizon : 12 mois", "FSNote")
    add(_num(probability * 100) + " %", "FSBig")
    add("Estimation calibrée expérimentale du risque de défaillance", "FSBody")
    story.append(RiskBar(probability, alert))
    add("Alerte IA : surveillance renforcée." if alert else
        "Aucune alerte au seuil expérimental. Cela ne signifie pas absence de risque.")
    table(["Indicateur", "Résultat"], [
        ("Score brut avant calibration", _num(raw_score * 100) + " %"),
        ("Altman Z'-Score", _num(altman, 4) + " | " + str(zone)),
        ("Complétude", str(len(ratios)) + " ratios renseignés"),
        ("Compatibilité historique", str(len(unusual)) + " ratios hors intervalle marginal P01-P99")
    ], [245, 245])
    if financials is not None:
        add("Situation financière (" + str(unit) + ")", "FSSection")
        table(["Indicateur", "Montant"], [
            ("Chiffre d'affaires", _num(financials.get("sales"))),
            ("EBIT", _num(financials.get("ebit"))),
            ("Résultat net", _num(financials.get("net_income"))),
            ("Trésorerie", _num(financials.get("cash"))),
            ("Capitaux propres", _num(financials.get("equity")))
        ], [245, 245])
        add("Signaux financiers indépendants : " +
            (" ".join(financial_alerts) if financial_alerts else
             "Aucun signal détecté par les règles simples utilisées."), "FSNote")
    else:
        add("Mode ratios directs : états financiers et alertes de trésorerie non disponibles.", "FSNote")
    if unusual:
        add("Ratios inhabituels : " + ", ".join(map(str, unusual)), "FSNote")

    story.append(PageBreak())
    add("02 / INTELLIGENCE EXPLICABLE", "FSKicker")
    add("Facteurs et investigations", "FSTitle")
    add("Référence SHAP : " + _num(reference_shap * 100) +
        " %. Les contributions s'appliquent au score brut, avant calibration. Elles ne sont pas causales.")
    strongest = details.assign(_abs=details["Contribution_points"].abs()).nlargest(8, "_abs")
    table(["Facteur", "Contribution (pts)", "Sens"], [
        (r["Indicateur"], _num(r["Contribution_points"], 3),
         "Aggravant" if r["Contribution_points"] > 0 else
         "Protecteur" if r["Contribution_points"] < 0 else "Neutre")
        for _, r in strongest.iterrows()
    ], [285, 100, 105])
    add("Plan d'investigation financière", "FSSection")
    if actions.empty:
        add("Aucune piste issue des contributions positives retenues. Une revue humaine reste nécessaire.")
    else:
        for _, row in actions.iterrows():
            add(str(row["Priorite"]) + ". " + str(row["Dimension"]) + " : " +
                str(row["Investigation"]))
    add("Les indicateurs de disponibilité peuvent influencer les prédictions indépendamment de la situation financière.", "FSNote")

    story.append(PageBreak())
    add("03 / ANNEXE FINANCIÈRE", "FSKicker")
    add("Ratios et méthodologie", "FSTitle")
    add("Valeurs selon les définitions UCI ; les proportions sont exprimées sous forme décimale.", "FSNote")
    table(["Code", "Indicateur", "Valeur"], [
        (r["Variable"], r["Indicateur"], _num(r["Valeur"], 5))
        for _, r in ratios.iterrows()
    ], [62, 330, 98])
    add("Limites d'utilisation", "FSSection")
    add("Prototype académique validé en interne sur des données historiques d'entreprises polonaises. "
        "Aucune validation externe au Maroc. Le seuil d'alerte est expérimental. "
        "Les intervalles P01-P99 sont des références marginales et non des normes financières. "
        "Le rapport ne constitue ni une certification de solvabilité, ni une recommandation de crédit ou d'investissement.")
    add("Source : UCI Polish Companies Bankruptcy Data, DOI 10.24432/C5F600. "
        "Scoring Altman Z'-Score et modèles FinSentinel préalablement entraînés.", "FSNote")

    timestamp = datetime.now(timezone.utc).strftime("%d/%m/%Y %H:%M UTC")
    def decorate(canvas, doc):
        w, h = A4
        canvas.setFillColor(NAVY)
        canvas.rect(0, h-51, w, 51, fill=1, stroke=0)
        canvas.setFillColor(TEAL)
        canvas.roundRect(46, h-37, 25, 25, 6, fill=1, stroke=0)
        canvas.setStrokeColor(colors.white)
        canvas.setLineWidth(1.3)
        path = canvas.beginPath()
        path.moveTo(51,h-27); path.lineTo(57,h-21); path.lineTo(61,h-25); path.lineTo(66,h-18)
        canvas.drawPath(path)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 13)
        canvas.drawString(81,h-25,"FinSentinel AI")
        canvas.setFont("Helvetica", 8)
        canvas.drawString(81,h-37,"FINANCIAL RISK INTELLIGENCE")
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(w-46,h-28,"RESEARCH EDITION")
        canvas.setStrokeColor(BORDER)
        canvas.line(46, 42, w-46, 42)
        canvas.setFillColor(MUTED)
        canvas.drawString(46, 29, timestamp + " | Prototype académique")
        canvas.drawRightString(w-46,29,"Page " + str(doc.page))

    document.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return buffer.getvalue()
