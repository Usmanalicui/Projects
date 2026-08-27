"""Executive and technical reports generated from verified analysis artifacts."""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from config import REPORTS_DIR
from data_manager import DataManager


class ReportTools:
    def __init__(self, data_manager: DataManager):
        self.data = data_manager

    @staticmethod
    def _stamp() -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def _ensure_analysis(self) -> tuple[dict, dict, dict]:
        understanding = self.data.analysis_cache.get("understanding")
        discovery = self.data.analysis_cache.get("discovery")
        visuals = self.data.analysis_cache.get("visuals")
        if not understanding or not discovery:
            from tools.discovery_tools import DiscoveryTools
            engine = DiscoveryTools(self.data)
            understanding = engine.understand_dataset()
            discovery = engine.discover_problems()
        if not visuals:
            from tools.visualization_tools import VisualizationTools
            visuals = VisualizationTools(self.data).auto_visualize()
        return understanding, discovery, visuals

    @staticmethod
    def _finding_markdown(finding: dict) -> str:
        evidence = ", ".join(f"**{k.replace('_', ' ')}:** {v}" for k, v in finding.get("evidence", {}).items() if not isinstance(v, (dict, list)))
        recommendation = finding.get("recommendation") or "Validate this finding with the relevant business owner."
        return (
            f"### {finding.get('rank')}. {finding.get('title')}\n\n"
            f"**Severity:** {finding.get('severity', '').title()}  \n"
            f"**Confidence:** {int(float(finding.get('confidence', 0)) * 100)}%  \n"
            f"{finding.get('description')}\n\n"
            f"{evidence}\n\n"
            f"**Recommended next step:** {recommendation}\n"
        )

    def create_executive_report(self, title: str = "Automated Data Analysis Report", formats: list[str] | None = None) -> dict:
        formats = formats or ["html", "md"]
        understanding, discovery, visuals = self._ensure_analysis()
        stamp = self._stamp()
        base = Path(REPORTS_DIR) / f"executive_analysis_{stamp}"
        chart_paths = [c.get("path") for c in visuals.get("charts", []) if c.get("path")]
        findings = discovery.get("findings", [])
        roles = understanding.get("roles", {})

        summary_lines = [
            f"- **Dataset:** {understanding.get('file') or 'Active dataset'}",
            f"- **Rows:** {understanding.get('rows', 0):,}",
            f"- **Columns:** {understanding.get('columns', 0):,}",
            f"- **Likely row identifier:** {understanding.get('likely_row_identifier') or 'Not reliably detected'}",
            f"- **Likely business identifier:** {understanding.get('likely_primary_business_identifier') or 'Not reliably detected'}",
            f"- **Identifier cardinalities:** {', '.join(f"{x.get('column')}={x.get('unique_count'):,}" for x in understanding.get('identifier_summary', [])) or 'None detected'}",
            f"- **Duplicate rows:** {understanding.get('duplicate_rows', 0):,}",
            f"- **Missing cells:** {understanding.get('missing_cells_pct', 0)}%",
        ]
        md = [
            f"# {title}", "", f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "",
            "## Executive summary", "",
            "Agentic-AI inspected the dataset structure, separated identifiers and dimensions from valid measures, screened for data-quality issues, trends, segment gaps, unusual values and relationships, then ranked the strongest evidence-based findings.", "",
            *summary_lines, "", "## Top findings", "",
        ]
        if findings:
            for finding in findings:
                md.append(self._finding_markdown(finding))
        else:
            md.append("No strong automatic problem signals were found. This does not prove the dataset has no business problems; domain targets may still be required.")
        md.extend(["", "## Visual evidence", ""])
        for path in chart_paths:
            p = Path(path)
            md.extend([f"### {p.stem.replace('_', ' ').title()}", "", f"![{p.stem}](../charts/{p.name})", ""])
        md.extend([
            "## Dataset interpretation", "",
            f"- Identifiers: {', '.join(roles.get('identifier', [])) or 'None detected'}",
            f"- Dates: {', '.join(roles.get('datetime', [])) or 'None detected'}",
            f"- Categories: {', '.join(roles.get('categorical', []) + roles.get('geography', [])) or 'None detected'}",
            f"- Status/outcome fields: {', '.join(roles.get('status', [])) or 'None detected'}",
            f"- Valid numeric measures: {', '.join(roles.get('numeric_measure', []) + roles.get('currency', []) + roles.get('quantity', []) + roles.get('percentage', [])) or 'None detected'}",
            "", "## Limitations", "",
            *[f"- {item}" for item in discovery.get("limitations", [])],
            "- Automatic discovery is a screening layer. Human validation is required before operational, financial or clinical decisions.",
        ])
        markdown = "\n".join(md)
        created: list[str] = []

        if "md" in formats:
            md_path = base.with_suffix(".md"); md_path.write_text(markdown, encoding="utf-8"); created.append(str(md_path))

        if "html" in formats:
            finding_cards = []
            for finding in findings:
                evidence = "".join(f"<li><strong>{html.escape(str(k).replace('_', ' ').title())}:</strong> {html.escape(str(v))}</li>" for k, v in finding.get("evidence", {}).items() if not isinstance(v, (dict, list)))
                finding_cards.append(f"""
                <section class="finding {html.escape(finding.get('severity','low'))}">
                  <div class="rank">{finding.get('rank')}</div>
                  <div><h3>{html.escape(str(finding.get('title')))}</h3>
                  <p>{html.escape(str(finding.get('description')))}</p>
                  <p><span class="pill">{html.escape(str(finding.get('severity','')).title())}</span>
                  <span class="pill">Confidence {int(float(finding.get('confidence',0))*100)}%</span></p>
                  <ul>{evidence}</ul><p><strong>Next step:</strong> {html.escape(str(finding.get('recommendation') or 'Validate with a domain owner.'))}</p></div>
                </section>""")
            chart_html = "".join(f'<figure><img src="../charts/{Path(p).name}" alt="chart"><figcaption>{html.escape(Path(p).stem.replace("_", " ").title())}</figcaption></figure>' for p in chart_paths)
            html_doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:Inter,Segoe UI,Arial,sans-serif;background:#f5f7fb;color:#172033;margin:0}}main{{max-width:1120px;margin:32px auto;background:white;padding:42px;border-radius:18px;box-shadow:0 10px 35px #00000012}}h1{{font-size:34px;margin-bottom:6px}}h2{{margin-top:38px;border-bottom:1px solid #e7eaf0;padding-bottom:10px}}.muted{{color:#667085}}.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px}}.kpi{{background:#f7f9fc;border:1px solid #e6eaf1;padding:18px;border-radius:12px}}.kpi b{{font-size:23px;display:block;color:#2457A7}}.finding{{display:grid;grid-template-columns:50px 1fr;gap:16px;border:1px solid #e5e9f1;border-left:6px solid #667085;border-radius:12px;padding:18px;margin:16px 0}}.finding.high,.finding.critical{{border-left-color:#C63C3C}}.finding.medium{{border-left-color:#D48A00}}.rank{{font-size:26px;font-weight:700;color:#2457A7}}.pill{{display:inline-block;background:#edf2fa;border-radius:20px;padding:5px 10px;margin-right:6px;font-size:12px}}figure{{margin:28px 0}}img{{width:100%;height:auto;border:1px solid #e7eaf0;border-radius:12px}}figcaption{{color:#667085;margin-top:7px}}code{{background:#f2f4f7;padding:2px 5px;border-radius:4px}}
</style></head><body><main><h1>{html.escape(title)}</h1><p class="muted">Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
<h2>Executive summary</h2><p>Agentic-AI separated business entities, dates, categories and valid measures, then ranked evidence-based signals without claiming causality.</p>
<div class="kpis"><div class="kpi"><span>Rows</span><b>{understanding.get('rows',0):,}</b></div><div class="kpi"><span>Columns</span><b>{understanding.get('columns',0):,}</b></div><div class="kpi"><span>Business ID</span><b>{html.escape(str(understanding.get('likely_primary_business_identifier') or 'Unknown'))}</b></div><div class="kpi"><span>Findings</span><b>{len(findings)}</b></div><div class="kpi"><span>Missing cells</span><b>{understanding.get('missing_cells_pct',0)}%</b></div><div class="kpi"><span>Duplicates</span><b>{understanding.get('duplicate_rows',0):,}</b></div></div>
<h2>Top findings</h2>{''.join(finding_cards) if finding_cards else '<p>No strong automatic signals were found.</p>'}
<h2>Visual evidence</h2>{chart_html or '<p>No charts were generated.</p>'}
<h2>Limitations</h2><ul>{''.join(f'<li>{html.escape(str(x))}</li>' for x in discovery.get('limitations', []))}<li>Human validation is required before decisions.</li></ul>
</main></body></html>"""
            html_path = base.with_suffix(".html"); html_path.write_text(html_doc, encoding="utf-8"); created.append(str(html_path))

        if "docx" in formats:
            try:
                from docx import Document
                from docx.shared import Inches
                doc = Document(); doc.add_heading(title, 0); doc.add_paragraph(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                doc.add_heading("Executive summary", level=1)
                for line in summary_lines: doc.add_paragraph(line.replace("**", ""), style="List Bullet")
                doc.add_heading("Top findings", level=1)
                for finding in findings:
                    doc.add_heading(f"{finding.get('rank')}. {finding.get('title')}", level=2)
                    doc.add_paragraph(finding.get("description", "")); doc.add_paragraph(f"Severity: {finding.get('severity')} | Confidence: {int(float(finding.get('confidence',0))*100)}%")
                    doc.add_paragraph(f"Next step: {finding.get('recommendation') or 'Validate with a domain owner.'}")
                doc.add_heading("Visual evidence", level=1)
                for p in chart_paths:
                    try: doc.add_picture(p, width=Inches(6.4))
                    except Exception: pass
                docx_path = base.with_suffix(".docx"); doc.save(docx_path); created.append(str(docx_path))
            except Exception as error:
                created.append(f"DOCX skipped: {error}")

        if "pdf" in formats:
            try:
                from reportlab.lib.pagesizes import A4
                from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
                from reportlab.lib.styles import getSampleStyleSheet
                styles = getSampleStyleSheet(); pdf_path = base.with_suffix(".pdf")
                story = [Paragraph(html.escape(title), styles["Title"]), Spacer(1, 12), Paragraph("Executive summary", styles["Heading1"])]
                for line in summary_lines: story.append(Paragraph(html.escape(line.replace("**", "")), styles["BodyText"]))
                story.append(Spacer(1, 12)); story.append(Paragraph("Top findings", styles["Heading1"]))
                for finding in findings:
                    story += [Paragraph(html.escape(f"{finding.get('rank')}. {finding.get('title')}"), styles["Heading2"]), Paragraph(html.escape(finding.get("description", "")), styles["BodyText"]), Spacer(1, 8)]
                for p in chart_paths:
                    try: story += [PageBreak(), Image(p, width=500, height=300)]
                    except Exception: pass
                SimpleDocTemplate(str(pdf_path), pagesize=A4).build(story); created.append(str(pdf_path))
            except Exception as error:
                created.append(f"PDF skipped: {error}")

        result = {"status": "success", "message": "Executive report package created.", "files": created, "findings": len(findings), "charts": len(chart_paths)}
        self.data.analysis_cache["report"] = result
        return result

    def generate_report(self, title: str = "Automated Data Analysis Report", formats: list[str] | None = None) -> dict:
        return self.create_executive_report(title, formats)
