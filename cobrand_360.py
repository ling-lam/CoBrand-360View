import os
import json
import re
import time
import tkinter as tk
from tkinter import filedialog
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

import pandas as pd
import ollama
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from litellm import completion

# --- SETUP ---
script_dir = Path(os.getcwd())
load_dotenv(dotenv_path=script_dir / ".env")

BATCH_SIZE = 50          # customers per AI call — safe for token limits
MAX_RETRIES = 3          # retry attempts per batch
REQUEST_TIMEOUT = 60     # seconds before an AI call is considered hung
CACHE_FILE = script_dir / "segmentation_cache.csv"


# ─────────────────────────────────────────────
# FILE SELECTION
# ─────────────────────────────────────────────
def select_file():
    root = tk.Tk()
    root.attributes("-topmost", True)
    root.focus_force()
    root.withdraw()

    print("📂 Please select your customer data Excel file...")
    file_path = Path(filedialog.askopenfilename(
        title="Select Customer Data File",
        filetypes=[("Excel Files", "*.xlsx *.xls")],
        parent=root
    ))
    root.destroy()

    if not file_path or str(file_path) == ".":
        raise ValueError("❌ No file selected.")

    print(f"✅ File: {file_path}")
    return file_path


# ─────────────────────────────────────────────
# LLM CALL WITH TIMEOUT + SMART RETRY PROMPT
# ─────────────────────────────────────────────
def get_ai_response(prompt, retry_context=""):
    """Call Gemini with a timeout, falling back to Ollama. retry_context is
    appended on retries to guide the model toward a valid response."""
    full_prompt = prompt + retry_context

    try:
        print("⚡ Trying Gemini...")
        response = completion(
            model="gemini/gemini-3-flash-preview",
            messages=[{"role": "user", "content": full_prompt}],
            timeout=REQUEST_TIMEOUT,
        )
        return response["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"❌ Gemini failed: {e}")

    try:
        print("🧠 Falling back to Ollama...")
        response = ollama.chat(
            model="llama3:latest",
            messages=[{"role": "user", "content": full_prompt}],
        )
        return response.message.content
    except Exception as e:
        print(f"❌ Ollama failed: {e}")
        raise RuntimeError("All LLM providers failed.")


# ─────────────────────────────────────────────
# SEGMENT A SINGLE BATCH OF CUSTOMERS
# ─────────────────────────────────────────────
def segment_batch(batch_df, batch_num, total_batches):
    """Send one chunk of customers to the AI and return parsed results.
    Uses smart retry prompts and validates response length."""

    cols = [
        "Customer_ID", "Name", "Partner_Brand", "Months_Active",
        "Monthly_Spend_USD", "Primary_Spend_Category",
        "Rewards_Balance_Points", "Rewards_Redeemed_Points",
        "Last_Transaction_Days_Ago", "Missed_Payments_Last_12Mo",
        "Credit_Utilization_Pct"
    ]
    customers_json = batch_df[cols].to_dict(orient="records")
    expected = len(batch_df)

    base_prompt = f"""
You are a senior credit card data scientist at a major bank.
Analyze these {expected} cobrand credit card customers and return a JSON array only.

Customers:
{json.dumps(customers_json, indent=2)}

Return ONLY a valid JSON array with exactly {expected} objects in the same order as the input.
No extra text, no markdown, no backticks. Each object must have these exact keys:

[
  {{
    "segment": "one of: High Value, Loyal Redeemer, At Risk of Attrition, Low Engagement, Needs Activation, Rewards Optimizer",
    "risk_level": "one of: Low, Medium, High",
    "top_insight": "one sentence insight about this customer",
    "recommended_action": "one specific action the bank or partner should take"
  }}
]
"""

    retry_hints = [
        "",
        "\n\nIMPORTANT: Your previous response was not valid JSON. Return ONLY a raw JSON array starting with [ and ending with ]. No markdown, no explanation.",
        f"\n\nCRITICAL: You must return exactly {expected} JSON objects in an array. No extra text whatsoever. Start your response with [ and end with ].",
    ]

    for attempt in range(MAX_RETRIES):
        try:
            raw = get_ai_response(base_prompt, retry_hints[attempt])
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if not match:
                raise ValueError("No JSON array found in response")
            results = json.loads(match.group(0))
            if len(results) != expected:
                raise ValueError(f"Expected {expected} results, got {len(results)}")
            print(f"  ✅ Batch {batch_num}/{total_batches} — {expected} customers segmented")
            return results
        except Exception as e:
            print(f"  ⚠️ Batch {batch_num} attempt {attempt + 1} failed: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2)  # brief pause before retry

    # If all retries fail, return Unknown placeholders for this batch
    print(f"  ❌ Batch {batch_num} failed after {MAX_RETRIES} attempts — filling with Unknown")
    return [{"segment": "Unknown", "risk_level": "Unknown",
             "top_insight": "", "recommended_action": ""} for _ in range(expected)]


# ─────────────────────────────────────────────
# BATCH + PARALLEL SEGMENTATION WITH CACHING
# ─────────────────────────────────────────────
def segment_all_customers(df):
    """
    1. Check cache — skip AI for already-processed customers
    2. Split remaining into chunks of BATCH_SIZE
    3. Run batches in parallel using ThreadPoolExecutor
    4. Save results to cache after each batch
    """

    # --- Load cache if it exists ---
    if CACHE_FILE.exists():
        print(f"  📦 Cache found at {CACHE_FILE.name} — loading previous results...")
        cache_df = pd.read_csv(CACHE_FILE)
        cached_ids = set(cache_df["Customer_ID"].astype(str))
        df_ids = set(df["Customer_ID"].astype(str))
        already_done = cached_ids & df_ids
        remaining_df = df[~df["Customer_ID"].astype(str).isin(already_done)].copy()
        print(f"  ✅ {len(already_done)} customers loaded from cache, {len(remaining_df)} remaining")
    else:
        cache_df = pd.DataFrame()
        remaining_df = df.copy()
        print(f"  📭 No cache found — processing all {len(remaining_df)} customers")

    if remaining_df.empty:
        print("  ✅ All customers already cached — skipping AI calls")
        return cache_df

    # --- Split into batches ---
    batches = [
        remaining_df.iloc[i:i + BATCH_SIZE]
        for i in range(0, len(remaining_df), BATCH_SIZE)
    ]
    total_batches = len(batches)
    print(f"  📦 {len(remaining_df)} customers → {total_batches} batch(es) of up to {BATCH_SIZE}")

    all_new_results = [None] * total_batches

    # --- Run batches in parallel (max 3 concurrent to avoid rate limits) ---
    with ThreadPoolExecutor(max_workers=3) as executor:
        future_to_idx = {
            executor.submit(segment_batch, batch, idx + 1, total_batches): (idx, batch)
            for idx, batch in enumerate(batches)
        }

        for future in as_completed(future_to_idx):
            idx, batch = future_to_idx[future]
            try:
                results = future.result()
                seg_df = pd.DataFrame(results).rename(columns={
                    "segment": "Segment",
                    "risk_level": "Risk_Level",
                    "top_insight": "Top_Insight",
                    "recommended_action": "Recommended_Action"
                })
                batch_with_seg = pd.concat(
                    [batch.reset_index(drop=True), seg_df], axis=1
                )
                all_new_results[idx] = batch_with_seg

                # Save incrementally to cache after each completed batch
                completed = [r for r in all_new_results if r is not None]
                updated_cache = pd.concat([cache_df] + completed, ignore_index=True)
                updated_cache.to_csv(CACHE_FILE, index=False)
                print(f"  💾 Cache updated ({len(updated_cache)} total customers saved)")

            except Exception as e:
                print(f"  ❌ Batch {idx + 1} executor error: {e}")

    # --- Combine cache + new results ---
    completed = [r for r in all_new_results if r is not None]
    final_df = pd.concat([cache_df] + completed, ignore_index=True)

    # Re-align to original df order
    final_df["Customer_ID"] = final_df["Customer_ID"].astype(str)
    df["Customer_ID"] = df["Customer_ID"].astype(str)
    final_df = df.merge(
        final_df[["Customer_ID", "Segment", "Risk_Level", "Top_Insight", "Recommended_Action"]],
        on="Customer_ID", how="left"
    )
    return final_df


# ─────────────────────────────────────────────
# EXECUTIVE SUMMARY
# ─────────────────────────────────────────────
def generate_executive_summary(df):
    # Pre-compute reusable aggregates
    high_risk_df = df[df['Risk_Level'] == 'High']
    segment_counts = df['Segment'].value_counts().to_dict()
    avg_spend = df['Monthly_Spend_USD'].mean()
    avg_utilization = df['Credit_Utilization_Pct'].mean()

    prompt = f"""
You are a VP of Data Science presenting to senior bank executives.
Write a concise executive summary (3-4 sentences) of this cobrand credit card portfolio analysis.

Portfolio Stats:
- Total Customers Analyzed: {len(df)}
- Segment Breakdown: {segment_counts}
- Average Monthly Spend: ${avg_spend:.2f}
- Average Credit Utilization: {avg_utilization:.1f}%
- High Risk Customers: {len(high_risk_df)}

Write the summary as plain text only. No bullet points, no markdown, no headers.
Be direct and business-focused as if presenting to a C-suite audience.
"""
    return get_ai_response(prompt)


# ─────────────────────────────────────────────
# BUILD EXCEL REPORT
# ─────────────────────────────────────────────
def build_excel_report(df, summary, output_path):
    wb = Workbook()

    # Pre-compute reusable subsets
    high_risk_df = df[df['Risk_Level'] == 'High']

    # --- STYLES ---
    header_fill    = PatternFill("solid", start_color="1F3864")
    subheader_fill = PatternFill("solid", start_color="2E75B6")
    high_fill      = PatternFill("solid", start_color="FFB3B3")
    medium_fill    = PatternFill("solid", start_color="FFE5B3")
    low_fill       = PatternFill("solid", start_color="B3FFB3")
    alt_fill       = PatternFill("solid", start_color="F2F7FF")
    thin           = Side(style="thin", color="CCCCCC")
    border         = Border(left=thin, right=thin, top=thin, bottom=thin)

    risk_fills = {"High": high_fill, "Medium": medium_fill, "Low": low_fill}

    def style_header(cell, size=10):
        cell.font = Font(name="Arial", bold=True, color="FFFFFF", size=size)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    def style_data(cell, row_idx, bold=False):
        cell.font = Font(name="Arial", size=9, bold=bold)
        cell.border = border
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        if row_idx % 2 == 0:
            cell.fill = alt_fill

    # ── SHEET 1: EXECUTIVE SUMMARY ──
    ws1 = wb.active
    ws1.title = "Executive Summary"
    ws1.sheet_view.showGridLines = False
    ws1.column_dimensions["A"].width = 30
    ws1.column_dimensions["B"].width = 50

    ws1["A1"] = "AI-Powered Cobrand Card Portfolio Insights"
    ws1["A1"].font = Font(name="Arial", bold=True, size=16, color="FFFFFF")
    ws1["A1"].fill = header_fill
    ws1["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws1.row_dimensions[1].height = 35
    ws1.merge_cells("A1:B1")

    ws1["A2"] = f"Generated: {datetime.now().strftime('%B %d, %Y')}"
    ws1["A2"].font = Font(name="Arial", size=10, color="FFFFFF", italic=True)
    ws1["A2"].fill = subheader_fill
    ws1["A2"].alignment = Alignment(horizontal="left", indent=1)
    ws1.merge_cells("A2:B2")

    ws1["A4"] = "Executive Summary"
    ws1["A4"].font = Font(name="Arial", bold=True, size=12, color="1F3864")
    ws1.merge_cells("A4:B4")

    ws1["A5"] = summary
    ws1["A5"].font = Font(name="Arial", size=10)
    ws1["A5"].alignment = Alignment(wrap_text=True, vertical="top")
    ws1.row_dimensions[5].height = 80
    ws1.merge_cells("A5:B5")

    ws1["A7"] = "Portfolio Snapshot"
    ws1["A7"].font = Font(name="Arial", bold=True, size=12, color="1F3864")
    ws1.merge_cells("A7:B7")

    snapshot = [
        ("Total Customers",       len(df)),
        ("Avg Monthly Spend",     f"${df['Monthly_Spend_USD'].mean():,.2f}"),
        ("Avg Credit Utilization",f"{df['Credit_Utilization_Pct'].mean():.1f}%"),
        ("High Risk Customers",   len(high_risk_df)),
        ("Most Common Segment",   df['Segment'].mode()[0]),
        ("Top Partner Brand",     df['Partner_Brand'].mode()[0]),
    ]

    for i, (label, value) in enumerate(snapshot):
        r = 8 + i
        ws1[f"A{r}"] = label
        ws1[f"A{r}"].font = Font(name="Arial", bold=True, size=10)
        ws1[f"B{r}"] = value
        ws1[f"B{r}"].font = Font(name="Arial", size=10)
        if i % 2 == 0:
            ws1[f"A{r}"].fill = alt_fill
            ws1[f"B{r}"].fill = alt_fill
        ws1[f"A{r}"].border = border
        ws1[f"B{r}"].border = border

    ws1["A15"] = "Segment Distribution"
    ws1["A15"].font = Font(name="Arial", bold=True, size=12, color="1F3864")
    ws1.merge_cells("A15:B15")

    for i, (seg, count) in enumerate(df['Segment'].value_counts().items()):
        r = 16 + i
        ws1[f"A{r}"] = seg
        ws1[f"A{r}"].font = Font(name="Arial", size=10)
        ws1[f"B{r}"] = count
        ws1[f"B{r}"].font = Font(name="Arial", size=10)
        if i % 2 == 0:
            ws1[f"A{r}"].fill = alt_fill
            ws1[f"B{r}"].fill = alt_fill
        ws1[f"A{r}"].border = border
        ws1[f"B{r}"].border = border

    # ── SHEET 2: CUSTOMER DETAIL ──
    ws2 = wb.create_sheet("Customer Detail")
    ws2.sheet_view.showGridLines = False

    columns = [
        "Customer_ID", "Name", "Partner_Brand", "Months_Active",
        "Monthly_Spend_USD", "Primary_Spend_Category", "Credit_Utilization_Pct",
        "Last_Transaction_Days_Ago", "Missed_Payments_Last_12Mo",
        "Segment", "Risk_Level", "Top_Insight", "Recommended_Action"
    ]
    col_widths = [12, 20, 18, 14, 18, 22, 20, 24, 26, 20, 12, 45, 45]

    for i, width in enumerate(col_widths):
        ws2.column_dimensions[chr(65 + i)].width = width

    for col_idx, col_name in enumerate(columns, 1):
        style_header(ws2.cell(row=1, column=col_idx, value=col_name.replace("_", " ")))
    ws2.row_dimensions[1].height = 30

    # Use df.values for fast iteration instead of iterrows()
    subset = df[columns].fillna("").values
    for row_idx, row_vals in enumerate(subset, 2):
        for col_idx, val in enumerate(row_vals, 1):
            col_name = columns[col_idx - 1]
            cell = ws2.cell(row=row_idx, column=col_idx, value=val)
            if col_name == "Risk_Level":
                cell.font = Font(name="Arial", size=9, bold=True)
                cell.fill = risk_fills.get(str(val), PatternFill())
                cell.border = border
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            else:
                style_data(cell, row_idx)
        ws2.row_dimensions[row_idx].height = 40

    ws2.freeze_panes = "A2"

    # ── SHEET 3: RISK SUMMARY ──
    ws3 = wb.create_sheet("Risk Summary")
    ws3.sheet_view.showGridLines = False
    for col, width in zip(["A","B","C","D"], [25, 15, 20, 20]):
        ws3.column_dimensions[col].width = width

    ws3["A1"] = "Risk & Segment Summary"
    ws3["A1"].font = Font(name="Arial", bold=True, size=14, color="FFFFFF")
    ws3["A1"].fill = header_fill
    ws3["A1"].alignment = Alignment(horizontal="left", indent=1, vertical="center")
    ws3.row_dimensions[1].height = 30
    ws3.merge_cells("A1:D1")

    for col_idx, h in enumerate(["Segment","Count","Avg Monthly Spend","Avg Utilization %"], 1):
        cell = ws3.cell(row=3, column=col_idx, value=h)
        cell.font = Font(name="Arial", bold=True, color="FFFFFF", size=10)
        cell.fill = subheader_fill
        cell.alignment = Alignment(horizontal="center")
        cell.border = border

    summary_data = df.groupby("Segment", as_index=False).agg(
        Count=("Customer_ID", "count"),
        Avg_Spend=("Monthly_Spend_USD", "mean"),
        Avg_Utilization=("Credit_Utilization_Pct", "mean")
    )

    for row_idx, row in enumerate(summary_data.itertuples(index=False), 4):
        values = [row.Segment, row.Count, f"${row.Avg_Spend:,.2f}", f"{row.Avg_Utilization:.1f}%"]
        for col_idx, val in enumerate(values, 1):
            cell = ws3.cell(row=row_idx, column=col_idx, value=val)
            cell.font = Font(name="Arial", size=10)
            cell.alignment = Alignment(horizontal="center")
            cell.border = border
            if row_idx % 2 == 0:
                cell.fill = alt_fill

    wb.save(output_path)
    print(f"✅ Excel report saved to {output_path}")


# ─────────────────────────────────────────────
# BUILD HTML REPORT
# ─────────────────────────────────────────────
def build_html_report(df, summary, output_path):
    # Pre-compute reusable subsets once
    high_risk_df   = df[df['Risk_Level'] == 'High']
    segment_counts = df['Segment'].value_counts()
    risk_counts    = df['Risk_Level'].value_counts()
    top_segment    = df['Segment'].mode()[0]
    top_brand      = df['Partner_Brand'].mode()[0]
    top_brand_short= top_brand.split()[0]
    total_customers= len(df)
    avg_spend      = int(df['Monthly_Spend_USD'].mean())
    avg_util       = f"{df['Credit_Utilization_Pct'].mean():.1f}"
    high_risk_count= len(high_risk_df)
    date_str       = datetime.now().strftime("%B %d, %Y")
    year           = datetime.now().strftime("%Y")

    # Embed customer data as JSON for modal
    customers_json_str = json.dumps(df[[
        'Customer_ID', 'Name', 'Partner_Brand', 'Segment',
        'Monthly_Spend_USD', 'Risk_Level', 'Recommended_Action', 'Top_Insight'
    ]].fillna("").to_dict(orient='records'))

    # Segment bars
    max_seg = segment_counts.max()
    seg_bars = "".join(
        f'<div class="bar-row" onclick="openModal(\'{seg} Customers\', r => r.Segment === \'{seg}\')">'
        f'<span class="bar-label">{seg}</span>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{int((count/max_seg)*100)}%"></div></div>'
        f'<span class="bar-count">{count}</span></div>'
        for seg, count in segment_counts.items()
    )

    # Risk pills
    risk_colors = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60"}
    risk_pills = "".join(
        f'<span class="risk-pill" style="background:{risk_colors.get(risk,"#999")};cursor:pointer;" '
        f'onclick="openModal(\'{risk} Risk Customers\', r => r.Risk_Level === \'{risk}\')">'
        f'{risk} Risk: {count}</span>'
        for risk, count in risk_counts.items()
    )

    # High risk table rows — all of them, no .head() limit
    top_rows = "".join(
        f"<tr><td>{row.Customer_ID}</td><td>{row.Name}</td><td>{row.Partner_Brand}</td>"
        f"<td>{row.Segment}</td><td>${row.Monthly_Spend_USD:,.2f}</td>"
        f"<td>{row.Recommended_Action}</td></tr>"
        for row in high_risk_df.itertuples(index=False)
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Cobrand Card Portfolio Insights</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: Arial, sans-serif; background: #f0f4f8; color: #1a1a2e; }}
  .header {{ background: linear-gradient(135deg, #1F3864, #2E75B6); color: white; padding: 40px 60px; }}
  .header h1 {{ font-size: 28px; margin-bottom: 6px; }}
  .header p {{ font-size: 14px; opacity: 0.8; }}
  .container {{ max-width: 1100px; margin: 30px auto; padding: 0 20px; }}
  .card {{ background: white; border-radius: 12px; padding: 28px; margin-bottom: 24px;
           box-shadow: 0 2px 12px rgba(0,0,0,0.07); }}
  .card h2 {{ font-size: 18px; color: #1F3864; margin-bottom: 16px;
              border-bottom: 2px solid #2E75B6; padding-bottom: 8px; }}
  .summary-text {{ font-size: 15px; line-height: 1.7; color: #333; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
  .stat-box {{ background: #f0f4f8; border-radius: 8px; padding: 20px; text-align: center;
               cursor: pointer; transition: transform 0.15s, box-shadow 0.15s; }}
  .stat-box:hover {{ transform: translateY(-3px); box-shadow: 0 6px 20px rgba(46,117,182,0.25); background: #e6f0fb; }}
  .stat-box .value {{ font-size: 28px; font-weight: bold; color: #2E75B6; }}
  .stat-box .label {{ font-size: 12px; color: #666; margin-top: 4px; }}
  .stat-box .hint {{ font-size: 10px; color: #2E75B6; margin-top: 6px; opacity: 0.7; }}
  .bar-row {{ display: flex; align-items: center; margin-bottom: 10px; cursor: pointer;
              border-radius: 6px; padding: 4px 6px; transition: background 0.15s; }}
  .bar-row:hover {{ background: #f0f4f8; }}
  .bar-label {{ width: 200px; font-size: 13px; color: #333; }}
  .bar-track {{ flex: 1; background: #e8eef5; border-radius: 4px; height: 20px; margin: 0 12px; }}
  .bar-fill {{ background: linear-gradient(90deg, #2E75B6, #1F3864); height: 100%; border-radius: 4px; }}
  .bar-count {{ width: 30px; font-size: 13px; font-weight: bold; color: #1F3864; }}
  .risk-pill {{ display: inline-block; color: white; padding: 6px 16px; border-radius: 20px;
                font-size: 13px; font-weight: bold; margin-right: 10px; margin-bottom: 8px;
                cursor: pointer; transition: opacity 0.15s, transform 0.15s; }}
  .risk-pill:hover {{ opacity: 0.85; transform: translateY(-1px); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #1F3864; color: white; padding: 10px 14px; text-align: left; }}
  td {{ padding: 10px 14px; border-bottom: 1px solid #e8eef5; }}
  tr:hover td {{ background: #f0f4f8; }}
  .footer {{ text-align: center; font-size: 12px; color: #999; padding: 30px; }}

  /* MODAL */
  .modal-overlay {{ display: none; position: fixed; top: 0; left: 0; width: 100%; height: 100%;
    background: rgba(0,0,0,0.55); z-index: 1000; justify-content: center;
    align-items: flex-start; padding-top: 40px; }}
  .modal-overlay.active {{ display: flex; }}
  .modal {{ background: white; border-radius: 12px; width: 92%; max-width: 1100px;
    max-height: 82vh; overflow: hidden; display: flex; flex-direction: column;
    box-shadow: 0 20px 60px rgba(0,0,0,0.3); animation: slideIn 0.2s ease; }}
  @keyframes slideIn {{ from {{ transform: translateY(-20px); opacity: 0; }}
    to {{ transform: translateY(0); opacity: 1; }} }}
  .modal-header {{ background: linear-gradient(135deg, #1F3864, #2E75B6); color: white;
    padding: 18px 24px; display: flex; justify-content: space-between; align-items: center; }}
  .modal-header h3 {{ font-size: 16px; margin: 0; }}
  .modal-header .modal-count {{ font-size: 12px; opacity: 0.8; margin-top: 3px; }}
  .modal-close {{ cursor: pointer; font-size: 22px; background: none; border: none;
    color: white; padding: 0 4px; line-height: 1; }}
  .modal-close:hover {{ opacity: 0.7; }}
  .modal-toolbar {{ padding: 14px 24px; border-bottom: 1px solid #e8eef5; background: #fafbfd; }}
  .modal-toolbar input {{ width: 100%; padding: 9px 14px; border: 1px solid #ccd;
    border-radius: 6px; font-size: 13px; outline: none; }}
  .modal-toolbar input:focus {{ border-color: #2E75B6; box-shadow: 0 0 0 2px rgba(46,117,182,0.15); }}
  .modal-body {{ overflow-y: auto; }}
  .modal-body table {{ font-size: 12px; }}
  .modal-body th {{ position: sticky; top: 0; z-index: 1; font-size: 12px; padding: 10px 14px; }}
  .modal-body td {{ padding: 9px 14px; }}
  .risk-high {{ color: #e74c3c; font-weight: bold; }}
  .risk-medium {{ color: #f39c12; font-weight: bold; }}
  .risk-low {{ color: #27ae60; font-weight: bold; }}
  .no-results {{ text-align: center; padding: 50px; color: #999; font-size: 14px; }}
</style>
</head>
<body>

<div class="header">
  <h1>🏦 Cobrand Card Portfolio Insights</h1>
  <p>AI-Generated Analytics Report &nbsp;·&nbsp; {date_str}</p>
</div>

<div class="container">

  <div class="card">
    <h2>Executive Summary</h2>
    <p class="summary-text">{summary}</p>
  </div>

  <div class="card">
    <h2>Portfolio Snapshot <span style="font-size:12px;color:#999;font-weight:normal;">— click any tile to explore customers</span></h2>
    <div class="stats-grid">
      <div class="stat-box" onclick="openModal('All Customers', () => true)">
        <div class="value">{total_customers}</div>
        <div class="label">Total Customers</div>
        <div class="hint">🔍 Click to view all</div>
      </div>
      <div class="stat-box" onclick="openModal('All Customers — Monthly Spend', () => true)">
        <div class="value">${avg_spend:,}</div>
        <div class="label">Avg Monthly Spend</div>
        <div class="hint">🔍 Click to view all</div>
      </div>
      <div class="stat-box" onclick="openModal('All Customers — Credit Utilization', () => true)">
        <div class="value">{avg_util}%</div>
        <div class="label">Avg Credit Utilization</div>
        <div class="hint">🔍 Click to view all</div>
      </div>
      <div class="stat-box" onclick="openModal('High Risk Customers', r => r.Risk_Level === 'High')">
        <div class="value">{high_risk_count}</div>
        <div class="label">High Risk Customers</div>
        <div class="hint">🔍 Click to view</div>
      </div>
      <div class="stat-box" onclick="openModal('{top_segment} Customers', r => r.Segment === '{top_segment}')">
        <div class="value" style="font-size:18px;">{top_segment}</div>
        <div class="label">Most Common Segment</div>
        <div class="hint">🔍 Click to view</div>
      </div>
      <div class="stat-box" onclick="openModal('{top_brand} Customers', r => r.Partner_Brand === '{top_brand}')">
        <div class="value">{top_brand_short}</div>
        <div class="label">Top Partner Brand</div>
        <div class="hint">🔍 Click to view</div>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>Segment Distribution <span style="font-size:12px;color:#999;font-weight:normal;">— click any bar to explore</span></h2>
    {seg_bars}
  </div>

  <div class="card">
    <h2>Risk Overview <span style="font-size:12px;color:#999;font-weight:normal;">— click any pill to explore</span></h2>
    {risk_pills}
  </div>

  <div class="card">
    <h2>High Risk Customers — Recommended Actions</h2>
    <table>
      <thead>
        <tr><th>ID</th><th>Name</th><th>Partner</th><th>Segment</th>
        <th>Monthly Spend</th><th>Recommended Action</th></tr>
      </thead>
      <tbody>{top_rows}</tbody>
    </table>
  </div>

</div>
<div class="footer">Generated by AI-Powered Card Analytics · {year}</div>

<!-- INTERACTIVE CUSTOMER MODAL -->
<div class="modal-overlay" id="modalOverlay" onclick="handleOverlayClick(event)">
  <div class="modal">
    <div class="modal-header">
      <div>
        <h3 id="modalTitle">Customer Details</h3>
        <div class="modal-count" id="modalCount"></div>
      </div>
      <button class="modal-close" onclick="closeModal()">✕</button>
    </div>
    <div class="modal-toolbar">
      <input type="text" id="modalSearch"
        placeholder="🔍 Search by name, segment, risk level, partner brand..."
        oninput="filterTable()">
    </div>
    <div class="modal-body">
      <table>
        <thead>
          <tr>
            <th>ID</th><th>Name</th><th>Partner Brand</th><th>Segment</th>
            <th>Monthly Spend</th><th>Risk Level</th><th>Top Insight</th>
            <th>Recommended Action</th>
          </tr>
        </thead>
        <tbody id="modalTableBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
  const allCustomers = {customers_json_str};
  let currentFilter = () => true;

  function openModal(title, filterFn) {{
    currentFilter = filterFn;
    document.getElementById('modalTitle').innerText = title;
    document.getElementById('modalSearch').value = '';
    renderRows(allCustomers.filter(filterFn));
    document.getElementById('modalOverlay').classList.add('active');
    document.body.style.overflow = 'hidden';
    setTimeout(() => document.getElementById('modalSearch').focus(), 200);
  }}

  function closeModal() {{
    document.getElementById('modalOverlay').classList.remove('active');
    document.body.style.overflow = '';
  }}

  function handleOverlayClick(e) {{
    if (e.target === document.getElementById('modalOverlay')) closeModal();
  }}

  function filterTable() {{
    const q = document.getElementById('modalSearch').value.toLowerCase();
    const base = allCustomers.filter(currentFilter);
    const filtered = q
      ? base.filter(r => Object.values(r).some(v => String(v).toLowerCase().includes(q)))
      : base;
    renderRows(filtered);
  }}

  function renderRows(rows) {{
    const body = document.getElementById('modalTableBody');
    document.getElementById('modalCount').innerText =
      rows.length + ' customer' + (rows.length !== 1 ? 's' : '');

    if (rows.length === 0) {{
      body.innerHTML = '<tr><td colspan="8" class="no-results">No customers match your search.</td></tr>';
      return;
    }}

    // Build HTML in one pass using array join — faster than string concatenation
    body.innerHTML = rows.map((r, i) => {{
      const riskClass = r.Risk_Level === 'High' ? 'risk-high'
                      : r.Risk_Level === 'Medium' ? 'risk-medium' : 'risk-low';
      const spend = Number(r.Monthly_Spend_USD).toLocaleString('en-US', {{
        minimumFractionDigits: 2, maximumFractionDigits: 2
      }});
      const bg = i % 2 !== 0 ? ' style="background:#f8fbff"' : '';
      return `<tr${{bg}}>
        <td>${{r.Customer_ID}}</td>
        <td><strong>${{r.Name}}</strong></td>
        <td>${{r.Partner_Brand}}</td>
        <td>${{r.Segment}}</td>
        <td>$${{spend}}</td>
        <td class="${{riskClass}}">${{r.Risk_Level}}</td>
        <td style="font-size:11px;color:#555;max-width:200px;">${{r.Top_Insight}}</td>
        <td style="font-size:11px;max-width:200px;">${{r.Recommended_Action}}</td>
      </tr>`;
    }}).join('');
  }}

  document.addEventListener('keydown', e => {{
    if (e.key === 'Escape') closeModal();
  }});
</script>

</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✅ HTML report saved to {output_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("🏦 CoBrand360: AI-Powered Card Portfolio Intelligence")
    print("=" * 55)

    # Step 1: Load data
    file_path = select_file()
    print("\n📊 STEP 1: Loading customer data...")
    df = pd.read_excel(file_path)
    print(f"✅ Loaded {len(df)} customers")
    print(f"   Columns: {df.columns.tolist()}")

    # Step 2: Batch + parallel segmentation with caching
    print(f"\n🧠 STEP 2: Segmenting customers (batch={BATCH_SIZE}, parallel, cached)...")
    t0 = time.time()
    df = segment_all_customers(df)
    elapsed = time.time() - t0
    print(f"✅ Segmentation complete in {elapsed:.1f}s")

    # Step 3: Executive summary + report building run concurrently
    print("\n📝 STEP 3: Generating executive summary & building reports in parallel...")
    excel_path = script_dir / "Card_Portfolio_Insights.xlsx"
    html_path  = script_dir / "Card_Portfolio_Insights.html"

    with ThreadPoolExecutor(max_workers=2) as executor:
        summary_future = executor.submit(generate_executive_summary, df)
        # Wait for summary before building reports (reports need it)
        summary = summary_future.result()
        print("✅ Executive summary generated")

        excel_future = executor.submit(build_excel_report, df, summary, excel_path)
        html_future  = executor.submit(build_html_report,  df, summary, html_path)

        for future in as_completed([excel_future, html_future]):
            future.result()  # raise any exceptions

    # Step 4: Console summary
    print("\n" + "=" * 55)
    print("📋 EXECUTIVE SUMMARY")
    print("=" * 55)
    print(summary)
    print("\n📊 SEGMENT BREAKDOWN")
    print(df['Segment'].value_counts().to_string())
    print("\n🚨 RISK BREAKDOWN")
    print(df['Risk_Level'].value_counts().to_string())
    print(f"\n✅ All done! Reports saved to {script_dir}")
    print("   Open Card_Portfolio_Insights.html in your browser for the full view.")

    # Offer to clear cache
    print(f"\n💾 Segmentation cache saved to {CACHE_FILE.name}")
    print("   Delete this file if you want to re-run AI segmentation from scratch.")


if __name__ == "__main__":
    main()