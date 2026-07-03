import fitz # pymupdf
import pandas as pd
import ollama
import json
import os
import time
from pathlib import Path

# Config
NOTICES_DIR = Path("./CLO-Notices")
LOANS_CSV = "./loans.csv" # columns: loan_id,borrower,cusip,facility,balance
OUTPUT_CSV = "./results.csv"
MODEL = "llama3.2:3b" # Ollama model name

def load_loans():
    df = pd.read_csv(LOANS_CSV)
    # Clean up: ensure strings, fill na
    for col in ['loan_id', 'borrower', 'cusip', 'facility']:
        df[col] = df[col].astype(str).fillna('')
    df['balance'] = pd.to_numeric(df['balance'], errors='coerce').fillna(0)
    return df

def extract_text(pdf_path):
    try:
        doc = fitz.open(pdf_path)
        text = "\n".join([page.get_text() for page in doc])
        doc.close()
        return text
    except Exception as e:
        return f"PDF_ERROR: {e}"

def get_candidates(text, loans_df, top_k=5):
    # Naive but fast: find loans where borrower name appears in text
    # Later you replace this with vector search on Azure
    text_lower = text.lower()
    candidates = []
    for _, row in loans_df.iterrows():
        borrower = row['borrower'].lower()
        if len(borrower) > 3 and borrower in text_lower:
            candidates.append(row.to_dict())
        if len(candidates) >= top_k:
            break

    # Fallback: if no name match, take first 5 loans. LLM can still figure it out
    if not candidates:
        candidates = loans_df.head(top_k).to_dict('records')
    return candidates[:top_k]

def llm_match(text, candidates):
    prompt = f"""You are CLO Operations at a fund admin. Match this bank notice to EXACTLY ONE loan.

Bank Notice Text:
{text[:2500]}

Candidate Loans from Alter Domus system:
{json.dumps(candidates, indent=2)}

Rules:
1. Borrower names can differ: "ACME Corp" = "Acme Corporation" = "ACME CORP (DE)"
2. Payment amounts can differ up to 1% due to fees
3. If notice is amendment/waiver, match by borrower + facility type
4. If no clear match, return loan_id="NONE" and confidence=0

Output ONLY valid JSON: {{"loan_id": "string", "confidence": 0-100, "reasoning": "max 20 words"}}
"""
    try:
        start = time.time()
        response = ollama.chat(
            model=MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            options={'temperature': 0} # deterministic
        )
        latency = round(time.time() - start, 1)
        raw = response['message']['content'].strip()
        # Handle markdown code blocks
        if raw.startswith("```json"): raw = raw[7:-3]
        elif raw.startswith("```"): raw = raw[3:-3]
        result = json.loads(raw)
        result['latency_sec'] = latency
        return result
    except Exception as e:
        return {"loan_id": "ERROR", "confidence": 0, "reasoning": str(e)[:100], "latency_sec": 0}

def main():
    loans_df = load_loans()
    print(f"Loaded {len(loans_df)} loans. Starting on {len(list(NOTICES_DIR.glob('*.pdf')))} notices...")

    results = []
    for pdf_path in NOTICES_DIR.glob("*.pdf"):
        print(f"\nProcessing {pdf_path.name}...")
        text = extract_text(pdf_path)
        if text.startswith("PDF_ERROR"):
            results.append({"file": pdf_path.name, "loan_id": "PDF_ERROR", "confidence": 0, "reasoning": text, "latency_sec": 0})
            continue

        candidates = get_candidates(text, loans_df)
        match = llm_match(text, candidates)
        match['file'] = pdf_path.name
        results.append(match)
        print(f"-> {match['loan_id']} | {match['confidence']}% | {match['reasoning']} | {match['latency_sec']}s")

    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
    print(f"\nDone. Saved to {OUTPUT_CSV}")
    print(f"Avg latency: {pd.DataFrame(results)['latency_sec'].mean():.1f}s per notice")

if __name__ == "__main__":
    main()