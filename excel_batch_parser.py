import os
import json
import time
from pathlib import Path
from typing import List, Dict, Set, Optional

# Load environment variables at the top of the script
from dotenv import load_dotenv
# Load .env from project root if present
dotenv_path = Path(__file__).resolve().parents[1] / '.env'
load_dotenv(dotenv_path=dotenv_path)

import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from llama_parse import LlamaParse

from single_file_parser import SingleResumeParser

EXCEL_STATE_FILE = "excel_processing_state.json"
EXCEL_RESULTS_FILE = "excel_batch_results.json"
EXCEL_EXPORT_FILE = "excel_parsed_resumes.xlsx"

# Read API keys from environment
ENV_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ENV_LLAMA_CLOUD_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")

class ExcelBatchResumeParser:
    def __init__(self, model_type: str = "openai", api_key: str = None, link_column: str = "resume_link"):
        # Choose API key: prefer explicit, then env
        key_to_use = api_key or ENV_OPENAI_API_KEY
        if not key_to_use and model_type == "openai":
            raise RuntimeError("OPENAI_API_KEY is not set. Provide --model openai and set OPENAI_API_KEY, or pass api_key.")
        # SingleResumeParser reads GOOGLE_API_KEY from env if model_type == 'google'
        self.parser = SingleResumeParser(model_type=model_type, api_key=key_to_use)
        self.link_column = link_column
        self.processed_links: Set[str] = set()
        self.results: List[Dict] = []
        self.failed_links: List[str] = []
        self.excel_data: List[Dict] = []  # Store Excel data for later use
        # Optional LlamaParse fallback if key present
        self.llama_parser = None
        if ENV_LLAMA_CLOUD_API_KEY:
            try:
                self.llama_parser = LlamaParse(api_key=ENV_LLAMA_CLOUD_API_KEY, result_type="text")
            except Exception as e:
                print(f"Warning: Failed to initialize LlamaParse fallback: {e}")

    def _load_state(self):
        if Path(EXCEL_STATE_FILE).exists():
            with open(EXCEL_STATE_FILE, 'r', encoding='utf-8') as f:
                state = json.load(f)
                self.processed_links = set(state.get('processed_links', []))
        if Path(EXCEL_RESULTS_FILE).exists():
            with open(EXCEL_RESULTS_FILE, 'r', encoding='utf-8') as f:
                self.results = json.load(f)

    def _save_state(self):
        with open(EXCEL_STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump({'processed_links': list(self.processed_links)}, f, indent=2)

    def _append_results(self, new_results: List[Dict]):
        self.results.extend(new_results)
        with open(EXCEL_RESULTS_FILE, 'w', encoding='utf-8', errors='replace') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

    def read_links_from_excel(self, excel_path: str) -> List[str]:
        df = pd.read_excel(excel_path)
        if self.link_column not in df.columns:
            raise ValueError(f"Column '{self.link_column}' not found in Excel.")
        
        # Store Excel data for later use
        self.excel_data = df.to_dict('records')
        
        links = df[self.link_column].dropna().astype(str).tolist()
        seen = set()
        ordered_unique = []
        for link in links:
            if link not in seen:
                seen.add(link)
                ordered_unique.append(link)
        return ordered_unique

    def _process_single_link(self, link: str) -> Optional[Dict]:
        try:
            parsed = self.parser.parse_resume(link)  # URL auto-detected
            print(f"    ✓ Parsed: {parsed.name}")
            return {
                'link': link,
                'status': 'success',
                'data': parsed.model_dump()
            }
        except Exception as e:
            print(f"    ✗ Error: {e}")
            self.failed_links.append(link)
            return None

    def _process_failed_links(self):
        if not self.failed_links:
            return

        if not self.llama_parser:
            print("No LlamaParse API key set; skipping fallback for failed links.")
            return

        print(f"\n--- Retrying {len(self.failed_links)} failed links with LlamaParse ---")
        for link in self.failed_links:
            try:
                print(f"    - Retrying: {link}")
                parsed = self.parser.parse_resume(self.llama_parser.load_data(link)[0].text)
                self.results.append({
                    'link': link,
                    'status': 'success_fallback',
                    'data': parsed.model_dump()
                })
            except Exception as e:
                print(f"    ✗ LlamaParse Error: {e}")
                self.results.append({
                    'link': link,
                    'status': 'error_fallback',
                    'error': str(e),
                    'data': None
                })

    def process_links_in_batches(self, excel_path: str, batch_size: int = 25, pause_seconds: int = 0, concurrency: int = 5):
        self._load_state()
        links = self.read_links_from_excel(excel_path)
        links_to_process = [l for l in links if l not in self.processed_links]

        if not links_to_process:
            print("No new links to process.")
            return

        batches = [links_to_process[i:i+batch_size] for i in range(0, len(links_to_process), batch_size)]
        total_batches = len(batches)
        print(f"Found {len(links)} total links, {len(links_to_process)} remaining. Processing in {total_batches} batches of {batch_size} with concurrency={concurrency}.")

        for batch_index, batch in enumerate(batches, 1):
            print(f"\n--- Processing batch {batch_index}/{total_batches} ---")
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {pool.submit(self._process_single_link, link): link for link in batch}
                for future in as_completed(futures):
                    result = future.result()
                    if result:
                        self.results.append(result)

            self._save_state()
            if pause_seconds > 0 and batch_index < total_batches:
                print("Pausing before next batch...")
                time.sleep(pause_seconds)

        self._process_failed_links()
        
        with open(EXCEL_RESULTS_FILE, 'w', encoding='utf-8', errors='replace') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

        print("\n✅ Completed processing all batches from Excel.")

    def generate_summary_report(self) -> Dict:
        if not self.results:
            return {"error": "No results to summarize"}
        total = len(self.results)
        # Count all successes, including LlamaParse
        successes = [r for r in self.results if r['status'].startswith('success') and r.get('data')]
        openai_successes = [r for r in self.results if r['status'] == 'success' and r.get('data')]
        llama_successes = [r for r in self.results if r['status'] == 'success_fallback' and r.get('data')]
        failures = total - len(successes)

        skills_freq: Dict[str, int] = {}
        companies = []
        positions = []
        for r in successes:
            data = r['data']
            for skill in data.get('skills', []):
                skills_freq[skill] = skills_freq.get(skill, 0) + 1
            for exp in data.get('work_experience', []):
                if exp.get('company'):
                    companies.append(exp['company'])
                if exp.get('position'):
                    positions.append(exp['position'])

        top_skills = sorted(
            [{'skill': k, 'frequency': v} for k, v in skills_freq.items()],
            key=lambda x: x['frequency'], reverse=True
        )[:10]

        return {
            "processing_summary": {
                "total_links": total,
                "successful_parses": len(successes),
                "openai_successes": len(openai_successes),
                "llama_successes": len(llama_successes),
                "failed_parses": failures,
                "success_rate": f"{len(successes)/total*100:.1f}%"
            },
            "top_skills": top_skills,
            "unique_companies": len(set(companies)),
            "unique_positions": len(set(positions)),
        }

    def export_to_excel(self):
        if not self.results:
            print("No results to export")
            return
        # Export all successes, including LlamaParse
        successes = [r for r in self.results if r['status'].startswith('success') and r.get('data')]
        if not successes:
            print("No successful parses to export")
            return
        rows = []
        for r in successes:
            data = r['data']
            row = {
                'name': data.get('name'),
                'email': data.get('contact', {}).get('email'),
                'phone': data.get('contact', {}).get('phone'),
                'linkedin': data.get('contact', {}).get('linkedin'),
                'location': data.get('contact', {}).get('location'),
                'summary': data.get('summary'),
                'skills': ", ".join(data.get('skills', [])),
                'certifications': ", ".join(data.get('certifications', [])),
                'work_experience': ", ".join([f"{exp.get('position', '')} at {exp.get('company', '')}" for exp in data.get('work_experience', [])]),
                'education': ", ".join([f"{edu.get('degree', '')} at {edu.get('institution', '')}" for edu in data.get('education', [])]),
            }
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_excel(EXCEL_RESULTS_FILE.replace('.json', '.xlsx'), index=False)
        print(f"📊 Excel export written to: {EXCEL_RESULTS_FILE.replace('.json', '.xlsx')}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Parse resume links from an Excel file in batches.")
    parser.add_argument("excel_path", help="Path to the Excel file containing a 'resume_link' column")
    parser.add_argument("--model", choices=["openai", "google"], default="openai")
    parser.add_argument("--link-column", default="resume_link", help="Column name containing resume links")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--pause-seconds", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=5)
    args = parser.parse_args()

    # Use provided api key via env (handled inside class) or future arg
    excel_parser = ExcelBatchResumeParser(model_type=args.model, api_key=None, link_column=args.link_column)
    excel_parser.process_links_in_batches(args.excel_path, batch_size=args.batch_size, pause_seconds=args.pause_seconds, concurrency=args.concurrency)

    summary = excel_parser.generate_summary_report()
    print("\n=== SUMMARY REPORT ===")
    print(json.dumps(summary, indent=2))

    excel_parser.export_to_excel()

    print("\nDone.")
    print(f"- Results saved to: {EXCEL_RESULTS_FILE}")
    print(f"- State saved to: {EXCEL_STATE_FILE}")
    print(f"- Excel export: {EXCEL_RESULTS_FILE.replace('.json', '.xlsx')}")

if __name__ == "__main__":
    main() 