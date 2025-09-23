from typing import Optional, List
from pathlib import Path
import tempfile

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from excel_batch_parser import ExcelBatchResumeParser


app = FastAPI(title="Resume Batch Parser API", version="1.0.0")

app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


@app.get("/health")
async def health():
	return {"status": "ok"}


class ExcelParseSummary(BaseModel):
	processing_summary: dict
	top_skills: List[dict]
	unique_companies: int
	unique_positions: int


class ExcelParseResponse(BaseModel):
	results: List[dict]
	summary: ExcelParseSummary


@app.post("/parse-excel", response_model=ExcelParseResponse)
async def parse_excel(
	excel: UploadFile = File(..., description="Excel file containing a resume_link column"),
	link_column: str = Form("resume_link"),
	model: str = Form("openai"),
	api_key: Optional[str] = Form(None),
	concurrency: int = Form(5),
):
	# Save to temp and run batch using environment or provided keys
	temp_dir: Optional[tempfile.TemporaryDirectory] = None
	try:
		temp_dir = tempfile.TemporaryDirectory()
		dst = Path(temp_dir.name) / excel.filename
		dst.write_bytes(await excel.read())

		excel_parser = ExcelBatchResumeParser(model_type=model, api_key=api_key, link_column=link_column)
		links = excel_parser.read_links_from_excel(str(dst))

		from concurrent.futures import ThreadPoolExecutor, as_completed
		results: List[dict] = []
		with ThreadPoolExecutor(max_workers=concurrency) as pool:
			futures = [pool.submit(excel_parser._process_single_link, link) for link in links]
			for fut in as_completed(futures):
				res = fut.result()
				if res:
					# Find the corresponding Excel row data for this link
					excel_row_data = None
					for row in excel_parser.excel_data:
						if str(row.get(link_column, '')) == res['link']:
							excel_row_data = row
							break
					
					# Add Excel row data to the result
					res['excel_row_data'] = excel_row_data
					results.append(res)

		excel_parser.results = results
		excel_parser._process_failed_links()
		summary_dict = excel_parser.generate_summary_report()

		# API only handles parsing - data storage is handled by frontend

		return ExcelParseResponse(
			results=excel_parser.results,
			summary=ExcelParseSummary(**summary_dict)
		)
	finally:
		if temp_dir is not None:
			temp_dir.cleanup()






