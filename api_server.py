from typing import Optional, List, Dict, Any
from pathlib import Path
import tempfile
import os
import json

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from excel_batch_parser import ExcelBatchResumeParser
import requests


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
	# Upsert-related optional fields
	group_id: Optional[str] = Form(None),
	job_id: Optional[str] = Form(None),
	upsert: Optional[bool] = Form(True),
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
					results.append(res)

		excel_parser.results = results
		excel_parser._process_failed_links()
		summary_dict = excel_parser.generate_summary_report()

		# Optionally upsert to GraphQL if requested and credentials exist
		upsert_results: List[Dict[str, Any]] = []
		if upsert and group_id:
			graphql_url = os.getenv("GRAPHQL_URL")
			service_jwt = os.getenv("SERVICE_JWT") or os.getenv("HASURA_ADMIN_SECRET")
			if graphql_url and service_jwt:
				try:
					# Get Excel data from the parser results
					excel_data = excel_parser.excel_data if hasattr(excel_parser, 'excel_data') else []
					
					for i, r in enumerate(excel_parser.results):
						if not r.get("data"):
							continue
						parsed = r["data"]
						resume_url = r.get("link")
						
						# Get Excel row data (name, phone, email from Excel columns)
						excel_row = excel_data[i] if i < len(excel_data) else {}
						excel_name = excel_row.get("name", "")
						excel_email = excel_row.get("email", "")
						excel_phone = excel_row.get("phone", "")
						
						# Use Excel data as primary, fallback to parsed resume data
						name = excel_name or parsed.get("name", "")
						email = excel_email or (parsed.get("contact") or {}).get("email", "")
						phone = excel_phone or (parsed.get("contact") or {}).get("phone", "")
						phone_norm = _normalize_phone(phone)
						
						# Create prospect data object (Excel data + parsed resume data)
						prospect_data = {
							**excel_row,  # All Excel columns
							"parsed_resume": parsed,  # Parsed resume data
							"resume_url": resume_url
						}
						
						prospect_id = _upsert_prospect_with_data(graphql_url, service_jwt, phone_norm, name, email, prospect_data)
						candidate_id = _upsert_hr_candidate(graphql_url, service_jwt, prospect_id, job_id, resume_url, parsed)
						upsert_results.append({
							"prospect_id": prospect_id,
							"candidate_id": candidate_id,
							"status": "upserted"
						})
				except Exception as e:
					upsert_results.append({"error": str(e)})

		return ExcelParseResponse(
			results=excel_parser.results,
			summary=ExcelParseSummary(**summary_dict)
		)
	finally:
		if temp_dir is not None:
			temp_dir.cleanup()


# ----------------- GraphQL helpers (simple requests-based) -----------------
def _graphql_request(url: str, admin_or_jwt: str, query: str, variables: Dict[str, Any]) -> Dict[str, Any]:
	headers = {
		"Content-Type": "application/json",
	}
	# Prefer Bearer JWT; fallback to Hasura admin secret header
	if admin_or_jwt and admin_or_jwt.startswith("eyJ"):
		headers["Authorization"] = f"Bearer {admin_or_jwt}"
	else:
		headers["x-hasura-admin-secret"] = admin_or_jwt
	resp = requests.post(url, headers=headers, data=json.dumps({"query": query, "variables": variables}), timeout=30)
	resp.raise_for_status()
	data = resp.json()
	if data.get("errors"):
		raise RuntimeError(str(data["errors"]))
	return data.get("data") or {}


def _normalize_phone(phone: Optional[str]) -> Optional[str]:
	if not phone:
		return None
	# Keep leading + and digits
	digits = "".join(ch for ch in str(phone) if ch.isdigit())
	if str(phone).strip().startswith("+"):
		return "+" + digits
	return digits


def _upsert_prospect(graphql_url: str, token: str, phone: Optional[str], name: Optional[str], email: Optional[str]) -> str:
	query = """
	mutation UpsertProspect($phone: String, $name: String, $email: String) {
	  insert_vocallabs_prospects_one(
	    object: { phone: $phone, name: $name, email: $email }
	    on_conflict: { constraint: vocallabs_prospects_phone_key, update_columns: [name, email] }
	  ) { id }
	}
	"""
	data = _graphql_request(graphql_url, token, query, {"phone": phone, "name": name, "email": email})
	return data["insert_vocallabs_prospects_one"]["id"]


def _upsert_prospect_with_data(graphql_url: str, token: str, phone: Optional[str], name: Optional[str], email: Optional[str], data: Dict[str, Any]) -> str:
	query = """
	mutation UpsertProspectWithData($phone: String, $name: String, $email: String, $data: jsonb) {
	  insert_vocallabs_prospects_one(
	    object: { phone: $phone, name: $name, email: $email, data: $data }
	    on_conflict: { constraint: vocallabs_prospects_phone_key, update_columns: [name, email, data] }
	  ) { id }
	}
	"""
	graphql_data = _graphql_request(graphql_url, token, query, {"phone": phone, "name": name, "email": email, "data": data})
	return graphql_data["insert_vocallabs_prospects_one"]["id"]


def _upsert_hr_candidate(graphql_url: str, token: str, prospect_id: str, job_id: str, resume_url: Optional[str], parsed: Dict[str, Any]) -> str:
	# Extract parsed data fields to match vocallabs_hr_candidate schema
	skills = parsed.get("skills", [])
	candidate_summary = parsed.get("summary", "")
	experience_in_years = parsed.get("experience", {}).get("total_years", 0)
	candidate_college = parsed.get("education", [{}])[0].get("institution", "") if parsed.get("education") else ""
	candidate_degree = parsed.get("education", [{}])[0].get("degree", "") if parsed.get("education") else ""
	professional_experience_summary = parsed.get("experience", {}).get("summary", "")
	email_id = (parsed.get("contact", {}) or {}).get("email", "")
	
	query = """
	mutation UpsertHRCandidate($prospect_id: uuid!, $job_id: uuid!, $resume_link: String, $skills: [String!], $candidate_summary: String, $experience_in_years: numeric, $candidate_college: String, $candidate_degree: String, $professional_experience_summary: String, $email_id: String) {
	  insert_vocallabs_hr_candidate_one(
	    object: { 
	      prospect_id: $prospect_id, 
	      job_id: $job_id, 
	      resume_link: $resume_link, 
	      skills: $skills,
	      candidate_summary: $candidate_summary,
	      experience_in_years: $experience_in_years,
	      candidate_college: $candidate_college,
	      candidate_degree: $candidate_degree,
	      professional_experience_summary: $professional_experience_summary,
	      email_id: $email_id,
	      is_parsed: true,
	      hiring_status: "not_ranked"
	    }
	    on_conflict: { constraint: vocallabs_hr_candidate_prospect_job_key, update_columns: [resume_link, skills, candidate_summary, experience_in_years, candidate_college, candidate_degree, professional_experience_summary, email_id, is_parsed] }
	  ) { id }
	}
	"""
	variables = {
		"prospect_id": prospect_id, 
		"job_id": job_id, 
		"resume_link": resume_url,
		"skills": skills,
		"candidate_summary": candidate_summary,
		"experience_in_years": experience_in_years,
		"candidate_college": candidate_college,
		"candidate_degree": candidate_degree,
		"professional_experience_summary": professional_experience_summary,
		"email_id": email_id
	}
	data = _graphql_request(graphql_url, token, query, variables)
	return data["insert_vocallabs_hr_candidate_one"]["id"]


