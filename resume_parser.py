import os
from typing import Dict, List, Optional
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
import PyPDF2
import docx
import json

# Data models for structured output
class WorkExperience(BaseModel):
    company: str = Field(description="Company name")
    position: str = Field(description="Job title/position")
    start_date: Optional[str] = Field(default=None, description="Start date")
    end_date: Optional[str] = Field(default=None, description="End date or 'Present'")
    description: List[str] = Field(description="List of job responsibilities/achievements")

class Education(BaseModel):
    institution: str = Field(description="Educational institution name")
    degree: str = Field(description="Degree type and field")
    graduation_year: Optional[str] = Field(description="Graduation year")
    gpa: Optional[str] = Field(description="GPA if mentioned")

class Contact(BaseModel):
    email: Optional[str] = Field(description="Email address")
    phone: Optional[str] = Field(description="Phone number")
    linkedin: Optional[str] = Field(description="LinkedIn URL")
    location: Optional[str] = Field(description="Location/Address")

class ParsedResume(BaseModel):
    name: str = Field(description="Full name of the candidate")
    contact: Contact = Field(description="Contact information")
    summary: Optional[str] = Field(description="Professional summary or objective")
    work_experience: List[WorkExperience] = Field(description="Work experience entries")
    education: List[Education] = Field(description="Education entries")
    skills: List[str] = Field(description="List of skills")
    certifications: List[str] = Field(description="List of certifications", default=[])
    languages: List[str] = Field(description="List of languages", default=[])

class ResumeParser:
    def __init__(self, model_type: str = "openai", api_key: str = None):
        """
        Initialize the resume parser with specified model.
        
        Args:
            model_type: Either "openai" or "google"
            api_key: API key for the chosen model
        """
        self.model_type = model_type
        
        if model_type == "openai":
            # Set up OpenAI
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key
            self.llm = ChatOpenAI(
                model="gpt-4",
                temperature=0,
                max_tokens=4000
            )
        elif model_type == "google":
            # Set up Google Gemini
            if api_key:
                os.environ["GOOGLE_API_KEY"] = api_key
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-pro",
                temperature=0,
                max_output_tokens=4000
            )
        else:
            raise ValueError("model_type must be either 'openai' or 'google'")
        
        # Set up output parser
        self.output_parser = PydanticOutputParser(pydantic_object=ParsedResume)
        
        # Create prompt template
        self.prompt = PromptTemplate(
            template="""You are an expert resume parser. Extract all relevant information from the following resume text and structure it according to the specified format.

Pay attention to:
- Extract complete work experience with all details
- Identify all educational qualifications
- List all technical and soft skills mentioned
- Capture contact information accurately
- Include any certifications or languages mentioned

Resume text:
{resume_text}

{format_instructions}

Please provide a complete and accurate extraction in the specified JSON format.""",
            input_variables=["resume_text"],
            partial_variables={"format_instructions": self.output_parser.get_format_instructions()}
        )

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF resume."""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    extracted = page.extract_text() or ""
                    text += extracted + "\n"
                return text.strip()
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")

    def extract_text_from_docx(self, docx_path: str) -> str:
        """Extract text from DOCX resume."""
        try:
            doc = docx.Document(docx_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            raise Exception(f"Error reading DOCX: {str(e)}")

    def extract_text_from_txt(self, txt_path: str) -> str:
        """Extract text from TXT resume."""
        try:
            with open(txt_path, 'r', encoding='utf-8') as file:
                return file.read().strip()
        except UnicodeDecodeError:
            # Fallback: sometimes binary PDFs are mislabeled as txt; try PDF then DOCX
            try:
                return self.extract_text_from_pdf(txt_path)
            except Exception:
                pass
            try:
                return self.extract_text_from_docx(txt_path)
            except Exception:
                pass
            raise
        except Exception as e:
            raise Exception(f"Error reading TXT: {str(e)}")

    def parse_resume_text(self, resume_text: str) -> ParsedResume:
        """Parse resume text using LLM."""
        try:
            # Guard against extremely long inputs (avoid LLM context overflow)
            MAX_CHARS = 20000
            if len(resume_text or "") > MAX_CHARS:
                head = (resume_text or "")[:15000]
                tail = (resume_text or "")[-5000:]
                resume_text = head + "\n...\n" + tail
            
            # Format the prompt
            formatted_prompt = self.prompt.format(resume_text=resume_text)
            
            # Get response from LLM
            response = self.llm.invoke([HumanMessage(content=formatted_prompt)])
            
            # Parse the response
            parsed_resume = self.output_parser.parse(response.content)
            
            return parsed_resume
        except Exception as e:
            raise Exception(f"Error parsing resume: {str(e)}")

    def parse_resume_file(self, file_path: str) -> ParsedResume:
        """Parse resume from file (supports PDF, DOCX, TXT)."""
        file_extension = file_path.lower().split('.')[-1]
        
        if file_extension == 'pdf':
            resume_text = self.extract_text_from_pdf(file_path)
        elif file_extension == 'docx':
            resume_text = self.extract_text_from_docx(file_path)
        elif file_extension == 'txt':
            resume_text = self.extract_text_from_txt(file_path)
        elif file_extension == 'html':
            raise Exception("Downloaded HTML page instead of a resume. The link may be expired or require authentication.")
        elif file_extension == 'doc':
            raise Exception("Legacy .doc files are not supported by this parser. Please convert to PDF/DOCX.")
        else:
            raise ValueError("Unsupported file format. Use PDF, DOCX, or TXT.")
        
        if not resume_text or len(resume_text.strip()) < 50:
            if not resume_text or len(resume_text.strip()) == 0:
                raise Exception("Resume text is empty. Please check the file or URL.")
            else:
                print("⚠️ Warning: Resume text is very short; parsing may be incomplete.")
        
        return self.parse_resume_text(resume_text)

    def save_parsed_resume(self, parsed_resume: ParsedResume, output_path: str):
        """Save parsed resume to JSON file."""
        with open(output_path, 'w', encoding='utf-8') as file:
            json.dump(parsed_resume.dict(), file, indent=2, ensure_ascii=False)

# Usage examples
def main():
    # Example 1: Using OpenAI GPT
    print("=== Using OpenAI GPT ===")
    try:
        parser_openai = ResumeParser(model_type="openai", api_key="your-openai-api-key")
        
        # Parse from file
        resume_data = parser_openai.parse_resume_file("resume.pdf")
        print("Name:", resume_data.name)
        print("Email:", resume_data.contact.email)
        print("Skills:", resume_data.skills)
        print("Work Experience:")
        for exp in resume_data.work_experience:
            print(f"  - {exp.position} at {exp.company} ({exp.start_date} - {exp.end_date})")
        
        # Save to JSON
        parser_openai.save_parsed_resume(resume_data, "parsed_resume_openai.json")
        
    except Exception as e:
        print(f"OpenAI parsing error: {e}")

    print("\n" + "="*50 + "\n")

    # Example 2: Using Google Gemini
    print("=== Using Google Gemini ===")
    try:
        parser_google = ResumeParser(model_type="google", api_key="your-google-api-key")
        
        # Parse from text directly
        sample_resume_text = """
        John Doe
        Email: john.doe@email.com
        Phone: (555) 123-4567
        LinkedIn: linkedin.com/in/johndoe
        
        SUMMARY
        Experienced software engineer with 5+ years in full-stack development.
        
        WORK EXPERIENCE
        Senior Software Engineer - Tech Corp (2022 - Present)
        • Led development of microservices architecture
        • Improved system performance by 40%
        
        Software Engineer - StartupXYZ (2020 - 2022)
        • Developed web applications using React and Node.js
        • Collaborated with cross-functional teams
        
        EDUCATION
        Bachelor of Science in Computer Science
        University of Technology (2020)
        GPA: 3.8
        
        SKILLS
        Python, JavaScript, React, Node.js, AWS, Docker, Kubernetes
        
        CERTIFICATIONS
        AWS Certified Solutions Architect
        """
        
        resume_data = parser_google.parse_resume_text(sample_resume_text)
        print("Name:", resume_data.name)
        print("Contact:", resume_data.contact.dict())
        print("Education:")
        for edu in resume_data.education:
            print(f"  - {edu.degree} from {edu.institution}")
        
        # Save to JSON
        parser_google.save_parsed_resume(resume_data, "parsed_resume_google.json")
        
    except Exception as e:
        print(f"Google parsing error: {e}")

if __name__ == "__main__":
    main()