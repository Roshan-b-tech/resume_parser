#!/usr/bin/env python3
"""
Single Resume Parser using LangChain with OpenAI GPT or Google Gemini
Simple, standalone script for parsing one resume at a time with URL download support.
"""

import os
import json
import argparse
import requests
import tempfile
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass

# LangChain imports
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate

# Document processing
import PyPDF2
import docx

# Data validation
from pydantic import BaseModel, Field

# Data Models
class Contact(BaseModel):
    email: Optional[str] = Field(default=None, description="Email address")
    phone: Optional[str] = Field(default=None, description="Phone number")
    linkedin: Optional[str] = Field(default=None, description="LinkedIn URL")
    location: Optional[str] = Field(default=None, description="Location/Address")

class WorkExperience(BaseModel):
    company: Optional[str] = Field(default=None, description="Company name")
    position: Optional[str] = Field(default=None, description="Job title/position")
    start_date: Optional[str] = Field(default=None, description="Start date")
    end_date: Optional[str] = Field(default=None, description="End date or 'Present'")
    description: Optional[List[str]] = Field(default=None, description="List of job responsibilities")

class Education(BaseModel):
    institution: Optional[str] = Field(default=None, description="Educational institution")
    degree: Optional[str] = Field(default=None, description="Degree and field of study")
    graduation_year: Optional[str] = Field(default=None, description="Graduation year")
    gpa: Optional[str] = Field(default=None, description="GPA if mentioned")

class ParsedResume(BaseModel):
    name: Optional[str] = Field(default=None, description="Full name")
    contact: Contact = Field(description="Contact information")
    summary: Optional[str] = Field(default=None, description="Professional summary")
    work_experience: List[WorkExperience] = Field(description="Work experience")
    education: List[Education] = Field(description="Education")
    skills: List[str] = Field(description="Technical and soft skills")
    certifications: List[str] = Field(default=[], description="Certifications")

class SingleResumeParser:
    def __init__(self, model_type: str = "openai", api_key: str = None):
        """
        Initialize parser with chosen LLM.
        
        Args:
            model_type: "openai" or "google"
            api_key: API key for the model
        """
        self.model_type = model_type
        self.temp_files = []  # Track temporary files for cleanup
        
        # Set up the language model
        if model_type.lower() == "openai":
            self.llm = ChatOpenAI(
                model="gpt-4",
                temperature=0,
                max_tokens=4000,
                api_key=api_key
            )
        elif model_type.lower() == "google":
            if api_key:
                os.environ["GOOGLE_API_KEY"] = api_key
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-pro",
                temperature=0,
                max_output_tokens=4000
            )
        else:
            raise ValueError("model_type must be 'openai' or 'google'")
        
        # Set up output parser
        self.output_parser = PydanticOutputParser(pydantic_object=ParsedResume)
        
        # Create the prompt template
        self.prompt = PromptTemplate(
            template="""You are an expert HR assistant that extracts information from resumes.
            
Extract ALL relevant information from this resume and return it in the specified JSON format.

IMPORTANT INSTRUCTIONS:
- Extract the complete name (first and last name)
- Find ALL contact information (email, phone, LinkedIn, location)
- List ALL work experiences with complete details
- Include ALL educational qualifications
- Extract ALL skills mentioned (technical, soft skills, tools, languages, etc.)
- Include any certifications or licenses
- Capture professional summary/objective if present
- Be thorough and don't miss any information

Resume Text:
{resume_text}

{format_instructions}

Return ONLY valid JSON without any additional text or formatting.""",
            input_variables=["resume_text"],
            partial_variables={"format_instructions": self.output_parser.get_format_instructions()}
        )

    def is_url(self, input_string: str) -> bool:
        """Check if the input string is a valid URL."""
        try:
            result = urllib.parse.urlparse(input_string)
            return all([result.scheme, result.netloc])
        except:
            return False

    def get_file_extension_from_url(self, url: str) -> str:
        """Extract file extension from URL."""
        try:
            # Parse URL and get the path
            parsed_url = urllib.parse.urlparse(url)
            path = parsed_url.path
            
            # Get file extension
            extension = Path(path).suffix.lower().lstrip('.')
            
            # If no extension in URL, try to determine from Content-Type header
            if not extension:
                try:
                    response = requests.head(url, timeout=10)
                    content_type = response.headers.get('content-type', '').lower()
                    
                    if 'pdf' in content_type:
                        extension = 'pdf'
                    elif 'word' in content_type or 'document' in content_type:
                        extension = 'docx'
                    elif 'text' in content_type:
                        extension = 'txt'
                    else:
                        # Default to pdf if we can't determine
                        extension = 'pdf'
                except:
                    # Default to pdf if header check fails
                    extension = 'pdf'
            
            # Validate supported extensions
            if extension not in ['pdf', 'docx', 'txt']:
                raise ValueError(f"Unsupported file type: {extension}")
                
            return extension
            
        except Exception as e:
            raise Exception(f"Could not determine file type from URL: {str(e)}")

    def download_file_from_url(self, url: str) -> str:
        """
        Download file from URL and return local file path.
        
        Args:
            url: URL to download the file from
            
        Returns:
            Local file path of downloaded file
        """
        try:
            print(f"🌐 Downloading from URL: {url}")
            
            # Get file extension
            extension = self.get_file_extension_from_url(url)
            
            # Set up headers to mimic a browser request
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            # Download the file
            response = requests.get(url, headers=headers, timeout=30, stream=True)
            response.raise_for_status()
            
            # Create temporary file
            temp_file = tempfile.NamedTemporaryFile(
                delete=False, 
                suffix=f'.{extension}',
                prefix='resume_'
            )
            
            # Write content to temporary file
            total_size = int(response.headers.get('content-length', 0))
            downloaded_size = 0
            
            with temp_file as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded_size += len(chunk)
                        
                        # Show progress for large files
                        if total_size > 0:
                            progress = (downloaded_size / total_size) * 100
                            if downloaded_size % (1024 * 1024) == 0:  # Update every MB
                                print(f"📥 Downloaded: {progress:.1f}%")
            
            # Track temp file for cleanup
            self.temp_files.append(temp_file.name)
            
            file_size = os.path.getsize(temp_file.name)
            
            # Sniff magic bytes to correct misclassified types (e.g., PDF served with text/plain)
            try:
                with open(temp_file.name, 'rb') as sniff_f:
                    header = sniff_f.read(1024)
                # Detect HTML responses (expired/auth pages)
                if header.lstrip().startswith(b'<!DOCTYPE') or header.lstrip().startswith(b'<html'):
                    new_name = temp_file.name.rsplit('.', 1)[0] + '.html'
                    os.rename(temp_file.name, new_name)
                    temp_file_name = new_name
                    self.temp_files[-1] = temp_file_name
                    extension = 'html'
                    print("⚠️ The downloaded content appears to be an HTML page (likely expired/auth link).")
                elif header.startswith(b'%PDF') and not temp_file.name.lower().endswith('.pdf'):
                    new_name = temp_file.name.rsplit('.', 1)[0] + '.pdf'
                    os.rename(temp_file.name, new_name)
                    temp_file_name = new_name
                    self.temp_files[-1] = temp_file_name
                    extension = 'pdf'
                elif header[:2] == b'PK' and not temp_file.name.lower().endswith('.docx'):
                    # DOCX files are ZIP containers starting with PK
                    new_name = temp_file.name.rsplit('.', 1)[0] + '.docx'
                    os.rename(temp_file.name, new_name)
                    temp_file_name = new_name
                    self.temp_files[-1] = temp_file_name
                    extension = 'docx'
                elif header[:8] == b'\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1':
                    # Legacy OLE .doc
                    new_name = temp_file.name.rsplit('.', 1)[0] + '.doc'
                    os.rename(temp_file.name, new_name)
                    temp_file_name = new_name
                    self.temp_files[-1] = temp_file_name
                    extension = 'doc'
                else:
                    temp_file_name = temp_file.name
            except Exception:
                temp_file_name = temp_file.name
            
            print(f"✅ Downloaded successfully: {file_size:,} bytes")
            print(f"📄 File type: {extension.upper()}")
            
            return temp_file_name
            
        except requests.exceptions.RequestException as e:
            raise Exception(f"Error downloading file: {str(e)}")
        except Exception as e:
            raise Exception(f"Error processing download: {str(e)}")

    def cleanup_temp_files(self):
        """Clean up temporary downloaded files."""
        for temp_file in self.temp_files:
            try:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
                    print(f"🗑️ Cleaned up: {temp_file}")
            except Exception as e:
                print(f"⚠️ Could not clean up {temp_file}: {e}")
        self.temp_files.clear()

    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file."""
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
                return text.strip()
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")

    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file."""
        try:
            doc = docx.Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            raise Exception(f"Error reading DOCX: {str(e)}")

    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read().strip()
        except UnicodeDecodeError:
            # Fallback: sometimes binary PDFs are mislabeled as txt; try PDF parser
            try:
                return self.extract_text_from_pdf(file_path)
            except Exception:
                pass
            # Fallback: try DOCX
            try:
                return self.extract_text_from_docx(file_path)
            except Exception:
                pass
            raise
        except Exception as e:
            raise Exception(f"Error reading TXT: {str(e)}")

    def extract_text_from_file(self, file_path: str) -> str:
        """Extract text from supported file formats."""
        file_extension = file_path.lower().split('.')[-1]
        
        if file_extension == 'pdf':
            return self.extract_text_from_pdf(file_path)
        elif file_extension == 'docx':
            return self.extract_text_from_docx(file_path)
        elif file_extension == 'txt':
            return self.extract_text_from_txt(file_path)
        elif file_extension == 'html':
            raise Exception("Downloaded HTML page instead of a resume. The link may be expired or require authentication.")
        elif file_extension == 'doc':
            raise Exception("Legacy .doc files are not supported by this parser. Please convert to PDF/DOCX.")
        else:
            raise ValueError(f"Unsupported file format: {file_extension}. Use PDF, DOCX, or TXT.")

    def parse_resume(self, input_source: str, is_file: bool = None) -> ParsedResume:
        """
        Parse resume from file, URL, or text.
        
        Args:
            input_source: File path, URL, or resume text
            is_file: True if file path, False if text, None for auto-detection
        """
        try:
            local_file_path = None
            
            # Auto-detect input type if not specified
            if is_file is None:
                if self.is_url(input_source):
                    is_file = True  # We'll treat URLs as files after downloading
                elif os.path.exists(input_source):
                    is_file = True
                else:
                    is_file = False  # Assume it's text
            
            # Handle different input types
            if is_file:
                if self.is_url(input_source):
                    # Download from URL
                    local_file_path = self.download_file_from_url(input_source)
                    resume_text = self.extract_text_from_file(local_file_path)
                    print(f"✓ Extracted text from downloaded file")
                else:
                    # Local file
                    local_file_path = input_source
                    resume_text = self.extract_text_from_file(input_source)
                    print(f"✓ Extracted text from: {input_source}")
            else:
                # Direct text input
                resume_text = input_source
                print("✓ Using provided text")

            # Validate that we have text to parse
            if not resume_text or len(resume_text.strip()) == 0:
                raise Exception("Resume text is empty. Please check the file or URL.")
            if len(resume_text.strip()) < 50:
                print("⚠️ Warning: Resume text is very short; parsing may be incomplete.")

            # Guard against extremely long inputs (avoid LLM context overflow)
            MAX_CHARS = 20000
            if len(resume_text) > MAX_CHARS:
                print(f"⚠️ Resume text is very long ({len(resume_text)} chars). Truncating to {MAX_CHARS} chars to fit model context.")
                # Keep beginning and end snippets to preserve header/contact and recent experience
                head = resume_text[:15000]
                tail = resume_text[-5000:]
                resume_text = head + "\n...\n" + tail

            # Create the prompt
            formatted_prompt = self.prompt.format(resume_text=resume_text)
            
            # Get response from LLM
            print(f"✓ Sending to {self.model_type.upper()} for parsing...")
            response = self.llm.invoke([HumanMessage(content=formatted_prompt)])
            
            # Parse the structured output
            parsed_resume = self.output_parser.parse(response.content)
            print("✓ Successfully parsed resume!")
            
            return parsed_resume
            
        except Exception as e:
            raise Exception(f"Error parsing resume: {str(e)}")
        finally:
            # Clean up any temporary files
            if local_file_path and local_file_path in self.temp_files:
                # Don't cleanup immediately, let the user decide when to cleanup
                pass

    def save_to_json(self, parsed_resume: ParsedResume, output_file: str = None):
        """Save parsed resume to JSON file."""
        if output_file is None:
            output_file = f"{parsed_resume.name.replace(' ', '_')}_parsed.json"
        
        with open(output_file, 'w', encoding='utf-8') as file:
            json.dump(parsed_resume.dict(), file, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved to: {output_file}")
        return output_file

    def print_summary(self, parsed_resume: ParsedResume):
        """Print a formatted summary of the parsed resume."""
        print("\n" + "="*60)
        print("RESUME PARSING SUMMARY")
        print("="*60)
        
        print(f"\n👤 NAME: {parsed_resume.name}")
        
        print(f"\n📧 CONTACT:")
        if parsed_resume.contact.email:
            print(f"   Email: {parsed_resume.contact.email}")
        if parsed_resume.contact.phone:
            print(f"   Phone: {parsed_resume.contact.phone}")
        if parsed_resume.contact.linkedin:
            print(f"   LinkedIn: {parsed_resume.contact.linkedin}")
        if parsed_resume.contact.location:
            print(f"   Location: {parsed_resume.contact.location}")
        
        if parsed_resume.summary:
            print(f"\n📋 SUMMARY:")
            print(f"   {parsed_resume.summary}")
        
        print(f"\n💼 WORK EXPERIENCE ({len(parsed_resume.work_experience)} positions):")
        for i, exp in enumerate(parsed_resume.work_experience, 1):
            print(f"   {i}. {exp.position} at {exp.company}")
            print(f"      Duration: {exp.start_date} - {exp.end_date}")
        
        print(f"\n🎓 EDUCATION ({len(parsed_resume.education)} entries):")
        for i, edu in enumerate(parsed_resume.education, 1):
            print(f"   {i}. {edu.degree}")
            print(f"      Institution: {edu.institution}")
            if edu.graduation_year:
                print(f"      Year: {edu.graduation_year}")
        
        print(f"\n🛠️ SKILLS ({len(parsed_resume.skills)} total):")
        skills_text = ", ".join(parsed_resume.skills)
        print(f"   {skills_text}")
        
        if parsed_resume.certifications:
            print(f"\n🏆 CERTIFICATIONS ({len(parsed_resume.certifications)} total):")
            for cert in parsed_resume.certifications:
                print(f"   • {cert}")
        
        print("\n" + "="*60)

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description="Parse a resume from file, URL, or text using LangChain and LLM")
    parser.add_argument("input", help="Resume file path, URL, or '-' for text input")
    parser.add_argument("--model", choices=["openai", "google"], default="openai",
                       help="LLM model to use (default: openai)")
    parser.add_argument("--api-key", help="API key for the chosen model")
    parser.add_argument("--output", help="Output JSON file path")
    parser.add_argument("--quiet", action="store_true", help="Suppress detailed output")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary downloaded files")
    
    args = parser.parse_args()
    
    # Get API key from environment or argument
    api_key = args.api_key or os.getenv("OPENAI_API_KEY" if args.model == "openai" else "GOOGLE_API_KEY")
    
    if not api_key:
        print(f"❌ API key required for {args.model.upper()}.")
        print(f"   Set environment variable: {'OPENAI_API_KEY' if args.model == 'openai' else 'GOOGLE_API_KEY'}")
        print(f"   Or use --api-key argument")
        return
    
    resume_parser = None
    
    try:
        # Initialize parser
        resume_parser = SingleResumeParser(model_type=args.model, api_key=api_key)
        
        # Parse resume
        if args.input == "-":
            print("Enter resume text (Ctrl+D on Unix/Ctrl+Z on Windows to finish):")
            import sys
            resume_text = sys.stdin.read()
            parsed_resume = resume_parser.parse_resume(resume_text, is_file=False)
        else:
            # Auto-detect if it's URL, file, or text
            parsed_resume = resume_parser.parse_resume(args.input)
        
        # Save to JSON
        output_file = resume_parser.save_to_json(parsed_resume, args.output)
        
        # Print summary unless quiet mode
        if not args.quiet:
            resume_parser.print_summary(parsed_resume)
        
        print(f"\n✅ Resume parsing completed successfully!")
        print(f"📄 Output saved to: {output_file}")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return 1
    finally:
        # Clean up temporary files unless user wants to keep them
        if resume_parser and not args.keep_temp:
            resume_parser.cleanup_temp_files()

# Example usage function
def example_usage():
    """Example of how to use the parser programmatically."""
    print("=== Example Usage ===")
    
    # Example 1: Parse from URL
    try:
        parser = SingleResumeParser(model_type="google", api_key="your-google-api-key")
        
        # Parse a resume from URL
        result = parser.parse_resume("https://example.com/resume.pdf")
        
        # Print summary
        parser.print_summary(result)
        
        # Save to JSON
        parser.save_to_json(result, "parsed_resume.json")
        
        # Clean up
        parser.cleanup_temp_files()
        
    except Exception as e:
        print(f"Example error: {e}")
    
    # Example 2: Parse from text
    sample_text = """
    John Smith
    Email: john.smith@email.com
    Phone: (555) 123-4567
    
    PROFESSIONAL SUMMARY
    Experienced software developer with 5+ years in web development.
    
    WORK EXPERIENCE
    Senior Developer - Tech Company (2022 - Present)
    • Led development of web applications
    • Managed team of 3 developers
    
    EDUCATION
    Bachelor of Computer Science
    University of Technology (2019)
    
    SKILLS
    Python, JavaScript, React, Node.js, SQL
    """
    
    try:
        parser = SingleResumeParser(model_type="google", api_key="your-google-api-key")
        result = parser.parse_resume(sample_text, is_file=False)
        parser.print_summary(result)
        
    except Exception as e:
        print(f"Example error: {e}")

if __name__ == "__main__":
    main()