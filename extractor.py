

import os
import io
import json
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from docx import Document
from PIL import Image

load_dotenv()  

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
_CLIENT = None



class AgreementMetadata(BaseModel):
    agreement_value: Optional[int] = Field(None, description="Monthly rent in rupees/currency units, digits only")
    start_date: Optional[str] = Field(None, description="Agreement start date, format DD.MM.YYYY")
    end_date: Optional[str] = Field(None, description="Agreement end date, format DD.MM.YYYY")
    renewal_notice_days: Optional[int] = Field(None, description="Notice period in days (1 month = 30 days)")
    party_one: Optional[str] = Field(None, description="Owner / lessor name only")
    party_two: Optional[str] = Field(None, description="Tenant / lessee name only")



SYSTEM_PROMPT = """You are an expert at reading rental / lease agreements of any template.
Extract these fields and return JSON only.

FIELD DEFINITIONS
- agreement_value: the MONTHLY RENT as a plain number (no commas, no currency). Not the deposit/advance.
- start_date: date the tenancy/lease begins (not necessarily the date of signing). Format DD.MM.YYYY.
- end_date: last day of the agreement. If it is not written, compute it from the start date and the
  duration (e.g. 11 months starting 01.04.2010 ends 28.02.2011 -> use start + duration - 1 day). Format DD.MM.YYYY.
- renewal_notice_days: the notice period needed to terminate/vacate/renew, in DAYS.
  (1 month = 30, 2 months = 60, 3 months = 90). If the document gives no notice period, return null.
- party_one: the owner / lessor. Name only: remove titles (Mr., Mrs., Sri, Prof.), "S/o ...", age, and addresses.
- party_two: the tenant / lessee. Same cleaning rules. If it is a company, give the company name.
  If a party has several people, join them with ' & ' (or ' and/or ' if the text says so).
If a value is truly missing, return null. Never guess.

EXAMPLES (document snippet -> expected output)
1) "...Prof. K. Parthasarathy S/o Late T.S. Krishna Iyengar (LESSOR)... Mr. Veerabrahmam Bathini S/o Mr. Lingaiah (LESSEE)...
    executed on 1st April 2011... monthly rent of Rs.8,000/-... valid for twelve months from the date of execution...
    terminated by the Lessee by giving three months notice in writing"
   -> {"agreement_value":8000,"start_date":"01.04.2011","end_date":"31.03.2012","renewal_notice_days":90,
       "party_one":"K. Parthasarathy","party_two":"Veerabrahmam Bathini"}
2) "...Mr. P. JohnsonRavikumar (HOUSE OWNER)... Mr. Saravanan BV (TENANT)... 11 months beginning 01.04.2010 and ending
    30.03.2011... rent Rs. 10,000/-... three months advance notice"
   -> {"agreement_value":10000,"start_date":"01.04.2010","end_date":"30.03.2011","renewal_notice_days":90,
       "party_one":"P. JohnsonRavikumar","party_two":"Saravanan BV"}
"""


def _client():
    global _CLIENT
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not found. Put it in the .env file.")
    if _CLIENT is None:
        _CLIENT = genai.Client(api_key=key)
    return _CLIENT


def read_docx_text(file_bytes: bytes) -> str:
    
    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def build_content(file_bytes: bytes, filename: str):

    name = filename.lower()
    if name.endswith(".docx"):
        return "AGREEMENT TEXT:\n" + read_docx_text(file_bytes)
    if name.endswith((".png", ".jpg", ".jpeg")):
        mime = "image/png" if name.endswith(".png") else "image/jpeg"
        Image.open(io.BytesIO(file_bytes)).verify() 
        return types.Part.from_bytes(data=file_bytes, mime_type=mime)
    raise ValueError("Unsupported file type. Use .docx, .png, .jpg")



def extract_metadata(file_bytes: bytes, filename: str) -> dict:
    
    response = _client().models.generate_content(
        model=MODEL,
        contents=[build_content(file_bytes, filename), "Extract the metadata."],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,                           
            response_mime_type="application/json",   
            response_schema=AgreementMetadata,
        ),
    )
    return json.loads(response.text)


def extract_from_path(path: str) -> dict:
    with open(path, "rb") as f:
        return extract_metadata(f.read(), os.path.basename(path))
