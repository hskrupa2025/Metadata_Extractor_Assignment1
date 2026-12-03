
from fastapi import FastAPI, UploadFile, File, HTTPException
from extractor import extract_metadata

app = FastAPI(title="Agreement Metadata API")


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    try:
        return extract_metadata(await file.read(), file.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))
