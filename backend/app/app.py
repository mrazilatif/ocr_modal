import asyncio
import logging
import time
from datetime import datetime
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import Optional, Dict, Any, Union
from urllib.parse import urlparse

import aiohttp
import pytesseract
from PIL import Image, ImageEnhance
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, HttpUrl, validator, Field
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model state
class ModelState(str, Enum):
    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"

class OCRModel:
    def __init__(self):
        self.state = ModelState.NOT_LOADED
        self.progress = 0.0
        self.error_message: Optional[str] = None
        self.load_start_time: Optional[float] = None
        self.load_end_time: Optional[float] = None
        self.tesseract_config = r'--oem 3 --psm 6 -l eng'

    async def load_model(self, force_reload: bool = False) -> None:
        """Asynchronously load the OCR model with progress tracking."""
        if self.state == ModelState.LOADED and not force_reload:
            return

        if self.state == ModelState.LOADING:
            return

        self.state = ModelState.LOADING
        self.progress = 0.0
        self.error_message = None
        self.load_start_time = time.time()

        try:
            logger.info("Starting OCR model loading...")
            
            # Simulate model loading steps with progress updates
            steps = [
                ("Initializing Tesseract...", 0.2),
                ("Loading language models...", 0.5),
                ("Configuring OCR parameters...", 0.8),
                ("Model ready", 1.0)
            ]

            for step_name, progress in steps:
                logger.info(f"Loading step: {step_name}")
                self.progress = progress
                await asyncio.sleep(0.5)  # Simulate loading time

            # Test Tesseract installation
            try:
                # Create a small test image
                test_image = Image.new('RGB', (100, 50), color='white')
                pytesseract.image_to_string(test_image, config=self.tesseract_config)
                logger.info("Tesseract test successful")
            except Exception as e:
                raise Exception(f"Tesseract not properly configured: {str(e)}")

            self.state = ModelState.LOADED
            self.load_end_time = time.time()
            self.progress = 1.0
            logger.info(f"OCR model loaded successfully in {self.load_end_time - self.load_start_time:.2f}s")

        except Exception as e:
            self.state = ModelState.ERROR
            self.error_message = str(e)
            logger.error(f"Failed to load OCR model: {e}")
            raise

    def is_ready(self) -> bool:
        return self.state == ModelState.LOADED

# Global model instance
ocr_model = OCRModel()

# Pydantic models
class OCRRequest(BaseModel):
    image_url: Optional[HttpUrl] = None
    preprocessing: bool = Field(default=True, description="Apply image preprocessing")
    confidence_threshold: float = Field(default=0.0, ge=0.0, le=100.0, description="Minimum confidence score")

    @validator('image_url')
    def validate_url(cls, v):
        if v:
            parsed = urlparse(str(v))
            if not parsed.scheme in ['http', 'https']:
                raise ValueError('URL must use http or https scheme')
        return v

class LoadModelRequest(BaseModel):
    force_reload: bool = Field(default=False, description="Force reload even if model is already loaded")

class OCRResponse(BaseModel):
    success: bool
    text: str
    confidence: float
    processing_time: float
    image_info: Dict[str, Any]
    metadata: Dict[str, Any]

class ModelStatusResponse(BaseModel):
    state: ModelState
    progress: float
    error_message: Optional[str] = None
    load_time: Optional[float] = None

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime
    model_state: ModelState
    uptime: float

class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    error_code: str
    timestamp: datetime

# FastAPI app initialization
app = FastAPI(
    title="OCR Text Extraction Service",
    description="FastAPI service for English OCR text extraction with modal loading",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for monitoring
app_start_time = time.time()
request_count = 0

# Static files configuration
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# Mount static folder if it exists
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root_page():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"message": "Static index not found. Visit /docs for API."})

async def preprocess_image(image: Image.Image) -> Image.Image:
    """Apply preprocessing to improve OCR accuracy."""
    try:
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Enhance image quality
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.5)
        
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(1.2)

        return image
    except Exception as e:
        logger.error(f"Image preprocessing failed: {e}")
        return image

async def download_image_from_url(url: str) -> Image.Image:
    """Download and validate image from URL."""
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            async with session.get(url) as response:
                if response.status != 200:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Failed to download image: HTTP {response.status}"
                    )
                
                content_type = response.headers.get('content-type', '')
                if not content_type.startswith('image/'):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="URL does not point to a valid image"
                    )
                
                image_data = await response.read()
                image = Image.open(BytesIO(image_data))
                return image
                
    except aiohttp.ClientError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Network error downloading image: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to process image from URL: {str(e)}"
        )

def validate_image_file(file: UploadFile) -> None:
    """Validate uploaded image file."""
    allowed_types = {"image/png", "image/jpeg", "image/jpg"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {file.content_type}. Allowed types: {', '.join(allowed_types)}"
        )
    
    # Check file size (10MB limit)
    max_size = 10 * 1024 * 1024  # 10MB
    if hasattr(file, 'size') and file.size and file.size > max_size:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Maximum size: {max_size // (1024*1024)}MB"
        )

async def perform_ocr(
    image: Image.Image, 
    preprocessing: bool = True,
    confidence_threshold: float = 0.0
) -> Dict[str, Any]:
    """Perform OCR on the provided image."""
    start_time = time.time()
    
    try:
        # Ensure model is loaded
        if not ocr_model.is_ready():
            await ocr_model.load_model()

        # Preprocess image if requested
        if preprocessing:
            image = await preprocess_image(image)

        # Get image info
        image_info = {
            "format": image.format or "Unknown",
            "mode": image.mode,
            "size": image.size,
            "has_transparency": image.mode in ("RGBA", "LA") or "transparency" in image.info
        }

        # Perform OCR
        text = pytesseract.image_to_string(image, config=ocr_model.tesseract_config)
        
        # Get detailed OCR data for confidence scores
        ocr_data = pytesseract.image_to_data(image, config=ocr_model.tesseract_config, output_type=pytesseract.Output.DICT)
        
        # Calculate average confidence
        confidences = [int(conf) for conf in ocr_data['conf'] if int(conf) > 0]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        # Filter text based on confidence threshold
        if confidence_threshold > 0:
            filtered_text = []
            for i, conf in enumerate(ocr_data['conf']):
                if int(conf) >= confidence_threshold and ocr_data['text'][i].strip():
                    filtered_text.append(ocr_data['text'][i])
            text = ' '.join(filtered_text)

        processing_time = time.time() - start_time

        return {
            "success": True,
            "text": text.strip(),
            "confidence": round(avg_confidence, 2),
            "processing_time": round(processing_time, 3),
            "image_info": image_info,
            "metadata": {
                "total_words": len([word for word in ocr_data['text'] if word.strip()]),
                "high_confidence_words": len([conf for conf in confidences if conf > 80]),
                "preprocessing_applied": preprocessing,
                "confidence_threshold": confidence_threshold,
                "timestamp": datetime.now().isoformat()
            }
        }

    except Exception as e:
        logger.error(f"OCR processing failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"OCR processing failed: {str(e)}"
        )

# API Endpoints
@app.post("/api/load-model", response_model=Dict[str, Any])
async def load_model(request: LoadModelRequest, background_tasks: BackgroundTasks):
    """Manually trigger model loading with progress tracking."""
    global request_count
    request_count += 1
    
    try:
        if ocr_model.state == ModelState.LOADING:
            return {
                "message": "Model is already loading",
                "state": ocr_model.state,
                "progress": ocr_model.progress
            }
        
        if ocr_model.state == ModelState.LOADED and not request.force_reload:
            return {
                "message": "Model already loaded",
                "state": ocr_model.state,
                "progress": 1.0
            }

        # Start loading in background
        background_tasks.add_task(ocr_model.load_model, request.force_reload)
        
        return {
            "message": "Model loading started",
            "state": ModelState.LOADING,
            "progress": 0.0,
            "force_reload": request.force_reload
        }
        
    except Exception as e:
        logger.error(f"Failed to start model loading: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start model loading: {str(e)}"
        )

@app.post("/api/ocr", response_model=OCRResponse)
async def extract_text(
    file: Optional[UploadFile] = File(None),
    image_url: Optional[str] = None,
    preprocessing: bool = True,
    confidence_threshold: float = 0.0
):
    """Perform OCR on uploaded image or image URL."""
    global request_count
    request_count += 1
    
    if not file and not image_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either file upload or image_url must be provided"
        )
    
    if file and image_url:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either file upload or image_url, not both"
        )

    try:
        # Load model if not already loaded
        if not ocr_model.is_ready():
            await ocr_model.load_model()

        # Get image from file or URL
        if file:
            validate_image_file(file)
            image_data = await file.read()
            image = Image.open(BytesIO(image_data))
        else:
            image = await download_image_from_url(image_url)

        # Perform OCR
        result = await perform_ocr(image, preprocessing, confidence_threshold)
        return OCRResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"OCR endpoint error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )

@app.get("/api/status", response_model=ModelStatusResponse)
async def get_model_status():
    """Check current model loading status."""
    load_time = None
    if ocr_model.load_start_time and ocr_model.load_end_time:
        load_time = round(ocr_model.load_end_time - ocr_model.load_start_time, 2)
    
    return ModelStatusResponse(
        state=ocr_model.state,
        progress=ocr_model.progress,
        error_message=ocr_model.error_message,
        load_time=load_time
    )

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Service health check."""
    uptime = time.time() - app_start_time
    
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        model_state=ocr_model.state,
        uptime=round(uptime, 2)
    )

@app.get("/api/metrics")
async def get_metrics():
    """Get service metrics."""
    uptime = time.time() - app_start_time
    
    return {
        "uptime_seconds": round(uptime, 2),
        "total_requests": request_count,
        "requests_per_second": round(request_count / uptime, 2) if uptime > 0 else 0,
        "model_state": ocr_model.state.value,
        "model_load_time": (
            round(ocr_model.load_end_time - ocr_model.load_start_time, 2)
            if ocr_model.load_start_time and ocr_model.load_end_time
            else None
        )
    }

# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            error_code=f"HTTP_{exc.status_code}",
            timestamp=datetime.now()
        ).dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            error_code="INTERNAL_ERROR",
            timestamp=datetime.now()
        ).dict()
    )

# Startup event
@app.on_event("startup")
async def startup_event():
    logger.info("OCR Service starting up...")
    logger.info(f"Service will be available at: http://localhost:8000")
    logger.info(f"API Documentation: http://localhost:8000/docs")
    # Ensure static directory exists with a minimal index if none present
    try:
        if not STATIC_DIR.exists():
            STATIC_DIR.mkdir(parents=True, exist_ok=True)
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            index_file.write_text(
                """
<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>OCR Modal</title>
  <style>
    body { font-family: system-ui, Arial, sans-serif; margin: 2rem; }
    .card { max-width: 720px; margin: 0 auto; padding: 1.5rem; border: 1px solid #e5e7eb; border-radius: 12px; box-shadow: 0 6px 18px rgba(0,0,0,0.06); }
    .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    input[type=url] { flex: 1; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; }
    input[type=file] { border: 1px dashed #cbd5e1; padding: 10px; border-radius: 8px; }
    button { background: #2563eb; color: white; border: none; padding: 10px 16px; border-radius: 8px; cursor: pointer; }
    button:disabled { background: #93c5fd; cursor: not-allowed; }
    pre { background: #0b1020; color: #e2e8f0; padding: 12px; border-radius: 8px; overflow: auto; }
    .muted { color: #6b7280; font-size: 0.9rem; }
    label { display: flex; align-items: center; gap: 6px; }
  </style>
  <script>
    async function loadModel() {
      const res = await fetch('/api/load-model', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ force_reload: false }) });
      const data = await res.json();
      document.getElementById('status').textContent = JSON.stringify(data, null, 2);
    }
    async function doOCR() {
      const url = document.getElementById('image_url').value.trim();
      const fileInput = document.getElementById('file');
      const preprocessing = document.getElementById('pre').checked;
      const threshold = parseFloat(document.getElementById('thr').value || '0');
      let res;
      if (fileInput.files.length > 0) {
        const form = new FormData();
        form.append('file', fileInput.files[0]);
        form.append('preprocessing', preprocessing);
        form.append('confidence_threshold', threshold);
        res = await fetch('/api/ocr', { method: 'POST', body: form });
      } else if (url) {
        const params = new URLSearchParams({ image_url: url, preprocessing: preprocessing, confidence_threshold: threshold });
        res = await fetch('/api/ocr?' + params.toString(), { method: 'POST' });
      } else {
        alert('Provide an image file or URL');
        return;
      }
      const data = await res.json();
      document.getElementById('result').textContent = JSON.stringify(data, null, 2);
    }
    async function checkStatus() {
      const res = await fetch('/api/status');
      const data = await res.json();
      document.getElementById('status').textContent = JSON.stringify(data, null, 2);
    }
    async function checkHealth() {
      const res = await fetch('/api/health');
      const data = await res.json();
      document.getElementById('health').textContent = JSON.stringify(data, null, 2);
    }
    window.addEventListener('load', () => { checkHealth(); checkStatus(); });
  </script>
</head>
<body>
  <div class=\"card\">
    <h2>OCR Text Extraction</h2>
    <p class=\"muted\">Upload an image or provide a URL to extract text.</p>
    <div class=\"row\" style=\"margin-top: 12px;\">
      <input id=\"image_url\" type=\"url\" placeholder=\"https://example.com/image.jpg\" />
      <input id=\"file\" type=\"file\" accept=\"image/png,image/jpeg\" />
    </div>
    <div class=\"row\" style=\"margin-top: 12px;\">
      <label><input id=\"pre\" type=\"checkbox\" checked /> preprocessing</label>
      <label>threshold <input id=\"thr\" type=\"number\" min=\"0\" max=\"100\" step=\"1\" value=\"0\" style=\"width:80px\" /></label>
      <button onclick=\"loadModel()\">Load model</button>
      <button onclick=\"doOCR()\">Run OCR</button>
    </div>
    <h3>Health</h3>
    <pre id=\"health\"></pre>
    <h3>Status</h3>
    <pre id=\"status\"></pre>
    <h3>Result</h3>
    <pre id=\"result\"></pre>
  </div>
</body>
</html>
""",
                encoding="utf-8"
            )
    except Exception as e:
        logger.warning(f"Failed to initialize static index.html: {e}")

# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    logger.info("OCR Service shutting down...")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )



    