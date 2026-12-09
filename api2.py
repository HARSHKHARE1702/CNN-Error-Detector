import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel,Field
from typing import Literal 

from ai_engine import analyze_image


app = FastAPI(
    title="Screenshot AI Support Bot",
    description="CNN-based error detection with OCR and issue classification",
    version="1.0.0",
)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# Button definitions returned to the client.
BUTTONS = {
    "Login": [
        {
            "id": "login_help",
            "label": "Login Help",
            "type": "primary",
        }
    ],
    "Registration": [
        {
            "id": "registration_help",
            "label": "Registration Help",
            "type": "primary",
        }
    ],
    "MPIN": [
        {
            "id": "mpin_help",
            "label": "MPIN Help",
            "type": "primary",
        }
    ],
    "Unknown": [
        {
            "id": "select_issue",
            "label": "Select Your Issue",
            "type": "secondary",
        }
    ],
}


@app.get("/")
def home():
    return {
        "service": "Screenshot AI Support Bot",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ai_engine": "loaded",
    }


@app.post("/analyze-screenshot")
async def analyze_screenshot(
    file: UploadFile = File(...),
):
    # Validate declared content type.
    if file.content_type not in {
        "image/png",
        "image/jpeg",
        "image/webp",
    }:
        raise HTTPException(
            status_code=415,
            detail="Upload a PNG, JPEG, or WebP screenshot.",
        )

    # Read at most 10 MB + 1 byte to enforce the limit.
    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Screenshot exceeds the 10 MB limit.",
        )

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image.",
        )

    try:
        analysis = analyze_image(image)
    except Exception:
        # Do not expose internal paths or model details to clients.
        raise HTTPException(
            status_code=500,
            detail="Screenshot analysis failed.",
        )

    category = analysis["category"]

    # Unknown, unreadable, or uncertain cases offer manual selection.
    if category not in {"Login", "Registration", "MPIN"}:
        category = "Unknown"

    return {
        "success": True,
        "prediction": {
            "is_error": analysis["is_error"],
            "category": category,
            "confidence": analysis["category_confidence"],
            "probability_error": analysis["probability_error"],
        },
        "extracted_error": analysis["extracted_error"],
        "text_found": analysis["text_found"],
        "ui": {
            "message": (
                f"We detected a possible {category} issue. "
                "How can we help?"
                if category != "Unknown" and analysis["is_error"]
                else "Please select the type of issue you are experiencing."
            ),
            "buttons": (
                BUTTONS[category]
                if analysis["is_error"]
                else []
            ),
        },
    }

class SupportActionRequest(BaseModel):
    action_id: Literal[
        "login_help",
        "registration_help",
        "mpin_help"
    ]


SUPPORT_GUIDES = {
    "login_help": {
        "category": "Login",
        "title": "Login Troubleshooting",
        "steps": [
             "Request you to please re-try, Its working now, make sure you complete the SIM binding while login/Registration" 
"It seems like one encrypted Message will be composed by default and give the option to send" 
"Until you not complete the sim binding you will not be allowed to use the App as its a security concern"
],
        "next_action": "Try logging in again after checking these steps."
    },

    "registration_help": {
        "category": "Registration",
        "title": "Registration Troubleshooting",
        "steps": [
            "For Registration Process.select Register",
            "Enter your CIF OR ACCOUNT Number and Enter your Registered Mobile Number",
            "Verify the OTP & Authenticate",
            "SIM Binding Validation & Authenticated",
            "Set Your Preferred USER ID,mpin and security Questions"
        ],
                   
        "next_action": "Retry registration using the official application."
    },

    "mpin_help": {
        "category": "MPIN",
        "title": "MPIN Troubleshooting",
        "steps": [
            "Request you to please go through the steps below: How do I reset my MPIN? Go to Trouble Logging IN",
            "Forgot MPIN,enter details,authenticate,and confirm new MPIN",
            ],
        "next_action": "Use the official MPIN reset process if you cannot authenticate."
    }
}


@app.post("/support-action")
def support_action(request: SupportActionRequest):
    guide = SUPPORT_GUIDES.get(request.action_id)

    # Defensive check in case the guide is not configured.
    if guide is None:
        raise HTTPException(
            status_code=404,
            detail="Troubleshooting guide not found."
        )

    return {
        "success": True,
        "action_id": request.action_id,
        "category": guide["category"],
        "title": guide["title"],
        "steps": guide["steps"],
        "next_action": guide["next_action"],
        "security_notice": (
            "Never share your password, MPIN, OTP, or full banking credentials."
        )
    }
