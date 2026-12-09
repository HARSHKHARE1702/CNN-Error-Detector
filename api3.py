
from typing import Optional
import io

from fastapi import (
    FastAPI,
    File,
    Form,
    UploadFile,
    HTTPException
)

from PIL import Image, UnidentifiedImageError

from ai_engine import analyze_image


# --------------------------------------------------
# 1. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Screenshot AI Support Bot",
    description="AI-powered screenshot error detection and troubleshooting API",
    version="2.0.0"
)

MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp"
}


# --------------------------------------------------
# 2. DYNAMIC UI BUTTONS
# --------------------------------------------------

BUTTONS = {
    "Login": [
        {
            "id": "login_help",
            "label": "Login Help",
            "type": "primary"
        }
    ],

    "Registration": [
        {
            "id": "registration_help",
            "label": "Registration Help",
            "type": "primary"
        }
    ],

    "MPIN": [
        {
            "id": "mpin_help",
            "label": "MPIN Help",
            "type": "primary"
        }
    ],

    "Unknown": [
        {
            "id": "select_issue",
            "label": "Select Your Issue",
            "type": "secondary"
        }
    ]
}


# --------------------------------------------------
# 3. TROUBLESHOOTING KNOWLEDGE BASE
# --------------------------------------------------

SUPPORT_GUIDES = {

    "login_help": {
        "category": "Login",
        "title": "Login Troubleshooting",

        "steps": [
            "Check your registered username or customer ID.",
            "Verify that your internet connection is working.",
            "Check that your keyboard input is correct.",
            "If your password is rejected, use the official password recovery option.",
            "If the issue continues, contact the bank through its official support channel."
        ],

        "next_action": "Try logging in again after checking these steps."
    },

    "registration_help": {
        "category": "Registration",
        "title": "Registration Troubleshooting",

        "steps": [
            "Check that you are using the official banking application.",
            "Verify that your registration details are correct.",
            "Confirm that your registered mobile number or email is accessible.",
            "If verification fails, follow the app's official retry process.",
            "If your details are already registered, contact official support."
        ],

        "next_action": "Retry registration using the official application."
    },

    "mpin_help": {
        "category": "MPIN",
        "title": "MPIN Troubleshooting",

        "steps": [
            "Check that you are entering the correct MPIN.",
            "Make sure the app is not using an outdated session.",
            "If you have forgotten your MPIN, use the official reset option.",
            "If the app locks access after repeated attempts, follow its recovery instructions.",
            "Contact official bank support if the problem persists."
        ],

        "next_action": "Use the official MPIN reset process if you cannot authenticate."
    }
}


# --------------------------------------------------
# 4. ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "service": "Screenshot AI Support Bot",
        "status": "running",
        "version": "2.0.0",
        "documentation": "/docs"
    }


# --------------------------------------------------
# 5. HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "ai_engine": "loaded"
    }


# --------------------------------------------------
# 6. HELPER FUNCTION: IMAGE VALIDATION
# --------------------------------------------------

async def validate_and_load_image(file: UploadFile):

    if file.content_type not in ALLOWED_CONTENT_TYPES:

        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Use JPEG, PNG or WEBP."
        )

    image_bytes = await file.read(MAX_FILE_SIZE + 1)

    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(image_bytes) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB limit."
        )

    try:

        image = Image.open(
            io.BytesIO(image_bytes)
        )

        image.verify()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        return image

    except (UnidentifiedImageError, OSError, ValueError):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file."
        )


# --------------------------------------------------
# 7. SINGLE POST API
# --------------------------------------------------

@app.post("/support")
async def support(

    file: UploadFile = File(...),

    action_id: Optional[str] = Form(None)

):

    # STEP 1: Validate and load screenshot

    image = await validate_and_load_image(file)


    # --------------------------------------------------
    # STEP 2: USER SELECTED A TROUBLESHOOTING BUTTON
    # --------------------------------------------------

    if action_id is not None:

        guide = SUPPORT_GUIDES.get(action_id)

        if guide is None:

            raise HTTPException(
                status_code=400,
                detail="Invalid support action."
            )

        return {

            "success": True,

            "mode": "troubleshooting",

            "action_id": action_id,

            "category": guide["category"],

            "title": guide["title"],

            "steps": guide["steps"],

            "next_action": guide["next_action"],

            "security_notice": (
                "Never share your password, MPIN, OTP, "
                "or full banking credentials."
            )

        }


    # --------------------------------------------------
    # STEP 3: AI SCREENSHOT ANALYSIS
    # --------------------------------------------------

    try:

        analysis = analyze_image(image)

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Screenshot analysis failed."
        )


    # --------------------------------------------------
    # STEP 4: CLASSIFY ISSUE
    # --------------------------------------------------

    category = analysis["category"]

    if category not in [
        "Login",
        "Registration",
        "MPIN"
    ]:

        category = "Unknown"


    # --------------------------------------------------
    # STEP 5: NO ERROR DETECTED
    # --------------------------------------------------

    if not analysis["is_error"]:

        return {

            "success": True,

            "mode": "analysis",

            "prediction": {

                "is_error": False,

                "category": "NotApplicable",

                "probability_error": analysis["probability_error"],

                "probability_normal": analysis["probability_normal"]

            },

            "message": "No error detected in this screenshot.",

            "extracted_error": "",

            "buttons": []

        }


    # --------------------------------------------------
    # STEP 6: RETURN DYNAMIC BUTTONS
    # --------------------------------------------------

    return {

        "success": True,

        "mode": "analysis",

        "prediction": {

            "is_error": True,

            "category": category,

            "confidence": analysis["category_confidence"],

            "probability_error": analysis["probability_error"],

            "probability_normal": analysis["probability_normal"]

        },

        "extracted_error": analysis["extracted_error"],

        "text_found": analysis["text_found"],

        "buttons": BUTTONS[category]

    }


# --------------------------------------------------
# END OF API
# --------------------------------------------------
