from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="NutriLens Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow requests from the local HTML file
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeRequest(BaseModel):
    base64_image: str | None = None
    food_desc: str | None = None
    meal_time: str
    portion: str
    goal: str
    profile: dict

system_instruction = """You are a certified nutritionist and health AI. Analyze food images/descriptions and return ONLY a JSON object (no markdown, no backticks, no explanation outside the JSON) with this exact structure:
{
  "food_name": "string",
  "food_category": "healthy|moderate|unhealthy",
  "category_reason": "brief reason",
  "nutrition": { "calories": number, "protein_g": number, "carbs_g": number, "fat_g": number, "fiber_g": number, "sugar_g": number, "sodium_mg": number },
  "health_score": number,
  "benefits": ["string", ...],
  "concerns": ["string", ...],
  "personalized_assessment": "2-3 sentences specific to user profile",
  "meal_timing_note": "1 sentence about eating this at this time of day",
  "alternatives": [{"name":"string","reason":"string","emoji":"string"}],
  "portion_advice": "1 sentence",
  "tip": "1 actionable tip specific to user's health goal"
}
"""

@app.post("/api/analyze")
async def analyze_food(request: AnalyzeRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured in .env file.")

    client = genai.Client(api_key=api_key)
    
    contents = []
    
    import base64
    if request.base64_image:
        image_bytes = base64.b64decode(request.base64_image)
        contents.append(
            types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/jpeg"
            )
        )
    
    prompt_text = f"Analyze this food{': ' + request.food_desc if request.food_desc else ''}.\n"
    prompt_text += f"User profile: Age {request.profile.get('age')}, Gender {request.profile.get('gender')}, Weight {request.profile.get('weight')}kg, Height {request.profile.get('height')}cm, Activity: {request.profile.get('activity')}, Goal: {request.goal}, Medical conditions: {request.profile.get('conditions')}, Diet: {request.profile.get('diet')}, Allergies: {request.profile.get('allergies')}.\n"
    if request.profile.get('tdee'):
        prompt_text += f"Daily calorie need: {request.profile.get('tdee')} kcal.\n"
    prompt_text += f"Meal context: {request.meal_time}, {request.portion} portion."
    
    contents.append(types.Part.from_text(text=prompt_text))

    try:
        # Use a model that supports vision & text logic
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
                response_mime_type="application/json"
            )
        )
        return {"content": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def serve_frontend():
    return FileResponse("ai_food_health_analyzer.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
