import numpy as np
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
import tensorflow as tf
import io

app = FastAPI()# create FastAPI object

app.mount("/static", StaticFiles(directory="static"), name="static")#look for css files in static folder
templates = Jinja2Templates(directory="templates")#look for html files in templates folder

# Load model once at startup
MODEL = tf.keras.models.load_model("model/potato_model.h5")
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]#arrange in same order as training data folders
DESCRIPTIONS = {
    "Early Blight": "Caused by the fungus Alternaria solani. Look for dark brown spots with rings on older leaves.",
    "Late Blight": "Caused by Phytophthora infestans. Causes water-soaked lesions that turn brown and kill the plant rapidly.",
    "Healthy": "No disease detected. Your potato plant looks healthy!"
}

def predict(image_bytes):# predict disease from uploaded image
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")# convert to RGB in case of grayscale or RGBA images
    img = img.resize((224, 224))# resize to match model input size
    img_array = np.array(img) / 255.0# normalize pixel values to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)# add batch dimension
    predictions = MODEL.predict(img_array)# get predicted probabilities for each class
    index = np.argmax(predictions[0])# get index of class with highest probability
    confidence = round(float(predictions[0][index]) * 100, 2)# convert to percentage with 2 decimal places
    return CLASS_NAMES[index], confidence# return predicted class name and confidence percentage

@app.get("/", response_class=HTMLResponse)# html page displayed when we call http..../
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)#after img is uplaoded call predict function and display result on result.html page
async def predict_disease(request: Request, file: UploadFile = File(...)):
    image_bytes = await file.read()
    disease, confidence = predict(image_bytes)# get disease prediction and confidence
    description = DESCRIPTIONS[disease]# get description for predicted disease
    return templates.TemplateResponse("result.html", {#get result.html template and pass data to display on page
        "request": request,
        "disease": disease,
        "confidence": confidence,
        "description": description
    })
