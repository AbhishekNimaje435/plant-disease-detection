# Class names PlantVillage folder format mein hain.
TREATMENTS = {
    "Tomato___Early_blight": {
        "severity": "Medium",
        "action": "Remove infected leaves. Use a fungicide based on mancozeb or chlorothalonil. Avoid wetting the leaves while watering.",
    },
    "Tomato___Late_blight": {
        "severity": "High",
        "action": "Remove infected plants quickly. Spray a copper-based fungicide. Keep humidity low in the field.",
    },
    "Potato___Late_blight": {
        "severity": "High",
        "action": "Use a mancozeb or copper fungicide. Remove infected plants and keep good drainage in the field.",
    },
    "Corn_(maize)___Common_rust_": {
        "severity": "Medium",
        "action": "Use a mancozeb or propiconazole fungicide. Consider planting rust-resistant varieties.",
    },
    "Apple___Apple_scab": {
        "severity": "Medium",
        "action": "Spray sulfur or copper. Clean up fallen leaves.",
    },
}

DEFAULT_HEALTHY = {
    "severity": "None",
    "action": "The plant looks healthy. Continue regular irrigation and nutrient management.",
}

DEFAULT_DISEASE = {
    "severity": "Unknown",
    "action": "Consult your local Krishi Vigyan Kendra (KVK) or an agriculture expert.",
}


def get_recommendation(class_name):
    if "healthy" in class_name.lower():
        return DEFAULT_HEALTHY
    return TREATMENTS.get(class_name, DEFAULT_DISEASE)