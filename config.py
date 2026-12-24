IMG_SIZE = (224, 224)
BATCH_SIZE = 32

DATA_DIR = "data/raw/PlantVillage"
MODEL_PATH = "models/plant_disease.weights.h5"
CLASS_NAMES_PATH = "models/class_names.json"

LAST_CONV_LAYER = "Conv_1"   # MobileNetV2 ki last conv layer (Grad-CAM ke liye)