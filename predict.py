import tensorflow as tf
import numpy as np


model = tf.keras.models.load_model("save_model/resnet50_plant_disease.keras")


class_name= ["Pepper__bell___Bacterial_spot", 
             "Pepper__bell___healthy",
            "Potato___Early_blight",
            "Potato___Late_blight",
            "Potato___healthy",
            "Tomato_Bacterial_spot",
            "Tomato_Early_blight", 
            "Tomato_Late_blight", 
            "Tomato_Leaf_Mold", 
            "Tomato_Septoria_leaf_spot", 
            "Tomato_Spider_mites_Two_spotted_spider_mite", 
            "Tomato__Target_Spot", 
            "Tomato__Tomato_YellowLeaf__Curl_Virus", 
            "Tomato__Tomato_mosaic_virus", 
            "Tomato_healthy"]

image_path = "testimg.jpg"


img = tf.keras.preprocessing.image.load_img(
    image_path,
    target_size=(224, 224)
)

# Convert to Array

img_array = tf.keras.preprocessing.image.img_to_array(img)

# Add Batch Dimension
img_array = np.expand_dims(img_array, axis=0)

# Predict

prediction = model.predict(img_array)

predicted_index = np.argmax(prediction)

predicted_class = class_name[predicted_index]

confidence = np.max(prediction) * 100


# Result

print("="*50)
print("Predicted Disease :", predicted_class)
print(f"Confidence : {confidence:.2f}%")
print("="*50)

#model.summary()
