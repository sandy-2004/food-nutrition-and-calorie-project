"""
Nutritional Database and Fallback Estimator for Food Categories
Provides estimated nutritional values (per standard serving ~100-150g)
when external LogMeal API token is not provided.
"""

NUTRITION_PROFILES = {
    "fried_rice": {
        "serving_size": "1 plate (~200g)",
        "calories": 330,
        "carbohydrates": 45.0,
        "protein": 7.5,
        "fat": 13.0,
        "fiber": 2.2,
        "sugars": 1.2,
        "sodium_mg": 580,
        "cholesterol_mg": 35,
        "description": "Stir-fried rice cooked in wok with oil, eggs, vegetables, and seasonings."
    },
    "potato chips & french fries": {
        "serving_size": "1 medium portion (~100g)",
        "calories": 312,
        "carbohydrates": 41.0,
        "protein": 3.4,
        "fat": 15.0,
        "fiber": 3.8,
        "sugars": 0.3,
        "sodium_mg": 210,
        "cholesterol_mg": 0,
        "description": "Deep fried potato slices / sticks seasoned with salt."
    },
    "french_fries": {
        "serving_size": "1 medium portion (~117g)",
        "calories": 365,
        "carbohydrates": 48.0,
        "protein": 4.0,
        "fat": 17.0,
        "fiber": 4.4,
        "sugars": 0.4,
        "sodium_mg": 246,
        "cholesterol_mg": 0,
        "description": "Crispy golden fried potato strips."
    },
    "potato_chips": {
        "serving_size": "1 bag (~50g)",
        "calories": 268,
        "carbohydrates": 26.5,
        "protein": 3.5,
        "fat": 17.0,
        "fiber": 2.2,
        "sugars": 0.2,
        "sodium_mg": 240,
        "cholesterol_mg": 0,
        "description": "Thin potato crisps fried and salted."
    },
    "pizza": {
        "serving_size": "1 slice (~107g)",
        "calories": 285,
        "carbohydrates": 36.0,
        "protein": 12.0,
        "fat": 10.5,
        "fiber": 2.5,
        "sugars": 3.8,
        "sodium_mg": 640,
        "cholesterol_mg": 18,
        "description": "Baked flatbread crust topped with tomato sauce, mozzarella, and toppings."
    },
    "burger": {
        "serving_size": "1 sandwich (~150g)",
        "calories": 420,
        "carbohydrates": 38.0,
        "protein": 22.0,
        "fat": 20.0,
        "fiber": 2.0,
        "sugars": 6.0,
        "sodium_mg": 720,
        "cholesterol_mg": 60,
        "description": "Grilled patty in a bun with lettuce, tomatoes, and sauces."
    },
    "broccoli": {
        "serving_size": "1 cup raw (~91g)",
        "calories": 31,
        "carbohydrates": 6.0,
        "protein": 2.6,
        "fat": 0.3,
        "fiber": 2.4,
        "sugars": 1.5,
        "sodium_mg": 30,
        "cholesterol_mg": 0,
        "description": "Nutrient-rich cruciferous green vegetable."
    },
    "banana": {
        "serving_size": "1 medium fruit (~118g)",
        "calories": 105,
        "carbohydrates": 27.0,
        "protein": 1.3,
        "fat": 0.3,
        "fiber": 3.1,
        "sugars": 14.4,
        "sodium_mg": 1,
        "cholesterol_mg": 0,
        "description": "Sweet tropical fruit rich in potassium."
    },
    "apple_pie": {
        "serving_size": "1 slice (~125g)",
        "calories": 296,
        "carbohydrates": 43.0,
        "protein": 2.4,
        "fat": 13.8,
        "fiber": 2.0,
        "sugars": 20.0,
        "sodium_mg": 327,
        "cholesterol_mg": 0,
        "description": "Classic baked double-crust pie with spiced apple filling."
    },
    "assorted salad": {
        "serving_size": "1 bowl (~150g)",
        "calories": 85,
        "carbohydrates": 8.0,
        "protein": 3.0,
        "fat": 4.5,
        "fiber": 3.5,
        "sugars": 3.0,
        "sodium_mg": 180,
        "cholesterol_mg": 0,
        "description": "Fresh mixed greens, vegetables, and light vinaigrette dressing."
    },
    "croissant": {
        "serving_size": "1 medium (~57g)",
        "calories": 231,
        "carbohydrates": 26.0,
        "protein": 4.7,
        "fat": 12.0,
        "fiber": 1.5,
        "sugars": 6.4,
        "sodium_mg": 266,
        "cholesterol_mg": 38,
        "description": "Flaky, buttery French laminated pastry."
    },
    "cake": {
        "serving_size": "1 slice (~80g)",
        "calories": 290,
        "carbohydrates": 42.0,
        "protein": 3.5,
        "fat": 12.5,
        "fiber": 1.0,
        "sugars": 28.0,
        "sodium_mg": 240,
        "cholesterol_mg": 45,
        "description": "Sweet baked confection with flour, sugar, and frosting."
    },
    "soup": {
        "serving_size": "1 bowl (~240ml)",
        "calories": 140,
        "carbohydrates": 18.0,
        "protein": 6.0,
        "fat": 4.5,
        "fiber": 2.5,
        "sugars": 4.0,
        "sodium_mg": 680,
        "cholesterol_mg": 10,
        "description": "Savory liquid dish made with broth, vegetables, and meats."
    },
    "pasta": {
        "serving_size": "1 bowl (~180g)",
        "calories": 310,
        "carbohydrates": 54.0,
        "protein": 11.0,
        "fat": 5.0,
        "fiber": 3.2,
        "sugars": 4.5,
        "sodium_mg": 420,
        "cholesterol_mg": 15,
        "description": "Boiled pasta noodles served with savory sauce."
    },
    "chicken": {
        "serving_size": "1 portion (~150g)",
        "calories": 280,
        "carbohydrates": 2.0,
        "protein": 36.0,
        "fat": 14.0,
        "fiber": 0.0,
        "sugars": 0.0,
        "sodium_mg": 450,
        "cholesterol_mg": 105,
        "description": "Prepared poultry meat high in lean protein."
    },
    "fish": {
        "serving_size": "1 fillet (~150g)",
        "calories": 210,
        "carbohydrates": 1.0,
        "protein": 32.0,
        "fat": 8.5,
        "fiber": 0.0,
        "sugars": 0.0,
        "sodium_mg": 380,
        "cholesterol_mg": 70,
        "description": "Cooked fish rich in omega-3 fatty acids and lean protein."
    }
}

DEFAULT_CATEGORIES = [
    (["salad", "lettuce", "cucumber", "vegetable"], {
        "serving_size": "1 bowl (~150g)", "calories": 90, "carbohydrates": 9.0,
        "protein": 3.0, "fat": 4.5, "fiber": 3.5, "sugars": 3.0,
        "sodium_mg": 160, "cholesterol_mg": 0, "description": "Fresh vegetable-based dish."
    }),
    (["soup", "broth", "ramen", "stew"], {
        "serving_size": "1 bowl (~240g)", "calories": 160, "carbohydrates": 20.0,
        "protein": 8.0, "fat": 5.0, "fiber": 2.0, "sugars": 3.0,
        "sodium_mg": 690, "cholesterol_mg": 15, "description": "Savory soup or broth dish."
    }),
    (["cake", "pastry", "pie", "donut", "doughnut", "tart", "cookie", "chocolate"], {
        "serving_size": "1 dessert serving (~90g)", "calories": 320, "carbohydrates": 44.0,
        "protein": 4.0, "fat": 14.5, "fiber": 1.5, "sugars": 26.0,
        "sodium_mg": 260, "cholesterol_mg": 40, "description": "Sweet baked confection."
    }),
    (["bread", "toast", "bun", "bagel", "croissant", "sandwich"], {
        "serving_size": "1 piece (~80g)", "calories": 240, "carbohydrates": 40.0,
        "protein": 7.0, "fat": 5.5, "fiber": 2.5, "sugars": 4.0,
        "sodium_mg": 390, "cholesterol_mg": 10, "description": "Grain-based baked food."
    }),
    (["pasta", "spaghetti", "noodle", "lasagna", "macaroni"], {
        "serving_size": "1 portion (~200g)", "calories": 330, "carbohydrates": 55.0,
        "protein": 11.0, "fat": 7.0, "fiber": 3.0, "sugars": 4.0,
        "sodium_mg": 480, "cholesterol_mg": 20, "description": "Pasta or noodle dish with sauce."
    }),
    (["rice", "risotto", "pilaf", "paella", "biryani"], {
        "serving_size": "1 plate (~200g)", "calories": 320, "carbohydrates": 48.0,
        "protein": 7.0, "fat": 11.0, "fiber": 2.0, "sugars": 1.5,
        "sodium_mg": 520, "cholesterol_mg": 25, "description": "Grain dish prepared with rice and seasonings."
    }),
    (["chicken", "turkey", "poultry", "wing", "nugget"], {
        "serving_size": "1 portion (~150g)", "calories": 290, "carbohydrates": 5.0,
        "protein": 34.0, "fat": 14.0, "fiber": 0.5, "sugars": 0.5,
        "sodium_mg": 460, "cholesterol_mg": 95, "description": "High-protein poultry dish."
    }),
    (["beef", "steak", "burger", "meat", "pork", "kebap", "kebab"], {
        "serving_size": "1 portion (~150g)", "calories": 350, "carbohydrates": 6.0,
        "protein": 30.0, "fat": 22.0, "fiber": 0.5, "sugars": 1.0,
        "sodium_mg": 510, "cholesterol_mg": 85, "description": "Savory meat dish."
    }),
    (["fish", "salmon", "tuna", "shrimp", "seafood", "sushi"], {
        "serving_size": "1 serving (~140g)", "calories": 220, "carbohydrates": 6.0,
        "protein": 28.0, "fat": 9.0, "fiber": 0.5, "sugars": 0.5,
        "sodium_mg": 410, "cholesterol_mg": 65, "description": "Fresh seafood preparation."
    }),
    (["fruit", "apple", "berry", "orange", "mango", "strawberry"], {
        "serving_size": "1 fruit/cup (~120g)", "calories": 75, "carbohydrates": 18.0,
        "protein": 1.0, "fat": 0.4, "fiber": 3.0, "sugars": 14.0,
        "sodium_mg": 2, "cholesterol_mg": 0, "description": "Fresh natural fruit."
    })
]

def get_nutritional_profile(food_name: str) -> dict:
    """
    Lookup or estimate nutrition details for a given food name.
    Returns dictionary with nutrient breakdown.
    """
    clean_name = food_name.lower().strip()

    # 1. Exact or direct match
    if clean_name in NUTRITION_PROFILES:
        return NUTRITION_PROFILES[clean_name]

    # 2. Check if clean_name contains any key
    for key, profile in NUTRITION_PROFILES.items():
        if key in clean_name or clean_name in key:
            return profile

    # 3. Category keywords matching
    for keywords, profile in DEFAULT_CATEGORIES:
        for kw in keywords:
            if kw in clean_name:
                p = profile.copy()
                p["description"] = f"Estimated profile based on {kw} category for '{food_name}'."
                return p

    # 4. Generic balanced fallback
    return {
        "serving_size": "1 standard portion (~150g)",
        "calories": 250,
        "carbohydrates": 30.0,
        "protein": 10.0,
        "fat": 9.5,
        "fiber": 2.5,
        "sugars": 5.0,
        "sodium_mg": 380,
        "cholesterol_mg": 25,
        "description": f"Standard estimated dietary values for '{food_name}'."
    }

