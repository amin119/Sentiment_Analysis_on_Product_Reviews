from lime.lime_text import LimeTextExplainer

def explain_prediction(text: str, predict_proba, class_names: list, num_features: int = 10):
    """
    Uses LIME to explain a text classification prediction.
    - text: input string
    - predict_proba: function returning class probabilities for a list of texts
    - class_names: list of class labels
    - num_features: number of features to display
    Returns: LIME explanation object
    """
    explainer = LimeTextExplainer(class_names=class_names)
    exp = explainer.explain_instance(text, predict_proba, num_features=num_features)
    return exp